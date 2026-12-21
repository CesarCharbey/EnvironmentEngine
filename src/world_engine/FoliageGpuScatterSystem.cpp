// =============================================================================
//  src/world_engine/FoliageGpuScatterSystem.cpp                     [DEV 1]
//  Stage : WorldCompute (ordre 10, après BiomeHydrologySystem)
//
//  Rôle : placement GPU de la végétation par chunk (ADR-001). Produit, pour chaque
//  chunk proche, un tableau partitionné d'instances (Grass, Shrub, Tree, Rock)
//  et DrawElementsIndirectCommand[4] consommés par DeferredGPassSystem et VXGI.
//
//  RÈGLE : ce fichier n'inclut jamais src/render_engine/ (vérifié au build).
// =============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <entt/entt.hpp>
#include <imgui.h>

#include "contracts/GpuBindings.hpp"
#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/SystemRegistry.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "world_engine/HydrologyBridge.hpp"

namespace env::world {
namespace {

constexpr std::string_view kProducer                  = "FoliageGpuScatterSystem";
constexpr std::size_t      kMaxFullFoliageChunks      = 110;
constexpr std::size_t      kMaxImpostorFoliageChunks  = 800;
constexpr std::uint32_t    kFullSlotMaxInstances      = 8192;
constexpr std::uint32_t    kImpostorMaxTreesPerChunk  = 2560;
constexpr std::size_t      kMaxFreeFullSlots          = 16;
constexpr std::size_t      kMaxFreeImpostorSlots      = 64;
constexpr float            kLodHysteresisMeters       = 80.0f;
constexpr std::size_t      kMaxScatterBatch           = 32;

/// Miroir std140 exact de FoliageParamsBlock dans shaders/world/foliage_scatter.comp.
struct alignas(16) FoliageParamsUbo {
    glm::vec4  densityMatrix[kBiomeCount]{};
    glm::vec4  placement0{0.0f};  ///< x=globalDensity, y=cos(slopeMax), z=riverBankMargin, w=minScale
    glm::vec4  placement1{0.0f};  ///< x=maxScale, y=cos(rockSlopeMax), z=oceanLevel, w=swampLevel
    glm::vec4  placement2{0.0f};  ///< x=highMountainHeight, y=grassDensityScale, z=chunkLodFactor, w=0
    glm::ivec4 chunkInfo{0};      ///< xy=chunkCoord, z=seed, w=0
    glm::uvec4 partBase{0u};      ///< début partition dans SSBO_FoliageInstances
    glm::uvec4 partCap{0u};       ///< capacité max par archétype
};
static_assert(sizeof(FoliageParamsUbo) == 224, "FoliageParamsUbo: layout std140 (224 B)");

struct PooledFoliageSlot {
    gpu::GpuBuffer instanceSsbo;
    gpu::GpuBuffer indirectCmdBuf;
};

struct ChunkFoliageBinding {
    PooledFoliageSlot slot;
    std::uint32_t     scatteredGeneration    = 0;
    std::uint32_t     scatteredParamsVersion = 0;
    std::uint8_t      scatteredTerrainLod    = 255;
    std::uint8_t      lodTier                = 255;  ///< 0 = proche (complet), 1 = moyen (sans herbe), 2 = imposteurs (arbres seuls)
    bool              compact                = false;
};

struct ScatterCandidate {
    entt::entity  entity = entt::null;
    glm::ivec2    coord{0};
    float         distMeters  = 0.0f;
    std::uint8_t  desiredTier = 0;
};

class FoliageGpuScatterSystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        scatterProg_ = &ctx.shaders.LoadCompute("world.foliage_scatter", "world/foliage_scatter.comp");
        resnapProg_  = &ctx.shaders.LoadCompute("world.foliage_resnap_y", "world/foliage_resnap_y.comp");
        GLint uboAlign = 256;
        glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &uboAlign);
        const std::size_t align = static_cast<std::size_t>(std::max(uboAlign, 16));
        paramsStride_ = ((sizeof(FoliageParamsUbo) + align - 1u) / align) * align;
        paramsStaging_.resize(kMaxScatterBatch * paramsStride_, std::byte{0});

        paramsUbo_.Create(static_cast<GLsizeiptr>(kMaxScatterBatch * paramsStride_), GL_DYNAMIC_STORAGE_BIT, nullptr,
                          "world.foliageParams");
        countersSsbo_.Create(static_cast<GLsizeiptr>((8u + kMaxScatterBatch * 4u) * sizeof(std::uint32_t)),
                             GL_DYNAMIC_STORAGE_BIT, nullptr, "world.foliageCounters");
        countersSsbo_.ClearZero();
        ctx.blackboard.PublishBuffer(bb::WorldFoliageCounters, countersSsbo_, kProducer);
        shaderGen_ = scatterProg_->Generation();
    }

    void Update(EngineContext& ctx) override {
        pendingQueue_.clear();
        resnapQueue_.clear();

        if (scatterProg_ && scatterProg_->Generation() != shaderGen_) {
            shaderGen_ = scatterProg_->Generation();
            ++paramsVersion_;
        }

        const glm::dvec3 absCam =
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        const glm::vec2 camXZ(static_cast<float>(absCam.x), static_cast<float>(absCam.z));

        const float fullRadius     = lodDistance_;
        const float farRadius      = std::max(impostorDistance_, fullRadius);
        const float evictRadius    = farRadius + 320.0f;

        auto ChunkDist = [&](glm::ivec2 coord) {
            const glm::vec2 center = (glm::vec2(coord) + 0.5f) * kChunkSizeMeters;
            return glm::length(center - camXZ);
        };
        auto ChunkNearDist = [](float centerDist) {
            return std::max(0.0f, centerDist - kChunkSizeMeters * 0.7071f);
        };

        auto ReleaseSlotToPool = [&](ChunkFoliageBinding& binding) {
            if (binding.compact) retiredImpostor_[retireSlot_].push_back(std::move(binding.slot));
            else                 retiredFull_[retireSlot_].push_back(std::move(binding.slot));
        };

        std::size_t activeFullCount     = 0;
        std::size_t activeImpostorCount = 0;

        const float oceanLevel = ctx.environment.waterTime.x;
        // 1. Recyclage des slots dont le chunk a été évincé, est devenu purement océanique ou est sorti de portée.
        for (auto it = activeSlots_.begin(); it != activeSlots_.end();) {
            const entt::entity e = it->first;
            bool               release = !enabled_ || !ctx.registry.valid(e);
            if (!release) {
                const auto& state = ctx.registry.get<const ChunkStateComponent>(e);
                const auto& coord = ctx.registry.get<const ChunkCoordComponent>(e);
                const auto* gr    = ctx.registry.try_get<const ChunkGpuResources>(e);
                const bool  isOceanOnly = gr && (gr->heightRange.x != 0.0f || gr->heightRange.y != 0.0f) &&
                                          (gr->heightRange.y < oceanLevel - 0.5f);
                if (state.state == ChunkState::Evicting || isOceanOnly ||
                    ChunkNearDist(ChunkDist(coord.coord)) > evictRadius) {
                    release = true;
                }
            }
            if (release) {
                if (ctx.registry.valid(e)) {
                    if (auto* st = ctx.registry.try_get<ChunkStateComponent>(e)) {
                        st->readyMask &= ~ChunkReady::Foliage;
                    }
                    if (auto* gr = ctx.registry.try_get<ChunkGpuResources>(e)) {
                        gr->foliageInstanceSSBO      = 0;
                        gr->foliageIndirectCmdBuffer = 0;
                    }
                }
                ReleaseSlotToPool(it->second);
                it = activeSlots_.erase(it);
            } else {
                if (it->second.compact) ++activeImpostorCount;
                else                    ++activeFullCount;
                ++it;
            }
        }

        if (!enabled_) return;

        // 2. Sélection des chunks éligibles à générer / mettre à jour cette frame.
        candidates_.clear();
        auto view = ctx.registry.view<const ChunkCoordComponent, ChunkStateComponent, const ChunkGpuResources>(
            entt::exclude<MockChunkTag>);
        for (const entt::entity e : view) {
            const auto& [coord, state, gpuRes] = view.get(e);
            if (state.state == ChunkState::Evicting) continue;
            if ((state.readyMask & ChunkReady::HeightNormal) == 0 ||
                (state.readyMask & ChunkReady::BiomeHydro) == 0) {
                continue;
            }
            if (gpuRes.heightNormalTex == 0 || gpuRes.biomeHydroTex == 0) continue;

            const float dist     = ChunkDist(coord.coord);
            const float nearDist = ChunkNearDist(dist);
            if (nearDist > farRadius) continue;

            // Ignorer les chunks purement océaniques (zéro slot, zéro dispatch culling côté G-Pass).
            if ((gpuRes.heightRange.x != 0.0f || gpuRes.heightRange.y != 0.0f) &&
                gpuRes.heightRange.y < oceanLevel - 0.5f) {
                continue;
            }

            auto         it = activeSlots_.find(e);
            std::uint8_t desiredTier = (dist <= fullRadius) ? 0 : 1;
            if (it != activeSlots_.end()) {
                if (it->second.lodTier == 0 && dist <= fullRadius + kLodHysteresisMeters) desiredTier = 0;
                else if (it->second.lodTier == 1 && dist >= fullRadius - kLodHysteresisMeters) desiredTier = 1;
            } else {
                if (desiredTier == 0 && activeFullCount >= kMaxFullFoliageChunks) continue;
                if (desiredTier == 1 && activeImpostorCount >= kMaxImpostorFoliageChunks) continue;
            }

            const bool dirty = (it == activeSlots_.end()) ||
                               (it->second.scatteredGeneration != state.generation) ||
                               (it->second.scatteredParamsVersion != paramsVersion_) ||
                               (it->second.lodTier != desiredTier) ||
                               ((state.readyMask & ChunkReady::Foliage) == 0);
            if (!dirty) {
                if (it->second.scatteredTerrainLod != coord.lod) {
                    resnapQueue_.push_back(e);
                }
                continue;
            }

            candidates_.push_back({e, coord.coord, dist, desiredTier});
        }

        std::sort(candidates_.begin(), candidates_.end(),
                  [](const ScatterCandidate& a, const ScatterCandidate& b) { return a.distMeters < b.distMeters; });

        const std::size_t budget = static_cast<std::size_t>(std::max(maxChunksPerFrame_, 1));
        if (candidates_.size() > budget) candidates_.resize(budget);
        pendingQueue_ = candidates_;
    }

    void Render(EngineContext& ctx) override {
        // Retraite différée (3 frames) : aucun SSBO encore lu par la G-Pass/CSM n'est réutilisé trop tôt.
        retireSlot_ = (retireSlot_ + 1) % retiredFull_.size();
        for (PooledFoliageSlot& s : retiredFull_[retireSlot_]) freeFullPool_.push_back(std::move(s));
        retiredFull_[retireSlot_].clear();
        for (PooledFoliageSlot& s : retiredImpostor_[retireSlot_]) freeImpostorPool_.push_back(std::move(s));
        retiredImpostor_[retireSlot_].clear();

        // Libération différée de l'excédent des pools dans Render() (jamais dans Update()).
        while (freeFullPool_.size() > kMaxFreeFullSlots) freeFullPool_.pop_back();
        while (freeImpostorPool_.size() > kMaxFreeImpostorSlots) freeImpostorPool_.pop_back();

        if (!enabled_) return;

        const std::uint32_t maxTotal = static_cast<std::uint32_t>(
            std::clamp(maxInstancesPerChunk_, 0, static_cast<int>(kFullSlotMaxInstances)));
        const std::uint32_t cap0 = 0u;                                               // Grass gérée par l'anneau dynamique Early-Z
        const std::uint32_t cap2 = std::min(kImpostorMaxTreesPerChunk, (maxTotal * 420u) / 1000u);  // Tree (identique tier 0/1)
        const std::uint32_t cap1 = std::min(1792u, (maxTotal - cap2) / 2u);          // Shrub
        const std::uint32_t cap3 = maxTotal - cap0 - cap1 - cap2;                    // Rock

        if (scatterProg_ && scatterProg_->IsValid() && !pendingQueue_.empty()) {
            float oceanLevel         = ctx.environment.waterTime.x;
            float swampLevel         = ctx.environment.waterTime.y;
            float highMountainHeight = 1350.0f;
            if (const auto* hydro = ctx.registry.ctx().find<ActiveHydrologyContext>(); hydro && hydro->snapshot) {
                oceanLevel         = hydro->snapshot->params.oceanLevel;
                swampLevel         = hydro->snapshot->params.swampLevel;
                highMountainHeight = hydro->snapshot->params.highMountainHeight;
            }

            const glm::uvec4 fullPartBase{0u, cap0, cap0 + cap1, cap0 + cap1 + cap2};
            const glm::uvec4 fullPartCap{cap0, cap1, cap2, cap3};
            const glm::uvec4 impPartBase{0u, 0u, 0u, kImpostorMaxTreesPerChunk};
            const glm::uvec4 impPartCap{0u, 0u, kImpostorMaxTreesPerChunk, 0u};

            std::array<DrawElementsIndirectCommand, kFoliageArchetypeCount> fullInitCmds{};
            std::array<DrawElementsIndirectCommand, kFoliageArchetypeCount> impInitCmds{};
            for (std::size_t a = 0; a < kFoliageArchetypeCount; ++a) {
                fullInitCmds[a].count        = 36u;
                fullInitCmds[a].baseInstance = fullPartBase[static_cast<glm::length_t>(a)];
                impInitCmds[a].count         = 36u;
                impInitCmds[a].baseInstance  = impPartBase[static_cast<glm::length_t>(a)];
            }

            FoliageParamsUbo params{};
            for (std::size_t b = 0; b < kBiomeCount; ++b) {
                params.densityMatrix[b] = glm::vec4(densityMatrix_[b][0], densityMatrix_[b][1],
                                                    densityMatrix_[b][2], densityMatrix_[b][3]);
            }
            const float minS    = std::min(minScale_, maxScale_);
            const float maxS    = std::max(minScale_, maxScale_);
            const float landCos = std::cos(glm::radians(std::clamp(slopeLimitDeg_, 0.0f, 89.0f)));
            const float rockCos = std::cos(glm::radians(std::clamp(slopeLimitDeg_ + 18.0f, 0.0f, 82.0f)));
            params.placement0   = {globalDensity_, landCos, riverBankMargin_, minS};
            params.placement1   = {maxS, rockCos, oceanLevel, swampLevel};

            scatterProg_->Use();
            countersSsbo_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageCounters);

            // Pré-nettoyage unique de tous les compteurs par dispatch (zéro race entre chunks de la même frame)
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            countersSsbo_.ClearRangeZero(static_cast<GLintptr>(8u * sizeof(std::uint32_t)),
                                         static_cast<GLsizeiptr>(kMaxScatterBatch * 4u * sizeof(std::uint32_t)));

            prepared_.clear();
            prepared_.reserve(std::min(pendingQueue_.size(), kMaxScatterBatch));

            for (const ScatterCandidate& cand : pendingQueue_) {
                if (prepared_.size() >= kMaxScatterBatch) break;
                if (!ctx.registry.valid(cand.entity)) continue;
                const auto& state  = ctx.registry.get<ChunkStateComponent>(cand.entity);
                const auto& gpuRes = ctx.registry.get<ChunkGpuResources>(cand.entity);
                if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0 || gpuRes.biomeHydroTex == 0) {
                    continue;
                }
                const bool        wantCompact = (cand.desiredTier == 1);
                const std::size_t slotIdx     = prepared_.size();
                if (wantCompact) {
                    params.partBase   = impPartBase;
                    params.partCap    = impPartCap;
                    params.placement2 = {highMountainHeight, 0.0f, 1.0f, 0.0f};
                } else {
                    params.partBase   = fullPartBase;
                    params.partCap    = fullPartCap;
                    params.placement2 = {highMountainHeight, 0.0f, 1.0f, 0.0f};
                }
                params.chunkInfo = {cand.coord.x, cand.coord.y, seed_, static_cast<int>(slotIdx)};
                std::memcpy(paramsStaging_.data() + slotIdx * paramsStride_, &params, sizeof(FoliageParamsUbo));
                prepared_.push_back({cand.entity, cand.desiredTier, wantCompact, slotIdx});
            }

            if (!prepared_.empty()) {
                paramsUbo_.Upload(paramsStaging_.data(), static_cast<GLsizeiptr>(prepared_.size() * paramsStride_));
                glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

                // Passe 1 : acquisition des slots + réinitialisation CPU des commandes indirectes.
                activeJobs_.clear();
                activeJobs_.reserve(prepared_.size());
                for (const PreparedDispatch& job : prepared_) {
                    if (!ctx.registry.valid(job.entity)) continue;
                    const auto& state  = ctx.registry.get<const ChunkStateComponent>(job.entity);
                    const auto& gpuRes = ctx.registry.get<const ChunkGpuResources>(job.entity);
                    if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0 || gpuRes.biomeHydroTex == 0) {
                        continue;
                    }

                    ChunkFoliageBinding& binding = AcquireBinding(job.entity, job.wantCompact);
                    if (job.wantCompact) {
                        binding.slot.indirectCmdBuf.UploadSpan(std::span<const DrawElementsIndirectCommand>(impInitCmds));
                    } else {
                        binding.slot.indirectCmdBuf.UploadSpan(std::span<const DrawElementsIndirectCommand>(fullInitCmds));
                    }
                    activeJobs_.push_back({job.entity, job.desiredTier, job.wantCompact, job.slotIdx, &binding});
                }

                if (!activeJobs_.empty()) {
                    // Barrière obligatoire entre UploadSpan (glNamedBufferSubData) et les atomicAdd du compute shader.
                    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

                    // Passe 2 : dispatches compute GPU sur les commandes fraîchement remises à zéro.
                    bool dispatchedAny = false;
                    for (const ActiveDispatch& job : activeJobs_) {
                        if (!ctx.registry.valid(job.entity)) continue;
                        const auto& coord  = ctx.registry.get<const ChunkCoordComponent>(job.entity);
                        auto&       state  = ctx.registry.get<ChunkStateComponent>(job.entity);
                        auto&       gpuRes = ctx.registry.get<ChunkGpuResources>(job.entity);
                        if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0 || gpuRes.biomeHydroTex == 0) {
                            continue;
                        }

                        ChunkFoliageBinding& binding = *job.binding;
                        paramsUbo_.BindRange(GL_UNIFORM_BUFFER, env::bind::ubo::FoliageParams,
                                             static_cast<GLintptr>(job.slotIdx * paramsStride_),
                                             static_cast<GLsizeiptr>(sizeof(FoliageParamsUbo)));
                        glBindTextureUnit(env::bind::tex::HeightNormal, gpuRes.heightNormalTex);
                        glBindTextureUnit(env::bind::tex::BiomeHydro, gpuRes.biomeHydroTex);
                        binding.slot.instanceSsbo.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances);
                        binding.slot.indirectCmdBuf.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds);

                        glDispatchCompute(8u, 8u, 1u);

                        gpuRes.foliageInstanceSSBO      = binding.slot.instanceSsbo.Id();
                        gpuRes.foliageIndirectCmdBuffer = binding.slot.indirectCmdBuf.Id();
                        gpuRes.foliageInstanceCapacity  = job.wantCompact ? kImpostorMaxTreesPerChunk : kFullSlotMaxInstances;
                        gpuRes.foliageCommandCount      = kFoliageArchetypeCount;
                        state.readyMask                |= ChunkReady::Foliage;

                        binding.scatteredGeneration    = state.generation;
                        binding.scatteredParamsVersion = paramsVersion_;
                        binding.scatteredTerrainLod    = coord.lod;
                        binding.lodTier                = job.desiredTier;
                        ++totalDispatches_;
                        dispatchedAny = true;
                    }

                    if (dispatchedAny) {
                        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
                    }
                }
            }
        }

        // Passe 3 : re-projection Y des arbres/buissons/rochers après simple swap LOD texture (sans re-scatter).
        if (resnapProg_ && resnapProg_->IsValid() && !resnapQueue_.empty()) {
            resnapProg_->Use();
            const GLuint rPid         = resnapProg_->Id();
            const GLint  locFirstArch = resnapProg_->UniformLocation("uFirstArch");
            const GLuint fullMaxCap   = std::max({cap1, cap2, cap3});
            const GLuint fullGroupsX  = (fullMaxCap + 63u) / 64u;
            const GLuint impGroupsX   = (kImpostorMaxTreesPerChunk + 63u) / 64u;
            bool         resnappedAny = false;

            for (const entt::entity e : resnapQueue_) {
                if (!ctx.registry.valid(e)) continue;
                const auto& state  = ctx.registry.get<const ChunkStateComponent>(e);
                const auto& gpuRes = ctx.registry.get<const ChunkGpuResources>(e);
                const auto& coord  = ctx.registry.get<const ChunkCoordComponent>(e);
                if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0) continue;

                auto it = activeSlots_.find(e);
                if (it == activeSlots_.end()) continue;
                ChunkFoliageBinding& binding = it->second;
                if (binding.scatteredTerrainLod == coord.lod) continue;

                glBindTextureUnit(env::bind::tex::HeightNormal, gpuRes.heightNormalTex);
                binding.slot.instanceSsbo.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances);
                binding.slot.indirectCmdBuf.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds);

                if (binding.compact) {
                    if (locFirstArch >= 0) glProgramUniform1i(rPid, locFirstArch, 2);
                    glDispatchCompute(impGroupsX, 1u, 1u);
                } else {
                    if (locFirstArch >= 0) glProgramUniform1i(rPid, locFirstArch, 1);
                    glDispatchCompute(fullGroupsX, 3u, 1u);
                }
                binding.scatteredTerrainLod = coord.lod;
                resnappedAny                = true;
            }
            if (resnappedAny) {
                glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            }
        }
    }

    void Shutdown(EngineContext& ctx) override {
        ctx.blackboard.UnpublishIfProducer(bb::WorldFoliageCounters, kProducer);
        for (const auto& [e, _] : activeSlots_) {
            if (!ctx.registry.valid(e)) continue;
            if (auto* st = ctx.registry.try_get<ChunkStateComponent>(e)) {
                st->readyMask &= ~ChunkReady::Foliage;
            }
            if (auto* gr = ctx.registry.try_get<ChunkGpuResources>(e)) {
                gr->foliageInstanceSSBO      = 0;
                gr->foliageIndirectCmdBuffer = 0;
            }
        }
        activeSlots_.clear();
        freeFullPool_.clear();
        freeImpostorPool_.clear();
        for (auto& ring : retiredFull_) ring.clear();
        for (auto& ring : retiredImpostor_) ring.clear();
        pendingQueue_.clear();
        resnapQueue_.clear();
        paramsUbo_.Destroy();
        countersSsbo_.Destroy();
        scatterProg_ = nullptr;
        resnapProg_  = nullptr;
    }

    void OnGui(EngineContext&) override {
        bool changed = false;

        std::size_t fullAct = 0, impAct = 0;
        for (const auto& [_, b] : activeSlots_) {
            if (b.compact) ++impAct;
            else           ++fullAct;
        }
        const double vramMb =
            static_cast<double>(fullAct + freeFullPool_.size()) *
                (static_cast<double>(kFullSlotMaxInstances) * sizeof(FoliageInstance) + 128.0) / (1024.0 * 1024.0)
            + static_cast<double>(impAct + freeImpostorPool_.size()) *
                (static_cast<double>(kImpostorMaxTreesPerChunk) * sizeof(FoliageInstance) + 128.0) / (1024.0 * 1024.0);
        ImGui::Text("Chunks complets : %zu / %zu | Imposteurs : %zu / %zu (~%.0f Mio)",
                    fullAct, kMaxFullFoliageChunks, impAct, kMaxImpostorFoliageChunks, vramMb);
        ImGui::Text("File scatter : %zu | Dispatches session : %llu",
                    pendingQueue_.size(), static_cast<unsigned long long>(totalDispatches_));

        changed |= ImGui::Checkbox("Activer scatter vegetation GPU", &enabled_);
        ImGui::SameLine();
        if (ImGui::Button("Regenerer vegetation")) {
            countersSsbo_.ClearZero();
            ++paramsVersion_;
        }

        ImGui::SeparatorText("Densite");
        changed |= ImGui::SliderFloat("Densite globale", &globalDensity_, 0.0f, 50.0f, "%.2f inst / 100 m2");
        changed |= ImGui::SliderInt("Instances max / chunk", &maxInstancesPerChunk_, 0,
                                    static_cast<int>(kFullSlotMaxInstances));
        if (ImGui::BeginTable("##density", 1 + static_cast<int>(kFoliageArchetypeCount),
                              ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableSetupColumn("Biome");
            for (const std::string_view name : kFoliageArchetypeNames) ImGui::TableSetupColumn(std::string(name).c_str());
            ImGui::TableHeadersRow();
            for (std::size_t b = 0; b < kBiomeCount; ++b) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(kBiomeNames[b].data(), kBiomeNames[b].data() + kBiomeNames[b].size());
                for (std::size_t a = 0; a < kFoliageArchetypeCount; ++a) {
                    ImGui::TableNextColumn();
                    ImGui::PushID(static_cast<int>(b * kFoliageArchetypeCount + a));
                    ImGui::SetNextItemWidth(-1.0f);
                    changed |= ImGui::DragFloat("##d", &densityMatrix_[b][a], 0.01f, 0.0f, 4.0f, "%.2f");
                    ImGui::PopID();
                }
            }
            ImGui::EndTable();
        }

        ImGui::SeparatorText("Placement");
        changed |= ImGui::SliderFloat("Pente max", &slopeLimitDeg_, 0.0f, 90.0f, "%.0f deg");
        changed |= ImGui::SliderFloat("Marge berges", &riverBankMargin_, 0.0f, 20.0f, "%.1f m");
        changed |= ImGui::DragFloatRange2("Echelle", &minScale_, &maxScale_, 0.01f, 0.1f, 4.0f, "%.2f");
        ImGui::SliderFloat("Distance LOD densite", &lodDistance_, 64.0f, 2048.0f, "%.0f m");
        ImGui::SliderFloat("Distance imposteurs", &impostorDistance_, 512.0f, 4608.0f, "%.0f m");
        changed |= ImGui::InputInt("Seed scatter", &seed_);
        ImGui::SliderInt("Chunks traites max / frame", &maxChunksPerFrame_, 1, 32);

        if (changed) ++paramsVersion_;
    }

private:
    PooledFoliageSlot AllocateSlot(bool compact) {
        auto& pool = compact ? freeImpostorPool_ : freeFullPool_;
        if (!pool.empty()) {
            PooledFoliageSlot s = std::move(pool.back());
            pool.pop_back();
            return s;
        }
        PooledFoliageSlot s;
        const std::size_t cap = compact ? kImpostorMaxTreesPerChunk : kFullSlotMaxInstances;
        s.instanceSsbo.Create(
            static_cast<GLsizeiptr>(cap * sizeof(FoliageInstance)),
            0, nullptr, compact ? "world.foliageImpostors" : "world.foliageInstances");
        s.indirectCmdBuf.Create(
            static_cast<GLsizeiptr>(kFoliageArchetypeCount * sizeof(DrawElementsIndirectCommand)),
            GL_DYNAMIC_STORAGE_BIT, nullptr, "world.foliageIndirectCmds");
        return s;
    }

    ChunkFoliageBinding& AcquireBinding(entt::entity e, bool compact) {
        if (auto it = activeSlots_.find(e); it != activeSlots_.end()) {
            if (it->second.compact != compact) {
                auto& oldPool = it->second.compact ? retiredImpostor_[retireSlot_] : retiredFull_[retireSlot_];
                oldPool.push_back(std::move(it->second.slot));
                it->second.slot    = AllocateSlot(compact);
                it->second.compact = compact;
            }
            return it->second;
        }

        ChunkFoliageBinding binding;
        binding.slot    = AllocateSlot(compact);
        binding.compact = compact;
        return activeSlots_.emplace(e, std::move(binding)).first->second;
    }

    gpu::ShaderProgram* scatterProg_ = nullptr;
    gpu::ShaderProgram* resnapProg_  = nullptr;
    gpu::GpuBuffer      paramsUbo_;
    gpu::GpuBuffer      countersSsbo_;
    std::size_t         paramsStride_ = 256;
    std::vector<std::byte> paramsStaging_;

    std::unordered_map<entt::entity, ChunkFoliageBinding> activeSlots_;
    std::vector<PooledFoliageSlot>                        freeFullPool_;
    std::vector<PooledFoliageSlot>                        freeImpostorPool_;
    std::array<std::vector<PooledFoliageSlot>, 3>         retiredFull_;
    std::array<std::vector<PooledFoliageSlot>, 3>         retiredImpostor_;
    std::size_t                                           retireSlot_ = 0;
    struct PreparedDispatch {
        entt::entity entity      = entt::null;
        std::uint8_t desiredTier = 0;
        bool         wantCompact = false;
        std::size_t  slotIdx     = 0;
    };
    struct ActiveDispatch {
        entt::entity         entity      = entt::null;
        std::uint8_t         desiredTier = 0;
        bool                 wantCompact = false;
        std::size_t          slotIdx     = 0;
        ChunkFoliageBinding* binding     = nullptr;
    };

    std::vector<ScatterCandidate> candidates_;
    std::vector<PreparedDispatch> prepared_;
    std::vector<ActiveDispatch>   activeJobs_;
    std::vector<ScatterCandidate> pendingQueue_;
    std::vector<entt::entity>     resnapQueue_;

    std::uint32_t shaderGen_       = 0;
    std::uint32_t paramsVersion_   = 1;
    std::uint64_t totalDispatches_ = 0;

    bool  enabled_              = true;
    float globalDensity_        = 6.0f;
    int   maxInstancesPerChunk_ = 6144;
    float slopeLimitDeg_        = 42.0f;
    float riverBankMargin_      = 2.2f;
    float minScale_             = 0.72f;
    float maxScale_             = 1.32f;
    float lodDistance_          = 750.0f;
    float impostorDistance_     = 3600.0f;
    int   seed_                 = 4242;
    int   maxChunksPerFrame_    = 24;
    // Densité relative par biome (lignes) et archétype (colonnes : herbe, buisson, arbre, rocher).
    std::array<std::array<float, kFoliageArchetypeCount>, kBiomeCount> densityMatrix_{{
        {0.00f, 0.00f, 0.00f, 0.00f},  // Ocean
        {0.18f, 0.10f, 0.00f, 0.36f},  // Beach
        {0.08f, 0.20f, 0.00f, 0.58f},  // Desert
        {1.35f, 0.35f, 0.14f, 0.14f},  // Plains
        {0.95f, 1.65f, 1.85f, 0.30f},  // Forest (dense + sous-bois fougères/buissons)
        {0.95f, 1.85f, 2.05f, 0.16f},  // Jungle (dense)
        {0.85f, 1.10f, 0.85f, 0.12f},  // Swamp
        {0.20f, 0.24f, 0.68f, 1.15f},  // HighMountain (conifères limités par altitude dans le shader)
    }};
};

}  // namespace
REGISTER_SYSTEM_ORDERED(FoliageGpuScatterSystem, PassStage::WorldCompute, 10);
}  // namespace env::world

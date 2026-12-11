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

constexpr std::string_view kProducer               = "FoliageGpuScatterSystem";
constexpr std::size_t      kMaxActiveFoliageChunks = 110;
constexpr std::size_t      kMaxFreePoolSlots       = 16;
constexpr float            kLodHysteresisMeters    = 48.0f;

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
    std::uint8_t      lodTier                = 255;  ///< 0 = proche (avec herbe), 1 = lointain (sans herbe)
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
        paramsUbo_.Create(static_cast<GLsizeiptr>(sizeof(FoliageParamsUbo)), GL_DYNAMIC_STORAGE_BIT, nullptr,
                          "world.foliageParams");
        countersSsbo_.Create(static_cast<GLsizeiptr>(8 * sizeof(std::uint32_t)), GL_DYNAMIC_STORAGE_BIT, nullptr,
                             "world.foliageCounters");
        countersSsbo_.ClearZero();
        ctx.blackboard.PublishBuffer(bb::WorldFoliageCounters, countersSsbo_, kProducer);
        shaderGen_ = scatterProg_->Generation();
    }

    void Update(EngineContext& ctx) override {
        pendingQueue_.clear();

        if (scatterProg_ && scatterProg_->Generation() != shaderGen_) {
            shaderGen_ = scatterProg_->Generation();
            ++paramsVersion_;
        }

        const glm::dvec3 absCam =
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        const glm::vec2 camXZ(static_cast<float>(absCam.x), static_cast<float>(absCam.z));

        const float nearRadius  = lodDistance_ * 0.58f;
        const float farRadius   = lodDistance_ * 1.15f;
        const float evictRadius = farRadius + 160.0f;

        auto ChunkDist = [&](glm::ivec2 coord) {
            const glm::vec2 center = (glm::vec2(coord) + 0.5f) * kChunkSizeMeters;
            return glm::length(center - camXZ);
        };

        // 1. Recyclage des slots dont le chunk a été évincé ou est sorti de portée (aucun appel GL ici).
        for (auto it = activeSlots_.begin(); it != activeSlots_.end();) {
            const entt::entity e = it->first;
            bool               release = !enabled_ || !ctx.registry.valid(e);
            if (!release) {
                const auto& state = ctx.registry.get<const ChunkStateComponent>(e);
                const auto& coord = ctx.registry.get<const ChunkCoordComponent>(e);
                if (state.state == ChunkState::Evicting || ChunkDist(coord.coord) > evictRadius) {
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
                freePool_.push_back(std::move(it->second.slot));
                it = activeSlots_.erase(it);
            } else {
                ++it;
            }
        }

        if (!enabled_) return;

        // 2. Sélection des chunks éligibles à générer / mettre à jour cette frame.
        std::vector<ScatterCandidate> candidates;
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

            const float dist = ChunkDist(coord.coord);
            if (dist > farRadius) continue;

            auto         it = activeSlots_.find(e);
            std::uint8_t desiredTier = (dist <= nearRadius) ? 0 : 1;
            if (it != activeSlots_.end()) {
                if (it->second.lodTier == 0 && dist <= nearRadius + kLodHysteresisMeters) desiredTier = 0;
                else if (it->second.lodTier == 1 && dist >= nearRadius - kLodHysteresisMeters) desiredTier = 1;
            } else if (activeSlots_.size() >= kMaxActiveFoliageChunks) {
                continue;
            }

            const bool dirty = (it == activeSlots_.end()) ||
                               (it->second.scatteredGeneration != state.generation) ||
                               (it->second.scatteredParamsVersion != paramsVersion_) ||
                               (it->second.lodTier != desiredTier) ||
                               ((state.readyMask & ChunkReady::Foliage) == 0);
            if (!dirty) continue;

            candidates.push_back({e, coord.coord, dist, desiredTier});
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const ScatterCandidate& a, const ScatterCandidate& b) { return a.distMeters < b.distMeters; });

        const std::size_t budget = static_cast<std::size_t>(std::max(maxChunksPerFrame_, 1));
        if (candidates.size() > budget) candidates.resize(budget);
        pendingQueue_ = std::move(candidates);
    }

    void Render(EngineContext& ctx) override {
        // Libération différée de l'excédent du pool dans Render() (jamais dans Update()).
        while (freePool_.size() > kMaxFreePoolSlots) freePool_.pop_back();

        if (!enabled_ || !scatterProg_ || !scatterProg_->IsValid() || pendingQueue_.empty()) return;

        float oceanLevel         = ctx.environment.waterTime.x;
        float swampLevel         = ctx.environment.waterTime.y;
        float highMountainHeight = 1350.0f;
        if (const auto* hydro = ctx.registry.ctx().find<ActiveHydrologyContext>(); hydro && hydro->snapshot) {
            oceanLevel         = hydro->snapshot->params.oceanLevel;
            swampLevel         = hydro->snapshot->params.swampLevel;
            highMountainHeight = hydro->snapshot->params.highMountainHeight;
        }

        const std::uint32_t maxTotal = static_cast<std::uint32_t>(
            std::clamp(maxInstancesPerChunk_, 0, static_cast<int>(kFoliageMaxInstancesPerChunk)));
        const std::uint32_t cap0 = (maxTotal * 56u) / 100u;  // Grass
        const std::uint32_t cap1 = (maxTotal * 16u) / 100u;  // Shrub
        const std::uint32_t cap2 = (maxTotal * 20u) / 100u;  // Tree
        const std::uint32_t cap3 = maxTotal - cap0 - cap1 - cap2;

        const glm::uvec4 partBase{0u, cap0, cap0 + cap1, cap0 + cap1 + cap2};
        const glm::uvec4 partCap{cap0, cap1, cap2, cap3};

        std::array<DrawElementsIndirectCommand, kFoliageArchetypeCount> initCmds{};
        for (std::size_t a = 0; a < kFoliageArchetypeCount; ++a) {
            initCmds[a].count         = 36u;
            initCmds[a].instanceCount = 0u;
            initCmds[a].firstIndex    = 0u;
            initCmds[a].baseVertex    = 0;
            initCmds[a].baseInstance  = partBase[static_cast<glm::length_t>(a)];
        }

        FoliageParamsUbo params{};
        for (std::size_t b = 0; b < kBiomeCount; ++b) {
            params.densityMatrix[b] = glm::vec4(densityMatrix_[b][0], densityMatrix_[b][1],
                                                densityMatrix_[b][2], densityMatrix_[b][3]);
        }
        const float minS = std::min(minScale_, maxScale_);
        const float maxS = std::max(minScale_, maxScale_);
        const float landCos = std::cos(glm::radians(std::clamp(slopeLimitDeg_, 0.0f, 89.0f)));
        const float rockCos = std::cos(glm::radians(std::clamp(slopeLimitDeg_ + 18.0f, 0.0f, 82.0f)));
        params.placement0 = {globalDensity_, landCos, riverBankMargin_, minS};
        params.placement1 = {maxS, rockCos, oceanLevel, swampLevel};
        params.partBase   = partBase;
        params.partCap    = partCap;

        scatterProg_->Use();
        paramsUbo_.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::FoliageParams);
        countersSsbo_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageCounters);

        bool dispatchedAny = false;
        for (const ScatterCandidate& cand : pendingQueue_) {
            if (!ctx.registry.valid(cand.entity)) continue;
            auto& state  = ctx.registry.get<ChunkStateComponent>(cand.entity);
            auto& gpuRes = ctx.registry.get<ChunkGpuResources>(cand.entity);
            if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0 || gpuRes.biomeHydroTex == 0) {
                continue;
            }

            ChunkFoliageBinding& binding = AcquireBinding(cand.entity);

            countersSsbo_.ClearRangeZero(0, static_cast<GLsizeiptr>(4 * sizeof(std::uint32_t)));
            binding.slot.indirectCmdBuf.UploadSpan(std::span<const DrawElementsIndirectCommand>(initCmds));

            params.placement2 = {highMountainHeight, cand.desiredTier == 0 ? 1.0f : 0.0f,
                                 cand.desiredTier == 0 ? 1.0f : 0.5f, 0.0f};
            params.chunkInfo  = {cand.coord.x, cand.coord.y, seed_, 0};
            paramsUbo_.UploadObject(params);

            glBindTextureUnit(env::bind::tex::HeightNormal, gpuRes.heightNormalTex);
            glBindTextureUnit(env::bind::tex::BiomeHydro, gpuRes.biomeHydroTex);
            binding.slot.instanceSsbo.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances);
            binding.slot.indirectCmdBuf.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds);

            glDispatchCompute(8u, 8u, 1u);

            gpuRes.foliageInstanceSSBO      = binding.slot.instanceSsbo.Id();
            gpuRes.foliageIndirectCmdBuffer = binding.slot.indirectCmdBuf.Id();
            gpuRes.foliageInstanceCapacity  = kFoliageMaxInstancesPerChunk;
            gpuRes.foliageCommandCount      = kFoliageArchetypeCount;
            state.readyMask                |= ChunkReady::Foliage;

            binding.scatteredGeneration    = state.generation;
            binding.scatteredParamsVersion = paramsVersion_;
            binding.lodTier                = cand.desiredTier;
            ++totalDispatches_;
            dispatchedAny = true;
        }

        if (dispatchedAny) {
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);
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
        freePool_.clear();
        pendingQueue_.clear();
        paramsUbo_.Destroy();
        countersSsbo_.Destroy();
        scatterProg_ = nullptr;
    }

    void OnGui(EngineContext&) override {
        bool changed = false;

        const double vramMb =
            static_cast<double>(activeSlots_.size() + freePool_.size()) *
            (static_cast<double>(kFoliageMaxInstancesPerChunk) * sizeof(FoliageInstance) + 128.0) /
            (1024.0 * 1024.0);
        ImGui::Text("Chunks vegetation actifs : %zu / %zu | Pool libre : %zu (~%.0f Mio)",
                    activeSlots_.size(), kMaxActiveFoliageChunks, freePool_.size(), vramMb);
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
                                    static_cast<int>(kFoliageMaxInstancesPerChunk));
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
        changed |= ImGui::InputInt("Seed scatter", &seed_);
        ImGui::SliderInt("Chunks traites max / frame", &maxChunksPerFrame_, 1, 16);

        if (changed) ++paramsVersion_;
    }

private:
    ChunkFoliageBinding& AcquireBinding(entt::entity e) {
        if (auto it = activeSlots_.find(e); it != activeSlots_.end()) return it->second;

        ChunkFoliageBinding binding;
        if (!freePool_.empty()) {
            binding.slot = std::move(freePool_.back());
            freePool_.pop_back();
        } else {
            binding.slot.instanceSsbo.Create(
                static_cast<GLsizeiptr>(kFoliageMaxInstancesPerChunk * sizeof(FoliageInstance)),
                0, nullptr, "world.foliageInstances");
            binding.slot.indirectCmdBuf.Create(
                static_cast<GLsizeiptr>(kFoliageArchetypeCount * sizeof(DrawElementsIndirectCommand)),
                GL_DYNAMIC_STORAGE_BIT, nullptr, "world.foliageIndirectCmds");
        }
        return activeSlots_.emplace(e, std::move(binding)).first->second;
    }

    gpu::ShaderProgram* scatterProg_ = nullptr;
    gpu::GpuBuffer      paramsUbo_;
    gpu::GpuBuffer      countersSsbo_;

    std::unordered_map<entt::entity, ChunkFoliageBinding> activeSlots_;
    std::vector<PooledFoliageSlot>                        freePool_;
    std::vector<ScatterCandidate>                         pendingQueue_;

    std::uint32_t shaderGen_       = 0;
    std::uint32_t paramsVersion_   = 1;
    std::uint64_t totalDispatches_ = 0;

    bool  enabled_              = true;
    float globalDensity_        = 6.0f;
    int   maxInstancesPerChunk_ = 32768;
    float slopeLimitDeg_        = 38.0f;
    float riverBankMargin_      = 2.2f;
    float minScale_             = 0.72f;
    float maxScale_             = 1.32f;
    float lodDistance_          = 840.0f;
    int   seed_                 = 4242;
    int   maxChunksPerFrame_    = 4;
    // Densité relative par biome (lignes) et archétype (colonnes : herbe, buisson, arbre, rocher).
    std::array<std::array<float, kFoliageArchetypeCount>, kBiomeCount> densityMatrix_{{
        {0.00f, 0.00f, 0.00f, 0.00f},  // Ocean
        {0.18f, 0.08f, 0.00f, 0.32f},  // Beach
        {0.08f, 0.18f, 0.00f, 0.55f},  // Desert
        {1.05f, 0.30f, 0.08f, 0.10f},  // Plains
        {0.85f, 0.62f, 1.00f, 0.14f},  // Forest
        {0.90f, 0.90f, 1.15f, 0.06f},  // Jungle
        {0.85f, 0.55f, 0.48f, 0.04f},  // Swamp
        {0.20f, 0.10f, 0.25f, 0.92f},  // HighMountain (conifères limités par altitude dans le shader)
    }};
};

}  // namespace
REGISTER_SYSTEM_ORDERED(FoliageGpuScatterSystem, PassStage::WorldCompute, 10);
}  // namespace env::world

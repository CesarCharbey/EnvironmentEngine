// =============================================================================
//  src/world_engine/ChunkStreamingSystem.cpp                            [DEV 1]
//  Stage : WorldStreaming
//
//  Streaming des chunks autour de la caméra + LOD par chunk :
//   * chaque chunk a un niveau de détail (ChunkCoordComponent::lod) selon sa distance à la caméra :
//     LOD 0 = 256 texels, LOD 1 = 128, LOD 2 = 64 (voir ChunkLodResolution) ;
//   * un pool de textures GPU par LOD (VRAM / compute divisés par 4 puis 16 pour les chunks lointains) ;
//   * hystérésis sur les seuils (aucun va-et-vient aux frontières) et nombre de transitions limité par frame.
//  Un changement de LOD échange les textures du chunk ; BiomeHydrologySystem détecte le décalage
//  (cache.lod != coord.lod) et régénère le chunk dans la même frame, en priorité sur toute autre tâche.
// =============================================================================
#include <imgui.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "core/SystemRegistry.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/gpu/Texture2D.hpp"
#include <entt/entt.hpp>
#include <glm/gtx/norm.hpp>

namespace env::world {
namespace {

struct IVec2Hash {
    std::size_t operator()(const glm::ivec2& v) const noexcept {
        return std::hash<int>()(v.x) ^ (std::hash<int>()(v.y) << 1);
    }
};

struct PooledChunk {
    gpu::Texture2D heightNormalTex;
    gpu::Texture2D biomeHydroTex;
    std::uint8_t   lod = 0;
};

constexpr std::size_t kLodCount = kChunkLodCount;

/// Octets GPU d'un chunk au LOD donné : RGBA32F + RGBA16F.
constexpr double ChunkBytes(std::uint8_t lod) noexcept {
    const double res = static_cast<double>(ChunkLodResolution(lod));
    return res * res * (16.0 + 8.0);
}

class ChunkStreamingSystem final : public ISystemModule {
public:
    void Init(EngineContext&) override {
        // Pré-allocation par LOD d'après la surface de chaque couronne (disque réel + marge) ;
        // le pool de chaque LOD grandit ensuite à la demande.
        const float r  = static_cast<float>(viewRadiusChunks_);
        const float r0 = lodEnabled_ ? std::min(lodDistances_[0], r) : r;
        const float r1 = lodEnabled_ ? std::min(lodDistances_[1], r) : r;
        const float pi = 3.14159265f;
        const std::array<float, kLodCount> area = {pi * r0 * r0, pi * std::max(0.0f, r1 * r1 - r0 * r0),
                                                   pi * std::max(0.0f, r * r - r1 * r1)};
        for (std::size_t lod = 0; lod < kLodCount; ++lod) {
            const int count = std::min(static_cast<int>(area[lod] * 1.1f) + 24, maxFreeSlotsPerLod_);
            pools_[lod].reserve(static_cast<std::size_t>(count));
            for (int i = 0; i < count; ++i) pools_[lod].push_back(AllocateSlot(static_cast<std::uint8_t>(lod)));
        }
    }

    void Update(EngineContext& ctx) override {
        // Drainer l'anneau de retraite différée (3 frames) : aucune texture encore lue par le GPU n'est réécrite.
        retireSlot_ = (retireSlot_ + 1) % retiredPools_.size();
        for (std::size_t lod = 0; lod < kLodCount; ++lod) {
            auto& dst = pools_[lod];
            auto& src = retiredPools_[retireSlot_][lod];
            for (PooledChunk& pc : src) dst.push_back(std::move(pc));
            src.clear();
        }

        if (freezeStreaming_) {
            UpdateFocus(ctx);
            return;
        }

        const glm::dvec3 absoluteCamPos = RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        const glm::ivec2 centerChunk    = WorldToChunk(absoluteCamPos);
        const glm::vec2  camChunkF(static_cast<float>(absoluteCamPos.x / kChunkSizeMeters),
                                   static_cast<float>(absoluteCamPos.z / kChunkSizeMeters));

        // 1. Finalisation des évictions marquées à la frame N-1 (destruction sécurisée à N+1)
        toDestroy_.clear();
        auto view = ctx.registry.view<ChunkCoordComponent, ChunkStateComponent>(entt::exclude<MockChunkTag>);
        for (auto [entity, coord, state] : view.each()) {
            if (state.state == ChunkState::Evicting) {
                toDestroy_.push_back(entity);
            }
        }
        for (entt::entity entity : toDestroy_) {
            const auto& coord = ctx.registry.get<ChunkCoordComponent>(entity);
            auto it = activeResources_.find(entity);
            if (it != activeResources_.end()) {
                const std::uint8_t lod = it->second.lod;
                retiredPools_[retireSlot_][lod].push_back(std::move(it->second));
                activeResources_.erase(it);
            }
            ctx.registry.remove<ChunkGpuResources>(entity);
            chunkMap_.erase(coord.coord);
            ctx.registry.destroy(entity);
        }

        // 2. Marquage Evicting hors de unloadRadiusChunks_ + recensement / candidats de changement de LOD
        int evictions = 0;
        const float unloadSq = static_cast<float>(unloadRadiusChunks_ * unloadRadiusChunks_);
        activePerLod_.fill(0);
        lodSwapCandidates_.clear();
        for (auto [entity, coord, state] : view.each()) {
            const float distSq = glm::distance2(glm::vec2(centerChunk), glm::vec2(coord.coord));
            if (distSq > unloadSq) {
                if (state.state != ChunkState::Evicting && evictions < maxEvictionsPerFrame_) {
                    state.state = ChunkState::Evicting;
                    evictions++;
                }
            } else {
                state.lastTouchedTime = ctx.environment.waterTime.z;
            }
            if (state.state == ChunkState::Evicting) continue;

            activePerLod_[std::min<std::size_t>(coord.lod, kLodCount - 1)]++;
            if ((state.readyMask & ChunkReady::HeightNormal) != 0 && state.state == ChunkState::GpuReady) {
                const float        dist    = glm::length(glm::vec2(coord.coord) + 0.5f - camChunkF);
                const std::uint8_t desired = DesiredLod(dist, coord.lod);
                if (desired != coord.lod) lodSwapCandidates_.push_back({entity, desired, dist});
            }
        }

        // 2b. Transitions de LOD (les plus proches d'abord), limitées par frame
        swapsThisFrame_ = 0;
        std::sort(lodSwapCandidates_.begin(), lodSwapCandidates_.end(),
                  [](const LodSwap& a, const LodSwap& b) { return a.dist < b.dist; });
        for (const LodSwap& cand : lodSwapCandidates_) {
            if (swapsThisFrame_ >= maxLodSwapsPerFrame_) break;
            auto& pool = pools_[cand.lod];
            if (pool.empty()) {
                pendingSlotsNeeded_[cand.lod] = std::max(pendingSlotsNeeded_[cand.lod], 4);
                continue;
            }
            auto resIt = activeResources_.find(cand.entity);
            if (resIt == activeResources_.end()) continue;

            PooledChunk fresh = std::move(pool.back());
            pool.pop_back();
            PooledChunk old = std::move(resIt->second);

            auto& gpuRes           = ctx.registry.get<ChunkGpuResources>(cand.entity);
            gpuRes.heightNormalTex = fresh.heightNormalTex.Id();
            gpuRes.biomeHydroTex   = fresh.biomeHydroTex.Id();
            ctx.registry.get<ChunkCoordComponent>(cand.entity).lod = cand.lod;

            resIt->second = std::move(fresh);
            retiredPools_[retireSlot_][old.lod].push_back(std::move(old));
            ++swapsThisFrame_;
            ++totalSwaps_;
            // activePerLod_ n'est qu'un indicateur : recalculé à la frame suivante
        }

        // 3. Collecte et tri des chunks manquants par distance croissante à la caméra
        streamCandidates_.clear();
        const int viewSq = viewRadiusChunks_ * viewRadiusChunks_;

        for (int x = -viewRadiusChunks_; x <= viewRadiusChunks_; ++x) {
            for (int y = -viewRadiusChunks_; y <= viewRadiusChunks_; ++y) {
                const int dSq = x * x + y * y;
                if (dSq <= viewSq) {
                    glm::ivec2 target(centerChunk.x + x, centerChunk.y + y);
                    if (chunkMap_.find(target) == chunkMap_.end()) {
                        streamCandidates_.push_back({target, dSq});
                    }
                }
            }
        }

        std::sort(streamCandidates_.begin(), streamCandidates_.end(),
                  [](const StreamCandidate& a, const StreamCandidate& b) { return a.distSq < b.distSq; });

        // 4. Création des chunks les plus proches en priorité, directement au bon LOD
        int requests = 0;
        for (const auto& cand : streamCandidates_) {
            if (requests >= maxRequestsPerFrame_) break;

            const float        dist = glm::length(glm::vec2(cand.coord) + 0.5f - camChunkF);
            const std::uint8_t lod  = InitialLod(dist);
            auto&              pool = pools_[lod];
            if (pool.empty()) {
                pendingSlotsNeeded_[lod] = std::max(pendingSlotsNeeded_[lod], maxRequestsPerFrame_ - requests);
                continue;  // un LOD sans slot libre ne bloque pas les autres
            }

            entt::entity entity = ctx.registry.create();
            ctx.registry.emplace<ChunkCoordComponent>(entity, ChunkCoordComponent{cand.coord, lod});

            ChunkStateComponent s{};
            s.state = ChunkState::Requested;
            s.lastTouchedTime = ctx.environment.waterTime.z;
            ctx.registry.emplace<ChunkStateComponent>(entity, s);

            PooledChunk pc = std::move(pool.back());
            pool.pop_back();

            ChunkGpuResources resView{};
            resView.heightNormalTex = pc.heightNormalTex.Id();
            resView.biomeHydroTex   = pc.biomeHydroTex.Id();
            resView.foliageInstanceCapacity = kFoliageMaxInstancesPerChunk;
            resView.foliageCommandCount     = kFoliageArchetypeCount;
            ctx.registry.emplace<ChunkGpuResources>(entity, resView);

            activeResources_[entity] = std::move(pc);
            chunkMap_[cand.coord] = entity;
            requests++;
        }

        UpdateFocus(ctx);
    }

    void Render(EngineContext&) override {
        // Allocations GL différées (jamais dans Update) : au plus kMaxAllocPerFrame textures de chunk par frame
        int budget = kMaxAllocPerFrame;
        for (std::size_t lod = 0; lod < kLodCount && budget > 0; ++lod) {
            while (pendingSlotsNeeded_[lod] > 0 && budget > 0) {
                pools_[lod].push_back(AllocateSlot(static_cast<std::uint8_t>(lod)));
                pendingSlotsNeeded_[lod]--;
                budget--;
            }
        }
        // Libération des slots libres en excès (la VRAM d'un LOD sur-alloué n'est pas gardée indéfiniment)
        for (auto& pool : pools_) {
            while (static_cast<int>(pool.size()) > maxFreeSlotsPerLod_) pool.pop_back();
        }
    }

    void Shutdown(EngineContext& ctx) override {
        ctx.blackboard.UnpublishIfProducer(bb::WorldFocusHeightNormal, "Dev 1");
        ctx.blackboard.UnpublishIfProducer(bb::WorldFocusBiomeHydro, "Dev 1");

        auto view = ctx.registry.view<ChunkCoordComponent>(entt::exclude<MockChunkTag>);
        ctx.registry.destroy(view.begin(), view.end());

        activeResources_.clear();
        for (auto& pool : pools_) pool.clear();
        for (auto& ring : retiredPools_) {
            for (auto& pool : ring) pool.clear();
        }
        chunkMap_.clear();
    }

    void OnGui(EngineContext&) override {
        ImGui::SeparatorText("Streaming");
        ImGui::SliderInt("Rayon de vue (chunks)", &viewRadiusChunks_, 1, 32);
        ImGui::SliderInt("Rayon de dechargement (chunks)", &unloadRadiusChunks_, viewRadiusChunks_ + 1, 40);
        ImGui::SliderInt("Creations max / frame", &maxRequestsPerFrame_, 1, 32);
        ImGui::SliderInt("Evictions max / frame", &maxEvictionsPerFrame_, 1, 64);
        ImGui::Checkbox("Geler le streaming", &freezeStreaming_);

        ImGui::SeparatorText("LOD des chunks");
        ImGui::Checkbox("LOD dynamique", &lodEnabled_);
        ImGui::SliderFloat("Seuil LOD 1 (chunks)", &lodDistances_[0], 2.0f, 30.0f, "%.1f");
        lodDistances_[1] = std::max(lodDistances_[1], lodDistances_[0] + 1.0f);
        ImGui::SliderFloat("Seuil LOD 2 (chunks)", &lodDistances_[1], lodDistances_[0] + 1.0f, 40.0f, "%.1f");
        ImGui::SliderFloat("Hysteresis (chunks)", &lodHysteresis_, 0.0f, 4.0f, "%.2f");
        ImGui::SliderInt("Transitions LOD max / frame", &maxLodSwapsPerFrame_, 1, 32);
        ImGui::SliderInt("Slots libres max / LOD", &maxFreeSlotsPerLod_, 8, 512);

        double activeMb = 0.0, poolMb = 0.0;
        for (std::size_t lod = 0; lod < kLodCount; ++lod) {
            const auto l = static_cast<std::uint8_t>(lod);
            const double mb = ChunkBytes(l) / (1024.0 * 1024.0);
            activeMb += mb * activePerLod_[lod];
            poolMb   += mb * static_cast<double>(pools_[lod].size());
            ImGui::Text("LOD %zu (%u px) : %d chunks | %zu slots libres | %.2f Mo/chunk", lod, ChunkLodResolution(l),
                        activePerLod_[lod], pools_[lod].size(), mb);
        }
        ImGui::Text("Chunks GPU : %zu actifs | VRAM actifs %.0f Mo + libres %.0f Mo", activeResources_.size(), activeMb,
                    poolMb);
        ImGui::Text("Transitions LOD : %d cette frame, %llu au total", swapsThisFrame_,
                    static_cast<unsigned long long>(totalSwaps_));
        const double lod0Only = ChunkBytes(0) * static_cast<double>(activeResources_.size()) / (1024.0 * 1024.0);
        ImGui::Text("Gain VRAM vs tout en LOD 0 : %.0f Mo (%.0f %%)", lod0Only - activeMb,
                    lod0Only > 0.0 ? 100.0 * (lod0Only - activeMb) / lod0Only : 0.0);
    }

private:
    struct LodSwap {
        entt::entity entity;
        std::uint8_t lod;
        float        dist;
    };

    /// Nouveau chunk : LOD direct par distance (aucune hystérésis).
    std::uint8_t InitialLod(float dist) const {
        if (!lodEnabled_) return 0;
        std::uint8_t lod = 0;
        while (lod < kLodCount - 1 && dist > lodDistances_[lod]) ++lod;
        return lod;
    }

    /// Chunk existant : changement de LOD uniquement au-delà du seuil +/- hystérésis (évite le popping en boucle).
    std::uint8_t DesiredLod(float dist, std::uint8_t current) const {
        if (!lodEnabled_) return 0;
        int lod = std::min<int>(current, static_cast<int>(kLodCount) - 1);
        while (lod < static_cast<int>(kLodCount) - 1 && dist > lodDistances_[lod] + lodHysteresis_) ++lod;
        while (lod > 0 && dist < lodDistances_[lod - 1] - lodHysteresis_) --lod;
        return static_cast<std::uint8_t>(lod);
    }

    PooledChunk AllocateSlot(std::uint8_t lod) const {
        const GLsizei res = static_cast<GLsizei>(ChunkLodResolution(lod));

        gpu::Texture2D::Desc hDesc;
        hDesc.width = res;
        hDesc.height = res;
        hDesc.internalFormat = GL_RGBA32F;
        hDesc.levels = 1;
        hDesc.sampler.minFilter = GL_LINEAR;
        hDesc.sampler.magFilter = GL_LINEAR;
        hDesc.sampler.wrapS = GL_CLAMP_TO_EDGE;
        hDesc.sampler.wrapT = GL_CLAMP_TO_EDGE;
        hDesc.debugName = "chunk.heightNormal";

        gpu::Texture2D::Desc bDesc;
        bDesc.width = res;
        bDesc.height = res;
        bDesc.internalFormat = GL_RGBA16F;
        bDesc.levels = 1;
        bDesc.sampler.minFilter = GL_LINEAR;
        bDesc.sampler.magFilter = GL_LINEAR;
        bDesc.sampler.wrapS = GL_CLAMP_TO_EDGE;
        bDesc.sampler.wrapT = GL_CLAMP_TO_EDGE;
        bDesc.debugName = "chunk.biomeHydro";

        PooledChunk pc;
        pc.heightNormalTex.Create(hDesc);
        pc.biomeHydroTex.Create(bDesc);
        pc.lod = lod;
        return pc;
    }

    void UpdateFocus(EngineContext& ctx) {
        const glm::dvec3 absoluteCamPos = RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        const glm::ivec2 centerChunk = WorldToChunk(absoluteCamPos);

        auto it = chunkMap_.find(centerChunk);
        if (it != chunkMap_.end()) {
            const auto& state = ctx.registry.get<ChunkStateComponent>(it->second);
            if ((state.readyMask & ChunkReady::HeightNormal) != 0 && state.state != ChunkState::Evicting) {
                auto resIt = activeResources_.find(it->second);
                if (resIt != activeResources_.end()) {
                    ctx.blackboard.PublishTexture(bb::WorldFocusHeightNormal, resIt->second.heightNormalTex, "Dev 1");
                    ctx.blackboard.PublishTexture(bb::WorldFocusBiomeHydro,   resIt->second.biomeHydroTex,   "Dev 1");
                }
            }
        }
    }

    static constexpr int kMaxAllocPerFrame = 32;

    int   viewRadiusChunks_     = 14;
    int   unloadRadiusChunks_   = 16;
    int   maxRequestsPerFrame_  = 24;
    int   maxEvictionsPerFrame_ = 28;
    bool  freezeStreaming_      = false;

    // LOD : seuils en chunks (distance caméra -> centre du chunk) : LOD 0 < [0] <= LOD 1 < [1] <= LOD 2
    bool  lodEnabled_           = true;
    float lodDistances_[kLodCount - 1] = {7.0f, 11.5f};
    float lodHysteresis_        = 1.0f;
    int   maxLodSwapsPerFrame_  = 10;
    int   maxFreeSlotsPerLod_   = 96;

    std::array<int, kLodCount> pendingSlotsNeeded_{};
    std::array<int, kLodCount> activePerLod_{};
    int                        swapsThisFrame_ = 0;
    std::uint64_t              totalSwaps_     = 0;

    std::array<std::vector<PooledChunk>, kLodCount>                  pools_;
    std::array<std::array<std::vector<PooledChunk>, kLodCount>, 3>   retiredPools_;
    std::size_t                                                      retireSlot_ = 0;
    struct StreamCandidate {
        glm::ivec2 coord{0};
        int        distSq = 0;
    };
    std::vector<entt::entity>    toDestroy_;
    std::vector<StreamCandidate> streamCandidates_;
    std::vector<LodSwap>         lodSwapCandidates_;
    std::unordered_map<entt::entity, PooledChunk> activeResources_;
    std::unordered_map<glm::ivec2, entt::entity, IVec2Hash> chunkMap_;
};

}  // namespace
REGISTER_SYSTEM(ChunkStreamingSystem, PassStage::WorldStreaming);
}  // namespace env::world

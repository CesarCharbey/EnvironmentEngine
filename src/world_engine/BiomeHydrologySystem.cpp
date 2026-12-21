// =============================================================================
//  src/world_engine/BiomeHydrologySystem.cpp                            [DEV 1]
//  Stage : WorldCompute (ordre 0)
//  Orchestre : UBO des paramètres, cache LRU par plaque tectonique
//  (arXiv:2610.00301v1) et génération GPU des chunks à la résolution de leur LOD.
//
//  Performance & déterminisme :
//   * Chaque plaque Voronoi (plateCell) génère son réseau fluvial une seule fois
//     en arrière-plan, puis reste en cache LRU -> zéro disparition ni déconnexion
//     de rivières lors des déplacements.
//   * Culling spatial des segments par chunk (ChunkEdgeCuller) + hash par chunk.
// =============================================================================
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <future>
#include <memory>
#include <unordered_map>
#include <vector>

#include <imgui.h>
#include <glad/glad.h>
#include <entt/entt.hpp>
#include <glm/glm.hpp>

#include "contracts/GpuBindings.hpp"
#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/SystemRegistry.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/Texture2D.hpp"
#include "world_engine/CaveSurfaceNets.hpp"
#include "world_engine/ChunkEdgeCulling.hpp"
#include "world_engine/HydrologyBridge.hpp"
#include "world_engine/MacroHydrologyGraph.hpp"
#include "world_engine/WorldGenParams.hpp"
#include "world_engine/WorldTerrainCpu.hpp"

namespace env::world {
namespace {

using Clock = std::chrono::steady_clock;

inline std::uint64_t PlateKey(glm::ivec2 c) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.x)) << 32) | static_cast<std::uint32_t>(c.y);
}

/// État de génération d'un chunk (composant local à ce système).
struct ChunkGenCache {
    std::uint32_t paramsEpoch = 0;    ///< epoch des paramètres de la dernière génération (0 = jamais généré)
    std::uint32_t graphEpoch  = 0;    ///< epoch du graphe pour lequel edgeHash est à jour
    std::uint32_t heightEpoch = 0;    ///< epoch des paramètres pour lesquels heightRange est valide
    std::uint64_t edgeHash    = 0;    ///< hash des segments de rivière utilisés à la dernière génération
    std::uint8_t  lod         = 255;  ///< LOD des textures générées
};

struct CachedPlate {
    glm::ivec2             cell{0};
    std::vector<MacroEdge> edges;
    std::uint64_t          lastUsedTick = 0;
};

/// Calcul asynchrone d'une plaque (un seul job à la fois ; adresse stable).
struct PlateJob {
    std::future<void>      future;
    glm::ivec2             plateCell{0};
    std::uint32_t          paramsEpoch = 0;
    WorldGenParams         params;
    std::vector<MacroNode> nodes;
    std::vector<MacroEdge> edges;
    MacroGraphScratch      scratch;
    double                 buildMs = 0.0;
    bool                   running = false;
};

constexpr int         kMaxEdgesPerChunk       = 1024;
constexpr int         kMaxChunksPerFrameLimit = 32;
constexpr int         kMaxHashChecksPerFrame  = 2048; // vérifie rapidement tous les chunks actifs après chargement d'une plaque
constexpr int         kMaxCachedPlates        = 25;   // voisinage 5x5 préchargé autour de la caméra
constexpr std::size_t kUploadRingSize         = 4;
constexpr int         kHorizonRes             = 1024;
constexpr int         kHorizonTiles           = kHorizonRes / 16;  // 64x64 tuiles de 512 m
constexpr std::size_t kHorizonGridHeaderUints = static_cast<std::size_t>(kHorizonTiles) * kHorizonTiles * 2u;
constexpr std::size_t kHorizonGridMaxUints    = 131072;
constexpr float       kHorizonExtent          = 32768.0f;
constexpr int         kHorizonSnapChunks      = 4;

class BiomeHydrologySystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        computeTerrain_ = &ctx.shaders.LoadCompute("world.terrain_fbm", "world/terrain_fbm.comp");
        lastShaderGen_  = computeTerrain_->Generation();
        horizonProg_    = &ctx.shaders.LoadCompute("world.horizon_macro", "world/horizon_macro.comp");
        horizonShaderGen_ = horizonProg_->Generation();

        for (std::size_t i = 0; i < horizonMacroTex_.size(); ++i) {
            gpu::Texture2D::Desc hDesc{};
            hDesc.width             = kHorizonRes;
            hDesc.height            = kHorizonRes;
            hDesc.internalFormat    = GL_RGBA32F;
            hDesc.levels            = 1;
            hDesc.sampler.minFilter = GL_LINEAR;
            hDesc.sampler.magFilter = GL_LINEAR;
            hDesc.sampler.wrapS     = GL_CLAMP_TO_EDGE;
            hDesc.sampler.wrapT     = GL_CLAMP_TO_EDGE;
            hDesc.debugName         = (i == 0) ? "world.horizonMacroA" : "world.horizonMacroB";
            horizonMacroTex_[i].Create(hDesc);
        }
        horizonFront_ = 0;
        ctx.blackboard.PublishTexture(bb::WorldHydroMacroMap, horizonMacroTex_[horizonFront_], "Dev 1");

        for (std::size_t i = 0; i < kUploadRingSize; ++i) {
            paramsUboRing_[i].Create(sizeof(BiomeHydroParamsUbo), GL_DYNAMIC_STORAGE_BIT, nullptr,
                                     "world.biomeHydroParams");
            chunkEdgesRing_[i].Create(
                static_cast<GLsizeiptr>(kMaxChunksPerFrameLimit) * kMaxEdgesPerChunk * sizeof(MacroEdge),
                GL_DYNAMIC_STORAGE_BIT, nullptr, "hydro.chunkEdges");
        }
        nodesBuffer_.Create(static_cast<GLsizeiptr>(kMacroGraphMaxNodes) * sizeof(MacroNode), GL_DYNAMIC_STORAGE_BIT,
                            nullptr, "hydro.macroNodes");
        edgesBuffer_.Create(static_cast<GLsizeiptr>(kMacroGraphMaxEdges) * sizeof(MacroEdge), GL_DYNAMIC_STORAGE_BIT,
                            nullptr, "hydro.macroEdges");
        horizonEdgeGridBuf_.Create(static_cast<GLsizeiptr>(kHorizonGridMaxUints * sizeof(std::uint32_t)),
                                   GL_DYNAMIC_STORAGE_BIT, nullptr, "world.horizonEdgeGrid");
        horizonGridStaging_.resize(kHorizonGridHeaderUints, 0u);
        job_      = std::make_unique<PlateJob>();
        graphJob_ = std::make_unique<ActiveGraphBuildJob>();

        ctx.blackboard.PublishBuffer(bb::WorldHydroGraphNodes, nodesBuffer_, "Dev 1");
        ctx.blackboard.PublishBuffer(bb::WorldHydroGraphEdges, edgesBuffer_, "Dev 1");
    }

    void Update(EngineContext& ctx) override {
        ctx.environment.waterTime.x = params_.oceanLevel;
        ctx.environment.waterTime.y = params_.swampLevel;

        const glm::dvec3 absoluteCamPos =
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        camChunk_ = glm::vec2(static_cast<float>(absoluteCamPos.x / kChunkSizeMeters),
                              static_cast<float>(absoluteCamPos.z / kChunkSizeMeters));
        const glm::vec2 camXZ(static_cast<float>(absoluteCamPos.x), static_cast<float>(absoluteCamPos.z));
        camXZ_ = camXZ;

        const glm::ivec2 currentPlate = WorldPosToPlateCell(camXZ, params_);
        if (currentPlate != camPlate_) {
            camPlate_    = currentPlate;
            platesDirty_ = true;
        }
    }

    void Render(EngineContext& ctx) override {
        if (!computeTerrain_ || !computeTerrain_->IsValid()) return;

        if (computeTerrain_->Generation() != lastShaderGen_) {
            lastShaderGen_ = computeTerrain_->Generation();
            ++paramsEpoch_;
        }

        UpdatePlateCache();
        if (snapshotDirty_ && latestSnapshot_) {
            ctx.registry.ctx().insert_or_assign<ActiveHydrologyContext>(ActiveHydrologyContext{latestSnapshot_});
            snapshotDirty_ = false;
        }
        UpdateHorizonMacro(ctx);
        GenerateChunks(ctx);
    }

    void Shutdown(EngineContext& ctx) override {
        if (job_ && job_->running) job_->future.wait();
        if (graphJob_ && graphJob_->running) graphJob_->future.wait();
        ctx.blackboard.UnpublishIfProducer(bb::WorldHydroMacroMap, "Dev 1");
        ctx.blackboard.UnpublishIfProducer(bb::WorldHydroGraphNodes, "Dev 1");
        ctx.blackboard.UnpublishIfProducer(bb::WorldHydroGraphEdges, "Dev 1");
        for (auto& tex : horizonMacroTex_) tex.Destroy();
        for (std::size_t i = 0; i < kUploadRingSize; ++i) {
            paramsUboRing_[i].Destroy();
            chunkEdgesRing_[i].Destroy();
        }
        nodesBuffer_.Destroy();
        edgesBuffer_.Destroy();
        horizonEdgeGridBuf_.Destroy();
    }

    void OnGui(EngineContext&) override {
        bool changed = false;

        ImGui::SeparatorText("Niveaux d'eau (GlobalEnvironmentUBO)");
        changed |= ImGui::SliderFloat("Niveau ocean (waterTime.x)", &params_.oceanLevel, -50.0f, 100.0f, "%.2f m");
        changed |= ImGui::SliderFloat("Niveau marais (waterTime.y)", &params_.swampLevel, -20.0f, 100.0f, "%.2f m");

        ImGui::SeparatorText("Socle continental & montagnes");
        changed |= ImGui::InputInt("Seed", &params_.seed);
        changed |= ImGui::SliderFloat("Echelle continentale", &params_.continentScale, 500.0f, 50000.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Echelle montagnes", &params_.mountainScale, 50.0f, 8000.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Amplitude verticale", &params_.heightAmplitude, 10.0f, 4500.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderInt("Octaves", &params_.octaves, 1, 10);
        changed |= ImGui::SliderFloat("Lacunarite", &params_.lacunarity, 1.5f, 3.0f);
        changed |= ImGui::SliderFloat("Gain", &params_.gain, 0.2f, 0.8f);
        changed |= ImGui::SliderFloat("Domain warp", &params_.domainWarp, 0.0f, 800.0f, "%.0f m");

        ImGui::SeparatorText("Hydrologie par plaques (arXiv:2610.00301)");
        changed |= ImGui::SliderFloat("Debit minimal affluent", &params_.minRiverFlow, 1.0f, 40.0f, "%.1f");
        changed |= ImGui::SliderFloat("Amplitude meandres", &params_.meanderStrength, 0.0f, 200.0f, "%.0f m");
        ImGui::Text("Plaque camera : (%d, %d) | Taille plaque : %.0f m", camPlate_.x, camPlate_.y,
                    PlateSizeMeters(params_));
        ImGui::Text("Plaques en cache : %zu / %d (actives 3x3 : %d) | Segments : %d", plateCache_.size(),
                    kMaxCachedPlates, activePlateCount_, macroEdgeCount_);

        ImGui::SeparatorText("Hydrologie meso");
        changed |= ImGui::DragFloatRange2("Largeur riviere", &params_.riverWidthMin, &params_.riverWidthMax, 0.5f,
                                          1.0f, 200.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Profondeur du lit", &params_.riverDepth, 0.5f, 30.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Largeur des berges", &params_.bankWidth, 1.0f, 100.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Seuil de marais (pente)", &params_.marshSlopeThreshold, 0.0f, 0.2f, "%.3f");

        ImGui::SeparatorText("Biomes");
        changed |= ImGui::SliderFloat("Echelle humidite", &params_.moistureScale, 1000.0f, 100000.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Hauteur plage max", &params_.beachMaxHeight, 0.0f, 20.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Hauteur haute montagne", &params_.highMountainHeight, 100.0f, 3000.0f, "%.0f m");

        ImGui::SeparatorText("Erosion & geomorphologie");
        bool detailChanged = false;
        detailChanged |= ImGui::SliderFloat("Force erosion ravines", &params_.erosionStrength, 0.0f, 2.5f, "%.2f");
        detailChanged |= ImGui::SliderFloat("Acuite des cretes", &params_.ridgeSharpness, 0.3f, 2.0f, "%.2f");
        detailChanged |= ImGui::SliderFloat("Strates rocheuses", &params_.strataStrength, 0.0f, 2.5f, "%.2f");
        detailChanged |= ImGui::SliderFloat("Micro-relief sol", &params_.microReliefStrength, 0.0f, 2.0f, "%.2f");

        ImGui::SeparatorText("Budget");
        ImGui::SliderInt("Chunks generes max / frame", &params_.maxChunksPerFrame, 1, kMaxChunksPerFrameLimit);

        if (changed || ImGui::Button("Forcer regeneration")) {
            if (graphJob_ && graphJob_->running) {
                graphJob_->future.wait();
                graphJob_->future.get();
                graphJob_->running = false;
            }
            ++paramsEpoch_;
            plateCache_.clear();
            cullerOwner_.reset();
            platesDirty_     = true;
            syncCenterPlate_ = true;
        } else if (detailChanged) {
            ++paramsEpoch_;
            if (latestSnapshot_) {
                auto updated    = std::make_shared<HydrologySnapshot>(*latestSnapshot_);
                updated->params = params_;
                updated->paramsEpoch = paramsEpoch_;
                latestSnapshot_ = std::move(updated);
                snapshotDirty_  = true;
            }
        }

        ImGui::SeparatorText("Compteurs generation");
        ImGui::Text("Chunks regeneres : %d cette frame (%d invalides, %d obsoletes) | file : %d",
                    stats_.generatedThisFrame, stats_.invalidThisFrame, stats_.staleThisFrame, stats_.backlog);
        ImGui::Text("Total regeneres : %llu | verifs hash : %d",
                    static_cast<unsigned long long>(stats_.totalGenerated), stats_.hashChecksThisFrame);
        const double avgEdges = stats_.window > 0 ? static_cast<double>(stats_.windowEdges) / stats_.window : 0.0;
        const double noRiver  = stats_.window > 0 ? 100.0 * static_cast<double>(stats_.windowNoRiver) / stats_.window : 0.0;
        ImGui::Text("Segments testes / chunk : %.1f (actifs : %d) | chunks sans riviere : %.0f %%", avgEdges,
                    macroEdgeCount_, noRiver);
        ImGui::Text("Derniere plaque : %.2f ms (%s)", stats_.lastGraphMs, stats_.lastGraphAsync ? "thread" : "sync");
        if (job_ && job_->running) ImGui::SameLine(), ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "[calcul]");
        if (ImGui::Button("Reinitialiser moyennes")) stats_.window = stats_.windowEdges = stats_.windowNoRiver = 0;
    }

private:
    struct Candidate {
        entt::entity entity;
        int          priority;
        float        distSq;
    };
    struct ChunkJob {
        entt::entity  entity;
        std::uint32_t edgeOffset;
        std::uint32_t edgeCount;
        std::uint64_t edgeHash;
    };
    struct Stats {
        int           generatedThisFrame  = 0;
        int           invalidThisFrame    = 0;
        int           staleThisFrame      = 0;
        int           backlog             = 0;
        int           hashChecksThisFrame = 0;
        std::uint64_t totalGenerated      = 0;
        std::uint64_t windowEdges         = 0;
        std::uint64_t windowNoRiver       = 0;
        std::uint64_t window              = 0;
        double        lastGraphMs         = 0.0;
        bool          lastGraphAsync      = false;
    };

    // ------------------------------------------------------------------ cache LRU par plaque
    void EvictLruPlates() {
        while (static_cast<int>(plateCache_.size()) > kMaxCachedPlates) {
            auto oldest = plateCache_.begin();
            for (auto it = plateCache_.begin(); it != plateCache_.end(); ++it) {
                if (it->second.lastUsedTick < oldest->second.lastUsedTick) oldest = it;
            }
            plateCache_.erase(oldest);
        }
    }

    struct ActiveGraphBuildJob {
        std::future<void>                  future;
        std::uint32_t                      paramsEpoch = 0;
        int                                plateCount  = 0;
        std::shared_ptr<HydrologySnapshot> snapshot;
        ChunkEdgeCuller                    culler;
        bool                               running = false;
    };

    void GatherActiveEdges(std::vector<MacroEdge>& outEdges, int& outPlateCount) {
        static constexpr std::array<glm::ivec2, 9> kOffsets = {{
            {0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1},
            {-1, -1}, {1, -1}, {-1, 1}, {1, 1}
        }};
        outEdges.clear();
        outPlateCount = 0;
        ++lruTick_;
        for (const glm::ivec2& off : kOffsets) {
            const glm::ivec2 c  = camPlate_ + off;
            auto             it = plateCache_.find(PlateKey(c));
            if (it == plateCache_.end()) continue;
            it->second.lastUsedTick = lruTick_;
            ++outPlateCount;
            const auto& pe = it->second.edges;
            const std::size_t room =
                static_cast<std::size_t>(kMacroGraphMaxEdges) > outEdges.size()
                    ? static_cast<std::size_t>(kMacroGraphMaxEdges) - outEdges.size()
                    : 0;
            const std::size_t take = std::min(pe.size(), room);
            outEdges.insert(outEdges.end(), pe.begin(), pe.begin() + static_cast<std::ptrdiff_t>(take));
        }
    }

    void ApplyCompletedGraph(std::shared_ptr<HydrologySnapshot> snap, ChunkEdgeCuller& builtCuller, int plateCount) {
        std::swap(culler_, builtCuller);
        cullerOwner_      = snap;
        macroEdgeCount_   = static_cast<int>(snap->edges.size());
        activePlateCount_ = plateCount;
        if (!snap->edges.empty()) edgesBuffer_.Upload(snap->edges.data(), snap->edges.size() * sizeof(MacroEdge));
        const std::uint32_t nextEpoch = ++graphEpoch_;
        snap->graphEpoch              = nextEpoch;
        latestSnapshot_               = std::move(snap);
        snapshotDirty_                = true;
    }

    void RebuildActiveEdgeListSync() {
        auto snap         = std::make_shared<HydrologySnapshot>();
        snap->paramsEpoch = paramsEpoch_;
        snap->params      = params_;
        int plateCount    = 0;
        GatherActiveEdges(snap->edges, plateCount);
        snap->caveSegments = TagTunnelEdgesAndBuildCaves(snap->edges, snap->params);
        ChunkEdgeCuller builtCuller;
        builtCuller.Build(snap->edges, snap->params);
        ApplyCompletedGraph(std::move(snap), builtCuller, plateCount);
        platesDirty_ = false;
    }

    void UpdatePlateCache() {
        // 0. Récupère le résultat du build graphe / cavernes / culler terminé en arrière-plan
        if (graphJob_->running && graphJob_->future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            graphJob_->future.get();
            graphJob_->running = false;
            if (graphJob_->paramsEpoch == paramsEpoch_ && graphJob_->snapshot) {
                ApplyCompletedGraph(std::move(graphJob_->snapshot), graphJob_->culler, graphJob_->plateCount);
            } else {
                graphJob_->snapshot.reset();
            }
        }

        // 1. Récupère le résultat d'une plaque terminée en arrière-plan
        if (job_->running && job_->future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            job_->future.get();
            job_->running = false;
            if (job_->paramsEpoch == paramsEpoch_) {
                CachedPlate cp;
                cp.cell         = job_->plateCell;
                cp.edges        = std::move(job_->edges);
                cp.lastUsedTick = ++lruTick_;
                plateCache_[PlateKey(cp.cell)] = std::move(cp);
                EvictLruPlates();
                stats_.lastGraphMs    = job_->buildMs;
                stats_.lastGraphAsync = true;
                platesDirty_          = true;
            }
        }

        // 2. Plaque centrale manquante au démarrage / changement de paramètres : calcul synchrone immédiat
        if (syncCenterPlate_ || plateCache_.find(PlateKey(camPlate_)) == plateCache_.end()) {
            if (syncCenterPlate_ && job_->running) {
                job_->future.wait();
                job_->future.get();
                job_->running = false;
            }
            if (syncCenterPlate_ && graphJob_->running) {
                graphJob_->future.wait();
                graphJob_->future.get();
                graphJob_->running = false;
                graphJob_->snapshot.reset();
            }
            if (plateCache_.find(PlateKey(camPlate_)) == plateCache_.end()) {
                const auto t0 = Clock::now();
                std::vector<MacroNode> tmpNodes;
                std::vector<MacroEdge> tmpEdges;
                BuildPlateHydrology(camPlate_, params_, tmpNodes, tmpEdges, syncScratch_);
                stats_.lastGraphMs    = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                stats_.lastGraphAsync = false;

                if (!tmpNodes.empty()) {
                    const std::size_t n = std::min<std::size_t>(tmpNodes.size(), kMacroGraphMaxNodes);
                    nodesBuffer_.Upload(tmpNodes.data(), n * sizeof(MacroNode));
                }
                CachedPlate cp{camPlate_, std::move(tmpEdges), ++lruTick_};
                plateCache_[PlateKey(camPlate_)] = std::move(cp);
                EvictLruPlates();
                platesDirty_ = true;
            }
            syncCenterPlate_ = false;
        }

        // 3. Préchargement en tâche de fond : d'abord le 3x3 actif, puis la couronne 5x5 la plus proche de la caméra
        if (!job_->running) {
            bool       found   = false;
            glm::ivec2 missing = camPlate_;
            int        bestD2  = 999;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const glm::ivec2 c = camPlate_ + glm::ivec2(dx, dz);
                    if (plateCache_.find(PlateKey(c)) != plateCache_.end()) continue;
                    const int d2 = dx * dx + dz * dz;
                    if (d2 < bestD2) {
                        bestD2  = d2;
                        missing = c;
                        found   = true;
                    }
                }
            }
            if (!found) {
                const float     plateSz = PlateSizeMeters(params_);
                const glm::vec2 plateOrigin = glm::vec2(camPlate_) * plateSz;
                const float     localU  = (camXZ_.x - plateOrigin.x) / plateSz;
                const float     localV  = (camXZ_.y - plateOrigin.y) / plateSz;
                // Préchargement 5x5 uniquement quand la caméra s'approche d'un bord de sa plaque
                if (std::max(std::abs(localU - 0.5f), std::abs(localV - 0.5f)) > 0.15f) {
                    const float maxPrefetchD2 = (1.6f * plateSz) * (1.6f * plateSz);
                    float       bestCamD2     = maxPrefetchD2;
                    for (int dz = -2; dz <= 2; ++dz) {
                        for (int dx = -2; dx <= 2; ++dx) {
                            if (std::abs(dx) <= 1 && std::abs(dz) <= 1) continue;
                            const glm::ivec2 c = camPlate_ + glm::ivec2(dx, dz);
                            if (plateCache_.find(PlateKey(c)) != plateCache_.end()) continue;
                            const glm::vec2 center = (glm::vec2(c) + 0.5f) * plateSz;
                            const glm::vec2 delta  = center - camXZ_;
                            const float     d2     = glm::dot(delta, delta);
                            if (d2 < bestCamD2) {
                                bestCamD2 = d2;
                                missing   = c;
                                found     = true;
                            }
                        }
                    }
                }
            }
            if (found) {
                job_->plateCell   = missing;
                job_->paramsEpoch = paramsEpoch_;
                job_->params      = params_;
                job_->running     = true;
                PlateJob* job     = job_.get();
                job->future       = std::async(std::launch::async, [job] {
                    const auto t0 = Clock::now();
                    BuildPlateHydrology(job->plateCell, job->params, job->nodes, job->edges, job->scratch);
                    job->buildMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                });
            }
        }

        // 4. Reconstruire le graphe actif (synchrone au démarrage/reset, asynchrone sinon)
        if (platesDirty_) {
            if (!cullerOwner_) {
                RebuildActiveEdgeListSync();
            } else if (!graphJob_->running) {
                auto snap         = std::make_shared<HydrologySnapshot>();
                snap->paramsEpoch = paramsEpoch_;
                snap->params      = params_;
                int plateCount    = 0;
                GatherActiveEdges(snap->edges, plateCount);
                graphJob_->paramsEpoch = paramsEpoch_;
                graphJob_->plateCount  = plateCount;
                graphJob_->snapshot    = std::move(snap);
                graphJob_->running     = true;
                platesDirty_           = false;
                ActiveGraphBuildJob* gj = graphJob_.get();
                gj->future = std::async(std::launch::async, [gj] {
                    gj->snapshot->caveSegments = TagTunnelEdgesAndBuildCaves(gj->snapshot->edges, gj->snapshot->params);
                    gj->culler.Build(gj->snapshot->edges, gj->snapshot->params);
                });
            }
        }
    }

    void UpdateHorizonMacro(EngineContext& ctx) {
        if (!horizonProg_ || !horizonProg_->IsValid()) return;
        const glm::dvec3 absCam =
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        const glm::ivec2 camC = WorldToChunk(absCam);
        const glm::ivec2 snapC(env::detail::FloorDiv(camC.x, kHorizonSnapChunks) * kHorizonSnapChunks,
                               env::detail::FloorDiv(camC.y, kHorizonSnapChunks) * kHorizonSnapChunks);
        const std::uint32_t sGen = horizonProg_->Generation();
        const bool          graphReady = (cullerOwner_ != nullptr && !cullerOwner_->edges.empty());
        const bool          graphNeedRefresh =
            graphReady &&
            (horizonGraphEpoch_ == 0 ||
             (horizonGraphEpoch_ != graphEpoch_ && (activePlateCount_ >= 9 || horizonPlateCount_ >= 9)));
        if (horizonValid_ && snapC == horizonCenterChunk_ && horizonParamsEpoch_ == paramsEpoch_ &&
            sGen == horizonShaderGen_ && !graphNeedRefresh) {
            return;
        }

        uploadRingIdx_ = (uploadRingIdx_ + 1) % kUploadRingSize;
        gpu::GpuBuffer& frameUbo = paramsUboRing_[uploadRingIdx_];
        frameUbo.UploadObject(BuildBiomeHydroParamsUbo(params_, 0));
        frameUbo.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::BiomeHydroParams);

        constexpr int    kTexelsPerChunk = kHorizonRes / static_cast<int>(kHorizonExtent / kChunkSizeMeters);
        const glm::ivec2 shiftTexels     = (snapC - horizonCenterChunk_) * kTexelsPerChunk;
        const bool       canScroll       = horizonValid_ && !graphNeedRefresh && horizonParamsEpoch_ == paramsEpoch_ &&
                                           sGen == horizonShaderGen_ &&
                                           std::abs(shiftTexels.x) < kHorizonRes &&
                                           std::abs(shiftTexels.y) < kHorizonRes;

        const glm::vec2 originW = glm::vec2(snapC) * kChunkSizeMeters - glm::vec2(kHorizonExtent * 0.5f);

        // Construction de la grille spatiale de tuiles 64x64 (512 m) pour creuser les vallées fluviales dans l'horizon
        horizonGridStaging_.assign(kHorizonGridHeaderUints, 0u);
        auto appendTileRange = [&](int tx0, int ty0, int tx1, int ty1) {
            if (!graphReady) return;
            tx0 = std::clamp(tx0, 0, kHorizonTiles - 1);
            ty0 = std::clamp(ty0, 0, kHorizonTiles - 1);
            tx1 = std::clamp(tx1, 0, kHorizonTiles - 1);
            ty1 = std::clamp(ty1, 0, kHorizonTiles - 1);
            for (int ty = ty0; ty <= ty1; ++ty) {
                for (int tx = tx0; tx <= tx1; ++tx) {
                    const std::size_t hdrIdx = (static_cast<std::size_t>(ty) * kHorizonTiles + tx) * 2u;
                    if (horizonGridStaging_[hdrIdx + 1u] != 0u) continue;
                    const glm::vec2 mn = originW + glm::vec2(tx * 512.0f - 32.0f, ty * 512.0f - 32.0f);
                    const glm::vec2 mx = originW + glm::vec2((tx + 1) * 512.0f + 32.0f, (ty + 1) * 512.0f + 32.0f);
                    culler_.QueryBox(mn, mx, cullIdx_);
                    if (cullIdx_.empty()) continue;
                    if (cullIdx_.size() > 128u) cullIdx_.resize(128u);
                    if (horizonGridStaging_.size() + cullIdx_.size() > kHorizonGridMaxUints) return;
                    const std::uint32_t off = static_cast<std::uint32_t>(horizonGridStaging_.size());
                    horizonGridStaging_[hdrIdx + 0u] = off;
                    horizonGridStaging_[hdrIdx + 1u] = static_cast<std::uint32_t>(cullIdx_.size());
                    for (const std::uint32_t eIdx : cullIdx_) horizonGridStaging_.push_back(eIdx);
                }
            }
        };

        const int srcX  = std::max(shiftTexels.x, 0);
        const int dstX  = std::max(-shiftTexels.x, 0);
        const int copyW = kHorizonRes - std::abs(shiftTexels.x);
        const int srcY  = std::max(shiftTexels.y, 0);
        const int dstY  = std::max(-shiftTexels.y, 0);
        const int copyH = kHorizonRes - std::abs(shiftTexels.y);
        const int sxOff = (shiftTexels.x > 0) ? (kHorizonRes - shiftTexels.x) : 0;
        const int sxW   = std::abs(shiftTexels.x);
        const int syOff = (shiftTexels.y > 0) ? (kHorizonRes - shiftTexels.y) : 0;
        const int syH   = std::abs(shiftTexels.y);

        if (canScroll) {
            if (shiftTexels.x != 0) {
                appendTileRange(sxOff / 16, 0, (sxOff + sxW + 15) / 16 - 1, kHorizonTiles - 1);
            }
            if (shiftTexels.y != 0 && copyW > 0) {
                appendTileRange(dstX / 16, syOff / 16, (dstX + copyW + 15) / 16 - 1, (syOff + syH + 15) / 16 - 1);
            }
        } else {
            appendTileRange(0, 0, kHorizonTiles - 1, kHorizonTiles - 1);
        }

        if (graphReady) {
            horizonEdgeGridBuf_.Upload(horizonGridStaging_.data(),
                                       static_cast<GLsizeiptr>(horizonGridStaging_.size() * sizeof(std::uint32_t)));
            edgesBuffer_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::HydroGraphEdges);
            horizonEdgeGridBuf_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::ChunkTable);
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        }

        horizonProg_->Use();
        horizonProg_->Set("uChunkResolution", 8);
        horizonProg_->Set("uLodLevel", 3);
        horizonProg_->Set("uChunkEdgeCount", 0);
        horizonProg_->Set("uHorizonUseRivers", graphReady ? 1 : 0);
        horizonProg_->Set("uHorizonOriginWorld", originW);
        horizonProg_->Set("uHorizonExtent", kHorizonExtent);
        horizonProg_->Set("uHorizonRes", kHorizonRes);

        if (canScroll) {
            const int back = 1 - horizonFront_;
            if (copyW > 0 && copyH > 0) {
                glCopyImageSubData(horizonMacroTex_[horizonFront_].Id(), GL_TEXTURE_2D, 0, srcX, srcY, 0,
                                   horizonMacroTex_[back].Id(), GL_TEXTURE_2D, 0, dstX, dstY, 0,
                                   copyW, copyH, 1);
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
            }

            horizonMacroTex_[back].BindImage(env::bind::image::HeightNormalOut, GL_WRITE_ONLY, 0, GL_RGBA32F);
            if (shiftTexels.x != 0) {
                horizonProg_->Set("uHorizonDispatchOffset", glm::ivec2(sxOff, 0));
                glDispatchCompute(static_cast<GLuint>((sxW + 15) / 16), static_cast<GLuint>(kHorizonRes / 16), 1);
            }
            if (shiftTexels.y != 0 && copyW > 0) {
                horizonProg_->Set("uHorizonDispatchOffset", glm::ivec2(dstX, syOff));
                glDispatchCompute(static_cast<GLuint>((copyW + 15) / 16), static_cast<GLuint>((syH + 15) / 16), 1);
            }
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            horizonFront_ = back;
        } else {
            horizonMacroTex_[horizonFront_].BindImage(env::bind::image::HeightNormalOut, GL_WRITE_ONLY, 0, GL_RGBA32F);
            horizonProg_->Set("uHorizonDispatchOffset", glm::ivec2(0, 0));
            glDispatchCompute(kHorizonRes / 16, kHorizonRes / 16, 1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        }

        ctx.blackboard.PublishTexture(bb::WorldHydroMacroMap, horizonMacroTex_[horizonFront_], "Dev 1");
        horizonValid_       = true;
        horizonCenterChunk_ = snapC;
        horizonParamsEpoch_ = paramsEpoch_;
        horizonShaderGen_   = sGen;
        horizonGraphEpoch_  = graphReady ? graphEpoch_ : 0;
        horizonPlateCount_  = activePlateCount_;
    }

    // ------------------------------------------------------------------ génération des chunks
    void GenerateChunks(EngineContext& ctx) {
        stats_.generatedThisFrame = stats_.invalidThisFrame = stats_.staleThisFrame = 0;
        stats_.hashChecksThisFrame = 0;

        candidates_.clear();
        auto view = ctx.registry.view<const ChunkCoordComponent, ChunkStateComponent, ChunkGpuResources>(
            entt::exclude<MockChunkTag>);
        for (auto entity : view) {
            const auto& coord  = view.get<const ChunkCoordComponent>(entity);
            auto&       state  = view.get<ChunkStateComponent>(entity);
            const auto& gpuRes = view.get<ChunkGpuResources>(entity);
            if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0) continue;

            auto&      cache    = ctx.registry.get_or_emplace<ChunkGenCache>(entity);
            const bool lodSwap  = cache.paramsEpoch != 0 && cache.lod != coord.lod;
            const bool invalid  = cache.paramsEpoch == 0 || lodSwap ||
                                  (state.readyMask & ChunkReady::HeightNormal) == 0;
            bool stale = !invalid && cache.paramsEpoch != paramsEpoch_;

            if (!invalid && !stale && cache.graphEpoch != graphEpoch_ && stats_.hashChecksThisFrame < kMaxHashChecksPerFrame) {
                ++stats_.hashChecksThisFrame;
                culler_.Query(coord.coord, cullIdx_);
                if (cullIdx_.size() > static_cast<std::size_t>(kMaxEdgesPerChunk)) cullIdx_.resize(kMaxEdgesPerChunk);
                if (culler_.HashSelection(cullIdx_) != cache.edgeHash) stale = true;
                else cache.graphEpoch = graphEpoch_;
            }
            if (!invalid && !stale) continue;

            const int       prio = lodSwap ? -1 : (invalid ? 0 : 1);
            const glm::vec2 d    = glm::vec2(coord.coord) + 0.5f - camChunk_;
            candidates_.push_back({entity, prio, glm::dot(d, d)});
        }
        std::sort(candidates_.begin(), candidates_.end(), [](const Candidate& a, const Candidate& b) {
            return a.priority != b.priority ? a.priority < b.priority : a.distSq < b.distSq;
        });

        jobs_.clear();
        chunkEdgeScratch_.clear();
        const std::size_t maxEdgesTotal = static_cast<std::size_t>(chunkEdgesRing_[0].Size() / sizeof(MacroEdge));
        const int         budget        = std::min(params_.maxChunksPerFrame, kMaxChunksPerFrameLimit);
        const int         texelBudget   = budget * 2;
        int               usedBudget    = 0;
        for (const Candidate& cand : candidates_) {
            const bool isLodSwap = (cand.priority == -1);
            if (!isLodSwap && (static_cast<int>(jobs_.size()) >= budget || usedBudget >= texelBudget)) break;
            if (static_cast<int>(jobs_.size()) >= kMaxChunksPerFrameLimit) break;
            const auto& coord = ctx.registry.get<const ChunkCoordComponent>(cand.entity);

            culler_.Query(coord.coord, cullIdx_);
            if (cullIdx_.size() > static_cast<std::size_t>(kMaxEdgesPerChunk)) cullIdx_.resize(kMaxEdgesPerChunk);
            if (chunkEdgeScratch_.size() + cullIdx_.size() > maxEdgesTotal) break;

            ChunkJob job{cand.entity, static_cast<std::uint32_t>(chunkEdgeScratch_.size()),
                         static_cast<std::uint32_t>(cullIdx_.size()), culler_.HashSelection(cullIdx_)};
            if (cullerOwner_) {
                for (const std::uint32_t idx : cullIdx_) chunkEdgeScratch_.push_back(cullerOwner_->edges[idx]);
            }
            jobs_.push_back(job);
            if (!isLodSwap) {
                usedBudget += (coord.lod == 0) ? 2 : 1;
            }
            (cand.priority <= 0 ? stats_.invalidThisFrame : stats_.staleThisFrame)++;
        }
        stats_.backlog = static_cast<int>(candidates_.size()) - static_cast<int>(jobs_.size());
        if (jobs_.empty()) return;

        uploadRingIdx_ = (uploadRingIdx_ + 1) % kUploadRingSize;
        gpu::GpuBuffer& frameUbo   = paramsUboRing_[uploadRingIdx_];
        gpu::GpuBuffer& frameEdges = chunkEdgesRing_[uploadRingIdx_];

        if (!chunkEdgeScratch_.empty()) {
            frameEdges.Upload(chunkEdgeScratch_.data(),
                              static_cast<GLsizeiptr>(chunkEdgeScratch_.size() * sizeof(MacroEdge)));
        }
        frameUbo.UploadObject(BuildBiomeHydroParamsUbo(params_, macroEdgeCount_));
        frameUbo.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::BiomeHydroParams);
        frameEdges.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::HydroGraphEdges);
        computeTerrain_->Use();

        for (const ChunkJob& job : jobs_) {
            const auto& coord  = ctx.registry.get<const ChunkCoordComponent>(job.entity);
            auto&       state  = ctx.registry.get<ChunkStateComponent>(job.entity);
            auto&       gpuRes = ctx.registry.get<ChunkGpuResources>(job.entity);
            auto&       cache  = ctx.registry.get<ChunkGenCache>(job.entity);

            const std::uint32_t res = ChunkLodResolution(coord.lod);
            computeTerrain_->Set("uChunkCoord", coord.coord);
            computeTerrain_->Set("uChunkResolution", static_cast<int>(res));
            computeTerrain_->Set("uLodLevel", static_cast<int>(coord.lod));
            computeTerrain_->Set("uChunkEdgeOffset", static_cast<int>(job.edgeOffset));
            computeTerrain_->Set("uChunkEdgeCount", static_cast<int>(job.edgeCount));
            glBindImageTexture(env::bind::image::HeightNormalOut, gpuRes.heightNormalTex, 0, GL_FALSE, 0,
                               GL_WRITE_ONLY, GL_RGBA32F);
            glBindImageTexture(env::bind::image::BiomeHydroOut, gpuRes.biomeHydroTex, 0, GL_FALSE, 0,
                               GL_WRITE_ONLY, GL_RGBA16F);
            glDispatchCompute(res / 16, res / 16, 1);

            if (cache.heightEpoch != paramsEpoch_ || (gpuRes.heightRange.x == 0.0f && gpuRes.heightRange.y == 0.0f)) {
                gpuRes.heightRange = EstimateChunkHeightRange(coord.coord, params_);
                cache.heightEpoch  = paramsEpoch_;
            }

            const bool contentChanged = (cache.paramsEpoch == 0) ||
                                        (cache.paramsEpoch != paramsEpoch_) ||
                                        (cache.edgeHash != job.edgeHash);
            cache.paramsEpoch = paramsEpoch_;
            cache.graphEpoch  = graphEpoch_;
            cache.edgeHash    = job.edgeHash;
            cache.lod         = coord.lod;

            state.readyMask |= (ChunkReady::HeightNormal | ChunkReady::BiomeHydro);
            if (contentChanged || state.generation == 0) {
                state.generation = ++generationClock_;
            }
            if (state.state == ChunkState::Requested) state.state = ChunkState::GpuReady;

            ++stats_.generatedThisFrame;
            ++stats_.totalGenerated;
            stats_.windowEdges   += job.edgeCount;
            stats_.windowNoRiver += job.edgeCount == 0 ? 1 : 0;
            if (++stats_.window > 512) {
                stats_.window /= 2;
                stats_.windowEdges /= 2;
                stats_.windowNoRiver /= 2;
            }
        }

        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        edgesBuffer_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::HydroGraphEdges);
    }

    gpu::ShaderProgram*          computeTerrain_ = nullptr;
    gpu::ShaderProgram*          horizonProg_    = nullptr;
    std::array<gpu::Texture2D, 2> horizonMacroTex_;
    int                          horizonFront_       = 0;
    glm::ivec2                   horizonCenterChunk_{999999, 999999};
    std::uint32_t                horizonParamsEpoch_ = 0;
    std::uint32_t                horizonShaderGen_   = 0;
    std::uint32_t                horizonGraphEpoch_  = 0;
    int                          horizonPlateCount_  = 0;
    bool                         horizonValid_       = false;
    gpu::GpuBuffer               horizonEdgeGridBuf_;
    std::vector<std::uint32_t>   horizonGridStaging_;
    WorldGenParams               params_;

    std::uint32_t paramsEpoch_     = 1;
    std::uint32_t graphEpoch_      = 0;
    std::uint32_t generationClock_ = 0;
    std::uint32_t lastShaderGen_   = 0;
    std::uint64_t lruTick_         = 0;
    std::size_t   uploadRingIdx_   = 0;

    glm::ivec2 camPlate_{999999, 999999};
    glm::vec2  camChunk_{0.0f};
    glm::vec2  camXZ_{0.0f};
    int        macroEdgeCount_   = 0;
    int        activePlateCount_ = 0;
    bool       platesDirty_      = true;
    bool       syncCenterPlate_  = true;
    bool       snapshotDirty_    = false;

    std::shared_ptr<const HydrologySnapshot> latestSnapshot_;
    std::shared_ptr<const HydrologySnapshot> cullerOwner_;

    std::array<gpu::GpuBuffer, kUploadRingSize> paramsUboRing_;
    std::array<gpu::GpuBuffer, kUploadRingSize> chunkEdgesRing_;
    gpu::GpuBuffer                              nodesBuffer_;
    gpu::GpuBuffer                              edgesBuffer_;

    std::unordered_map<std::uint64_t, CachedPlate> plateCache_;
    MacroGraphScratch                              syncScratch_;
    std::unique_ptr<PlateJob>                      job_;
    std::unique_ptr<ActiveGraphBuildJob>           graphJob_;
    ChunkEdgeCuller                                culler_;

    std::vector<Candidate>     candidates_;
    std::vector<ChunkJob>      jobs_;
    std::vector<MacroEdge>     chunkEdgeScratch_;
    std::vector<std::uint32_t> cullIdx_;

    Stats stats_;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(BiomeHydrologySystem, PassStage::WorldCompute, 0);
}  // namespace env::world

// =============================================================================
//  src/world_engine/CaveMeshSystem.cpp                                  [DEV 1]
//  Stage : WorldCompute (ordre 5, après BiomeHydrologySystem)
//  Génération asynchrone (CPU Surface Nets) et gestion des VBO/IBO DSA des
//  tunnels et cavernes 3D sur les chunks proches contenant une cavité.
// =============================================================================
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <imgui.h>
#include <glad/glad.h>
#include <entt/entt.hpp>
#include <glm/glm.hpp>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "core/SystemRegistry.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "world_engine/CaveSurfaceNets.hpp"
#include "world_engine/HydrologyBridge.hpp"

namespace env::world {
namespace {

using Clock = std::chrono::steady_clock;

struct CaveMeshCache {
    std::uint32_t paramsEpoch = 0;
    std::uint32_t graphEpoch  = 0;
    std::uint32_t meshVersion = 0;
    bool          hasGeometry = false;
};

struct GpuCaveMesh {
    gpu::GpuBuffer vbo;
    gpu::GpuBuffer ibo;
    std::uint32_t  indexCount = 0;
    gpu::GpuBuffer waterVbo;
    gpu::GpuBuffer waterIbo;
    std::uint32_t  waterIndexCount = 0;
};

struct CaveTask {
    entt::entity                             entity{entt::null};
    glm::ivec2                               coord{0};
    std::uint32_t                            paramsEpoch = 0;
    std::uint32_t                            graphEpoch  = 0;
    std::uint32_t                            meshVersion = 0;
    float                                    cellSize    = 2.0f;
    std::shared_ptr<const HydrologySnapshot> snapshot;
};

struct CaveCompleted {
    CaveTask     task;
    CaveMeshData result;
    double       buildMs = 0.0;
};

class CaveMeshSystem final : public ISystemModule {
public:
    void Init(EngineContext&) override {
        const unsigned int hw = std::thread::hardware_concurrency();
        workerCount_          = std::clamp(hw / 4u, 1u, 2u);
        stopWorkers_          = false;
        workers_.reserve(workerCount_);
        for (unsigned int i = 0; i < workerCount_; ++i) {
            workers_.emplace_back([this] { WorkerLoop(); });
        }
    }

    void Update(EngineContext& ctx) override {
        const glm::dvec3 absCam =
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        camChunk_ = glm::vec2(static_cast<float>(absCam.x / kChunkSizeMeters),
                              static_cast<float>(absCam.z / kChunkSizeMeters));
    }

    void Render(EngineContext& ctx) override {
        const auto* hydroCtx = ctx.registry.ctx().find<ActiveHydrologyContext>();
        const std::shared_ptr<const HydrologySnapshot> snap = hydroCtx ? hydroCtx->snapshot : nullptr;

        // 1. Récupère tous les jobs asynchrones terminés par le pool de workers
        std::vector<CaveCompleted> ready;
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            if (!completed_.empty()) ready.swap(completed_);
        }
        for (CaveCompleted& done : ready) {
            const CaveTask& t = done.task;
            inFlight_.erase(t.entity);
            lastBuildMs_ = done.buildMs;

            if (snap && ctx.registry.valid(t.entity)) {
                const auto& coord  = ctx.registry.get<const ChunkCoordComponent>(t.entity);
                auto&       state  = ctx.registry.get<ChunkStateComponent>(t.entity);
                auto&       gpuRes = ctx.registry.get<ChunkGpuResources>(t.entity);
                const bool  fresh  = state.state != ChunkState::Evicting &&
                                     coord.coord == t.coord &&
                                     t.paramsEpoch == snap->paramsEpoch &&
                                     t.graphEpoch == snap->graphEpoch &&
                                     t.meshVersion == meshVersion_;
                if (fresh) {
                    auto& cache       = ctx.registry.get_or_emplace<CaveMeshCache>(t.entity);
                    cache.paramsEpoch = t.paramsEpoch;
                    cache.graphEpoch  = t.graphEpoch;
                    cache.meshVersion = t.meshVersion;

                    const bool hasRock  = !done.result.indices.empty() && !done.result.vertices.empty();
                    const bool hasWater = !done.result.waterIndices.empty() && !done.result.waterVertices.empty();
                    if (!hasRock && !hasWater) {
                        ReleaseEntityMesh(ctx, t.entity, &state, &gpuRes);
                        cache.hasGeometry = false;
                    } else {
                        GpuCaveMesh& gm = meshes_[t.entity];
                        if (hasRock) {
                            gm.vbo.CreateFrom(std::span<const CaveVertex>(done.result.vertices), 0, "cave.vbo");
                            gm.ibo.CreateFrom(std::span<const std::uint32_t>(done.result.indices), 0, "cave.ibo");
                            gm.indexCount           = static_cast<std::uint32_t>(done.result.indices.size());
                            gpuRes.caveVertexBuffer = gm.vbo.Id();
                            gpuRes.caveIndexBuffer  = gm.ibo.Id();
                            gpuRes.caveIndexCount   = gm.indexCount;
                        } else {
                            gm.vbo.Destroy();
                            gm.ibo.Destroy();
                            gm.indexCount           = 0;
                            gpuRes.caveVertexBuffer = 0;
                            gpuRes.caveIndexBuffer  = 0;
                            gpuRes.caveIndexCount   = 0;
                        }
                        if (hasWater) {
                            gm.waterVbo.CreateFrom(std::span<const CaveVertex>(done.result.waterVertices), 0,
                                                   "cave.waterVbo");
                            gm.waterIbo.CreateFrom(std::span<const std::uint32_t>(done.result.waterIndices), 0,
                                                   "cave.waterIbo");
                            gm.waterIndexCount           = static_cast<std::uint32_t>(done.result.waterIndices.size());
                            gpuRes.caveWaterVertexBuffer = gm.waterVbo.Id();
                            gpuRes.caveWaterIndexBuffer  = gm.waterIbo.Id();
                            gpuRes.caveWaterIndexCount   = gm.waterIndexCount;
                        } else {
                            gm.waterVbo.Destroy();
                            gm.waterIbo.Destroy();
                            gm.waterIndexCount           = 0;
                            gpuRes.caveWaterVertexBuffer = 0;
                            gpuRes.caveWaterIndexBuffer  = 0;
                            gpuRes.caveWaterIndexCount   = 0;
                        }
                        if (hasRock) {
                            if (gpuRes.heightRange.x == 0.0f && gpuRes.heightRange.y == 0.0f) {
                                gpuRes.heightRange = {done.result.minY - 8.0f, done.result.maxY + 8.0f};
                            } else {
                                gpuRes.heightRange.x = std::min(gpuRes.heightRange.x, done.result.minY - 8.0f);
                                gpuRes.heightRange.y = std::max(gpuRes.heightRange.y, done.result.maxY + 8.0f);
                            }
                        }
                        state.readyMask  |= ChunkReady::CaveMesh;
                        cache.hasGeometry = true;
                        ++builtCount_;
                    }
                }
            }
        }

        // 2. Libération des entités évincées, sorties de portée, ou si système désactivé
        const float maxDropDistSq = static_cast<float>((caveRadiusChunks_ + 2) * (caveRadiusChunks_ + 2));
        for (auto it = meshes_.begin(); it != meshes_.end();) {
            const entt::entity e = it->first;
            bool drop = !enabled_ || !ctx.registry.valid(e);
            if (!drop) {
                const auto& coord = ctx.registry.get<const ChunkCoordComponent>(e);
                const auto& state = ctx.registry.get<const ChunkStateComponent>(e);
                const glm::vec2 d = glm::vec2(coord.coord) + 0.5f - camChunk_;
                if (state.state == ChunkState::Evicting || glm::dot(d, d) > maxDropDistSq) drop = true;
            }
            if (drop) {
                if (ctx.registry.valid(e)) {
                    if (auto* st = ctx.registry.try_get<ChunkStateComponent>(e)) st->readyMask &= ~ChunkReady::CaveMesh;
                    if (auto* gr = ctx.registry.try_get<ChunkGpuResources>(e)) {
                        gr->caveVertexBuffer      = 0;
                        gr->caveIndexBuffer       = 0;
                        gr->caveIndexCount        = 0;
                        gr->caveWaterVertexBuffer = 0;
                        gr->caveWaterIndexBuffer  = 0;
                        gr->caveWaterIndexCount   = 0;
                    }
                    if (auto* cache = ctx.registry.try_get<CaveMeshCache>(e)) {
                        cache->hasGeometry = false;
                        cache->meshVersion = 0;
                    }
                }
                it = meshes_.erase(it);
            } else {
                ++it;
            }
        }

        RecomputeStats(ctx);
        if (!enabled_ || !snap || snap->caveSegments.empty() || inFlight_.size() >= workerCount_) return;

        // 3. Sélectionne et enfile les chunks éligibles les plus proches pour remplir le pool de workers
        const float radiusSq = static_cast<float>(caveRadiusChunks_ * caveRadiusChunks_);
        candidates_.clear();

        auto view = ctx.registry.view<const ChunkCoordComponent, ChunkStateComponent, ChunkGpuResources>(
            entt::exclude<MockChunkTag>);
        for (const entt::entity e : view) {
            if (inFlight_.find(e) != inFlight_.end()) continue;
            const auto& coord = view.get<const ChunkCoordComponent>(e);
            auto&       state = view.get<ChunkStateComponent>(e);
            auto&       gpu   = view.get<ChunkGpuResources>(e);
            if (state.state == ChunkState::Evicting) continue;
            if ((state.readyMask & ChunkReady::HeightNormal) == 0) continue;

            const glm::vec2 d      = glm::vec2(coord.coord) + 0.5f - camChunk_;
            const float     distSq = glm::dot(d, d);
            if (distSq > radiusSq) continue;

            auto& cache = ctx.registry.get_or_emplace<CaveMeshCache>(e);
            if (cache.paramsEpoch == snap->paramsEpoch &&
                cache.graphEpoch == snap->graphEpoch &&
                cache.meshVersion == meshVersion_) {
                continue;
            }

            if (!ChunkMayHaveCaves(coord.coord, snap->caveSegments)) {
                ReleaseEntityMesh(ctx, e, &state, &gpu);
                cache.paramsEpoch = snap->paramsEpoch;
                cache.graphEpoch  = snap->graphEpoch;
                cache.meshVersion = meshVersion_;
                cache.hasGeometry = false;
                continue;
            }

            candidates_.push_back({e, coord.coord, distSq});
        }

        if (candidates_.empty()) return;
        std::sort(candidates_.begin(), candidates_.end(),
                  [](const CaveCandidate& a, const CaveCandidate& b) { return a.distSq < b.distSq; });

        const std::size_t slots = workerCount_ - inFlight_.size();
        const std::size_t pushN = std::min(slots, candidates_.size());
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            for (std::size_t i = 0; i < pushN; ++i) {
                CaveTask task;
                task.entity      = candidates_[i].entity;
                task.coord       = candidates_[i].coord;
                task.paramsEpoch = snap->paramsEpoch;
                task.graphEpoch  = snap->graphEpoch;
                task.meshVersion = meshVersion_;
                task.cellSize    = cellSize_;
                task.snapshot    = snap;
                inFlight_.insert(task.entity);
                workQueue_.push_back(std::move(task));
            }
        }
        queueCv_.notify_all();
    }

    void Shutdown(EngineContext& ctx) override {
        {
            std::lock_guard<std::mutex> lock(queueMutex_);
            stopWorkers_ = true;
            workQueue_.clear();
        }
        queueCv_.notify_all();
        for (std::thread& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        inFlight_.clear();
        completed_.clear();
        for (const auto& [e, gm] : meshes_) {
            (void)gm;
            if (!ctx.registry.valid(e)) continue;
            if (auto* st = ctx.registry.try_get<ChunkStateComponent>(e)) st->readyMask &= ~ChunkReady::CaveMesh;
            if (auto* gr = ctx.registry.try_get<ChunkGpuResources>(e)) {
                gr->caveVertexBuffer      = 0;
                gr->caveIndexBuffer       = 0;
                gr->caveIndexCount        = 0;
                gr->caveWaterVertexBuffer = 0;
                gr->caveWaterIndexBuffer  = 0;
                gr->caveWaterIndexCount   = 0;
            }
        }
        meshes_.clear();
    }

    void OnGui(EngineContext& ctx) override {
        bool rebuild = false;
        ImGui::SeparatorText("Cavernes & tunnels 3D (Surface Nets)");
        ImGui::Checkbox("Activer les cavernes 3D", &enabled_);
        ImGui::SliderInt("Rayon cavernes (chunks)", &caveRadiusChunks_, 2, 16);
        if (ImGui::SliderFloat("Pas grille Surface Nets", &cellSize_, 1.5f, 4.0f, "%.1f m")) rebuild = true;
        if (ImGui::Button("Reconstruire les cavernes") || rebuild) ++meshVersion_;

        const auto* hydroCtx = ctx.registry.ctx().find<ActiveHydrologyContext>();
        const std::size_t segCount = (hydroCtx && hydroCtx->snapshot) ? hydroCtx->snapshot->caveSegments.size() : 0;
        ImGui::Text("Segments tunnel actifs : %zu | Chunks 3D : %zu (%llu tris roche, %llu tris eau)",
                    segCount, meshes_.size(), static_cast<unsigned long long>(totalIndices_ / 3),
                    static_cast<unsigned long long>(totalWaterIndices_ / 3));
        ImGui::Text("Dernier chunk : %.2f ms | Construits : %llu | Workers : %zu / %u", lastBuildMs_,
                    static_cast<unsigned long long>(builtCount_), inFlight_.size(), workerCount_);
    }

private:
    void WorkerLoop() {
        for (;;) {
            CaveTask task;
            {
                std::unique_lock<std::mutex> lock(queueMutex_);
                queueCv_.wait(lock, [this] { return stopWorkers_ || !workQueue_.empty(); });
                if (stopWorkers_) return;
                task = std::move(workQueue_.front());
                workQueue_.pop_front();
            }
            const auto   t0  = Clock::now();
            CaveMeshData res = ExtractChunkCaveMesh(task.coord, *task.snapshot, task.cellSize);
            const double ms  = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            task.snapshot.reset();
            {
                std::lock_guard<std::mutex> lock(queueMutex_);
                completed_.push_back({std::move(task), std::move(res), ms});
            }
        }
    }

    struct CaveCandidate {
        entt::entity entity;
        glm::ivec2   coord;
        float        distSq;
    };

    void ReleaseEntityMesh(EngineContext&, entt::entity e, ChunkStateComponent* st, ChunkGpuResources* gr) {
        if (st) st->readyMask &= ~ChunkReady::CaveMesh;
        if (gr) {
            gr->caveVertexBuffer      = 0;
            gr->caveIndexBuffer       = 0;
            gr->caveIndexCount        = 0;
            gr->caveWaterVertexBuffer = 0;
            gr->caveWaterIndexBuffer  = 0;
            gr->caveWaterIndexCount   = 0;
        }
        meshes_.erase(e);
    }

    void RecomputeStats(EngineContext&) {
        std::uint64_t total      = 0;
        std::uint64_t totalWater = 0;
        for (const auto& [e, gm] : meshes_) {
            (void)e;
            total      += gm.indexCount;
            totalWater += gm.waterIndexCount;
        }
        totalIndices_      = total;
        totalWaterIndices_ = totalWater;
    }

    bool          enabled_          = true;
    int           caveRadiusChunks_ = 8;
    float         cellSize_         = 2.0f;
    std::uint32_t meshVersion_      = 1;
    unsigned int  workerCount_      = 2;

    glm::vec2     camChunk_{0.0f};
    std::uint64_t totalIndices_      = 0;
    std::uint64_t totalWaterIndices_ = 0;
    std::uint64_t builtCount_        = 0;
    double        lastBuildMs_       = 0.0;

    std::mutex                                    queueMutex_;
    std::condition_variable                       queueCv_;
    std::deque<CaveTask>                          workQueue_;
    std::vector<CaveCompleted>                    completed_;
    std::vector<std::thread>                      workers_;
    bool                                          stopWorkers_ = false;
    std::unordered_set<entt::entity>              inFlight_;
    std::vector<CaveCandidate>                    candidates_;
    std::unordered_map<entt::entity, GpuCaveMesh> meshes_;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(CaveMeshSystem, PassStage::WorldCompute, 5);
}  // namespace env::world

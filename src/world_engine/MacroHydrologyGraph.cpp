// =============================================================================
//  src/world_engine/MacroHydrologyGraph.cpp                             [DEV 1]
// =============================================================================
#include "world_engine/MacroHydrologyGraph.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <queue>
#include <utility>

#include "world_engine/WorldTerrainCpu.hpp"

namespace env::world {

void BuildMacroHydrologyGraph(glm::ivec2 centerCell, const WorldGenParams& p,
                              std::vector<MacroNode>& outNodes, std::vector<MacroEdge>& outEdges) {
    constexpr int kRadius   = 10;  // 21 x 21 = 441 nœuds (capacité buffer : 512)
    constexpr int kSide     = kRadius * 2 + 1;
    constexpr int kCount    = kSide * kSide;
    constexpr int kSubdivs  = 3;
    constexpr int kMaxEdges = 1024;

    outNodes.assign(kCount, MacroNode{});
    outEdges.clear();
    outEdges.reserve(kMaxEdges);

    std::vector<ClimateSample> climates(kCount);
    std::vector<float>         filledAlt(kCount);
    std::vector<int>           downstream(kCount, -1);
    std::vector<bool>          visited(kCount, false);
    bool                       hasOcean = false;

    // 1. Échantillonnage des nœuds
    for (int gy = 0; gy < kSide; ++gy) {
        for (int gx = 0; gx < kSide; ++gx) {
            const int        idx = gy * kSide + gx;
            const glm::ivec2 cell(centerCell.x + gx - kRadius, centerCell.y + gy - kRadius);
            const glm::vec2  jitter = Hash22Cpu(glm::vec2(cell), p.seed + 97) * 0.35f;
            const glm::vec2  pos    = (glm::vec2(cell) + 0.5f + jitter) * p.macroCellSize;

            const float alt      = EvalTerrainHeightCpu(pos, p, &climates[idx]);
            outNodes[idx].position = pos;
            outNodes[idx].altitude = alt;
            filledAlt[idx]         = alt;
            if (alt <= p.oceanLevel) hasOcean = true;
        }
    }

    // 2. Priority-Flood orienté vers l'océan
    using QueueItem = std::pair<float, int>;
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;

    for (int gy = 0; gy < kSide; ++gy) {
        for (int gx = 0; gx < kSide; ++gx) {
            const int  idx      = gy * kSide + gx;
            const bool isOcean  = outNodes[idx].altitude <= p.oceanLevel;
            const bool isBorder = (gx == 0 || gx == kSide - 1 || gy == 0 || gy == kSide - 1);
            if (isOcean) {
                visited[idx] = true;
                pq.push({filledAlt[idx], idx});
            } else if (isBorder) {
                visited[idx] = true;
                const float penalty = hasOcean ? 300.0f : 0.0f;
                pq.push({filledAlt[idx] + penalty, idx});
            }
        }
    }

    while (!pq.empty()) {
        const auto [prioAlt, u] = pq.top();
        pq.pop();

        const int gx = u % kSide;
        const int gy = u / kSide;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int nx = gx + dx, ny = gy + dy;
                if (nx < 0 || nx >= kSide || ny < 0 || ny >= kSide) continue;
                const int v = ny * kSide + nx;
                if (visited[v]) continue;

                visited[v]    = true;
                downstream[v] = u;
                if (filledAlt[v] <= filledAlt[u]) filledAlt[v] = filledAlt[u] + 0.05f;
                const float nextPrio = std::max(filledAlt[v], prioAlt + 0.05f);
                pq.push({nextPrio, v});
            }
        }
    }

    // 3. Détection des centres de biomes montagneux (maxima locaux 5x5 de mountainStrength)
    std::vector<int> sources;
    auto nodeScore = [&](int idx) {
        return climates[idx].mountainStrength + 0.00015f * std::max(0.0f, outNodes[idx].altitude - p.oceanLevel);
    };

    for (int gy = 1; gy < kSide - 1; ++gy) {
        for (int gx = 1; gx < kSide - 1; ++gx) {
            const int idx = gy * kSide + gx;
            if (climates[idx].mountainStrength <= 0.35f || outNodes[idx].altitude <= p.oceanLevel + 300.0f) continue;

            const float s     = nodeScore(idx);
            bool        isMax = true;
            for (int dy = -2; dy <= 2 && isMax; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int nx = gx + dx, ny = gy + dy;
                    if (nx < 0 || nx >= kSide || ny < 0 || ny >= kSide) continue;
                    if (nodeScore(ny * kSide + nx) > s) isMax = false;
                }
            }
            if (isMax) sources.push_back(idx);
        }
    }

    // Repli si aucun sommet fort dans la fenêtre : nœuds montagneux les plus élevés
    if (sources.empty()) {
        int   bestIdx   = -1;
        float bestScore = 0.0f;
        for (int idx = 0; idx < kCount; ++idx) {
            if (climates[idx].mountainStrength <= 0.25f || outNodes[idx].altitude <= p.oceanLevel + 120.0f) continue;
            const float s = nodeScore(idx);
            if (s > bestScore) {
                bestScore = s;
                bestIdx   = idx;
            }
        }
        if (bestIdx >= 0) sources.push_back(bestIdx);
    }

    // 4. Tracé des troncs depuis les centres montagneux jusqu'à l'océan + apport des affluents
    std::vector<bool> onMainPath(kCount, false);
    for (int src : sources) {
        int cur = src;
        for (int guard = 0; guard < kCount && cur != -1; ++guard) {
            onMainPath[cur] = true;
            outNodes[cur].waterFlow = std::max(outNodes[cur].waterFlow, 2.0f);
            if (outNodes[cur].altitude <= p.oceanLevel) break;
            cur = downstream[cur];
        }
    }

    // Apport d'eau sur tout le bassin versant et propagation vers l'aval
    for (int i = 0; i < kCount; ++i) {
        const float elevFactor = glm::smoothstep(p.oceanLevel + 10.0f, p.highMountainHeight * 0.7f, outNodes[i].altitude);
        const float mtnBoost   = 0.20f + 1.4f * climates[i].mountainStrength + 0.8f * elevFactor;
        outNodes[i].waterFlow  = std::max(outNodes[i].waterFlow, mtnBoost);
    }

    std::vector<int> order(kCount);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return filledAlt[a] > filledAlt[b]; });
    for (int u : order) {
        const int v = downstream[u];
        if (v != -1) outNodes[v].waterFlow += outNodes[u].waterFlow;
    }

    auto calcHalfWidth = [&](float flow) {
        return glm::clamp(p.riverWidthMin + std::sqrt(flow) * 4.5f, p.riverWidthMin, p.riverWidthMax) * 0.5f;
    };

    auto isActiveEdge = [&](int u) {
        const int v = downstream[u];
        if (v == -1) return false;
        if (outNodes[u].altitude <= p.oceanLevel) return false;  // déjà dans l'océan
        return onMainPath[u] || outNodes[u].waterFlow >= p.minRiverFlow;
    };

    std::vector<bool> hasActiveUpstream(kCount, false);
    for (int u = 0; u < kCount; ++u) {
        if (isActiveEdge(u)) hasActiveUpstream[downstream[u]] = true;
    }

    // 5. Subdivision & lissage par courbes de Bézier quadratiques
    auto pushEdge = [&](glm::vec2 p0, glm::vec2 p1, float h0, float h1, float w0, float w1) {
        if (static_cast<int>(outEdges.size()) >= kMaxEdges) return;
        outEdges.push_back(MacroEdge{p0, p1, h0, h1, w0, w1});
    };

    for (int u = 0; u < kCount; ++u) {
        if (!isActiveEdge(u)) continue;

        const int       v     = downstream[u];
        const glm::vec2 midUV = 0.5f * (outNodes[u].position + outNodes[v].position);
        const float     altUV = 0.5f * (filledAlt[u] + filledAlt[v]);
        const float     wU    = calcHalfWidth(outNodes[u].waterFlow);
        const float     wV    = calcHalfWidth(outNodes[v].waterFlow);
        const float     wMidU = 0.5f * (wU + wV);

        if (!hasActiveUpstream[u]) {
            const float startW = onMainPath[u] ? std::min(wU * 0.45f, 2.5f) : 0.0f;
            pushEdge(outNodes[u].position, midUV, filledAlt[u], altUV, startW, wMidU);
        }

        if (isActiveEdge(v)) {
            const int       w     = downstream[v];
            const glm::vec2 midVW = 0.5f * (outNodes[v].position + outNodes[w].position);
            const float     altVW = 0.5f * (filledAlt[v] + filledAlt[w]);
            const float     wW    = calcHalfWidth(outNodes[w].waterFlow);
            const float     wMidV = 0.5f * (wV + wW);

            glm::vec2 prevP = midUV;
            float     prevH = altUV;
            float     prevW = wMidU;

            for (int s = 1; s <= kSubdivs; ++s) {
                const float t  = static_cast<float>(s) / static_cast<float>(kSubdivs);
                const float it = 1.0f - t;

                const glm::vec2 curP = (it * it) * midUV + (2.0f * it * t) * outNodes[v].position + (t * t) * midVW;
                const float     curH = (it * it) * altUV + (2.0f * it * t) * filledAlt[v] + (t * t) * altVW;
                const float     curW = glm::mix(wMidU, wMidV, t);

                pushEdge(prevP, curP, prevH, curH, prevW, curW);
                prevP = curP;
                prevH = curH;
                prevW = curW;
            }
        } else {
            pushEdge(midUV, outNodes[v].position, altUV, filledAlt[v], wMidU, wV * 1.25f);
        }
    }
}

}  // namespace env::world

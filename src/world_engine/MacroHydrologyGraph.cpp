// =============================================================================
//  src/world_engine/MacroHydrologyGraph.cpp                             [DEV 1]
//  Implémentation de Plate-Local River Generation (arXiv:2610.00301v1) :
//   1. Échantillonnage basse résolution (48x48) sur la boîte englobante de la plaque.
//   2. Priority-Flood amorcé uniquement par l'océan / bord de plaque -> chaque goutte
//      descend de façon strictement monotone jusqu'à la mer de sa plaque.
//   3. Détection des sources montagneuses (maxima 3x3) + cumul de débit (affluents -> fleuves).
//   4. Lissage Bézier quadratique + recalage thalweg en montagne + embouchures en mer.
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

void BuildPlateHydrology(glm::ivec2 plateCell, const WorldGenParams& p,
                         std::vector<MacroNode>& outNodes, std::vector<MacroEdge>& outEdges,
                         MacroGraphScratch& scratch) {
    constexpr int kSide             = 128; // 128 x 128 = 16384 nœuds (~289 m de pas sur continent 20 km)
    constexpr int kCount            = kSide * kSide;
    constexpr int kSubdivs          = 4;   // 4 sous-segments Bézier (~72 m) pour courbes douces
    constexpr int kMaxEdgesPerPlate = 4096;

    const float     plateSize = PlateSizeMeters(p);
    const glm::vec2 seedPos   = PlateSeedWorldPos(plateCell, p);
    // +marge warp climatique (0.045) : 0.92 * plateSize englobe 100 % de la plaque warpée
    const float     halfSpan  = plateSize * 0.92f;
    const float     step      = (2.0f * halfSpan) / static_cast<float>(kSide - 1);
    const glm::vec2 origin    = seedPos - glm::vec2(halfSpan);

    outNodes.assign(kCount, MacroNode{});
    outEdges.clear();
    outEdges.reserve(1024);

    auto& climates          = scratch.climates;
    auto& filledAlt         = scratch.filledAlt;
    auto& riverAlt          = scratch.riverAlt;
    auto& downstream        = scratch.downstream;
    auto& inDegree          = scratch.inDegree;
    auto& visited           = scratch.visited;
    auto& inPlate           = scratch.inPlate;
    auto& sources           = scratch.sources;
    auto& onMainPath        = scratch.onMainPath;
    auto& order             = scratch.order;
    auto& hasActiveUpstream = scratch.hasActiveUpstream;

    climates.assign(kCount, ClimateSample{});
    filledAlt.assign(kCount, 0.0f);
    downstream.assign(kCount, -1);
    inDegree.assign(kCount, 0);
    visited.assign(kCount, false);
    inPlate.assign(kCount, false);
    sources.clear();
    onMainPath.assign(kCount, false);
    order.clear();
    hasActiveUpstream.assign(kCount, false);

    // 1. Échantillonnage sur le socle macro de la plaque (jitter déterministe par indice de grille)
    for (int gy = 0; gy < kSide; ++gy) {
        for (int gx = 0; gx < kSide; ++gx) {
            const int       idx = gy * kSide + gx;
            const glm::vec2 cellId(static_cast<float>(plateCell.x * kSide + gx),
                                   static_cast<float>(plateCell.y * kSide + gy));
            const glm::vec2 jit = Hash22Cpu(cellId, p.seed + 97) * 0.28f;
            const glm::vec2 pos = origin + (glm::vec2(static_cast<float>(gx), static_cast<float>(gy)) + jit) * step;

            const bool belongs     = (WorldPosToPlateCell(pos, p) == plateCell);
            inPlate[idx]           = belongs;
            outNodes[idx].position = pos;

            if (!belongs) {
                // Hors de la plaque : traité comme bord océanique (puits) sans évaluer le relief complet
                outNodes[idx].altitude = p.oceanLevel - 10.0f;
                filledAlt[idx]         = outNodes[idx].altitude;
                continue;
            }

            const float alt        = EvalMacroBaseHeightCpu(pos, p, &climates[idx]);
            outNodes[idx].altitude = alt;
            filledAlt[idx]         = alt;
        }
    }

    // 2. Priority-Flood local à la plaque : détermine uniquement la topologie acyclique `downstream[]` vers la mer
    using QueueItem = std::pair<float, int>;
    std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;

    for (int gy = 0; gy < kSide; ++gy) {
        for (int gx = 0; gx < kSide; ++gx) {
            const int  idx      = gy * kSide + gx;
            const bool isBorder = (gx == 0 || gx == kSide - 1 || gy == 0 || gy == kSide - 1);
            const bool isSink   = !inPlate[idx] || outNodes[idx].altitude <= p.oceanLevel || isBorder;
            if (isSink) {
                visited[idx] = true;
                pq.push({filledAlt[idx], idx});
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

    // 3. Sources montagneuses dans la plaque (maxima locaux 9x9 privilégiant les hauts reliefs réels)
    auto nodeScore = [&](int idx) {
        return climates[idx].mountainStrength * 0.60f
             + 0.0012f * std::max(0.0f, outNodes[idx].altitude - p.oceanLevel);
    };

    for (int gy = 4; gy < kSide - 4; ++gy) {
        for (int gx = 4; gx < kSide - 4; ++gx) {
            const int idx = gy * kSide + gx;
            if (!inPlate[idx] || outNodes[idx].altitude <= p.oceanLevel + 55.0f) continue;
            if (climates[idx].mountainStrength <= 0.20f) continue;

            const float s     = nodeScore(idx);
            bool        isMax = true;
            for (int dy = -4; dy <= 4 && isMax; ++dy) {
                for (int dx = -4; dx <= 4; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int nb = (gy + dy) * kSide + (gx + dx);
                    if (inPlate[nb] && nodeScore(nb) > s) isMax = false;
                }
            }
            if (isMax) sources.push_back(idx);
        }
    }

    // Repli pour une plaque sans hauts massifs : quelques points hauts locaux (5x5)
    if (sources.empty()) {
        for (int gy = 2; gy < kSide - 2; ++gy) {
            for (int gx = 2; gx < kSide - 2; ++gx) {
                const int idx = gy * kSide + gx;
                if (!inPlate[idx] || outNodes[idx].altitude <= p.oceanLevel + 25.0f) continue;
                bool isMax = true;
                for (int dy = -2; dy <= 2 && isMax; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx == 0 && dy == 0) continue;
                        const int nb = (gy + dy) * kSide + (gx + dx);
                        if (inPlate[nb] && outNodes[nb].altitude > outNodes[idx].altitude) isMax = false;
                    }
                }
                if (isMax) sources.push_back(idx);
            }
        }
    }

    // 4. Tracé des troncs depuis les sources jusqu'à la mer de la plaque
    for (int src : sources) {
        int cur = src;
        for (int guard = 0; guard < kCount && cur != -1; ++guard) {
            onMainPath[cur]         = true;
            outNodes[cur].waterFlow = std::max(outNodes[cur].waterFlow, 2.0f);
            if (!inPlate[cur] || outNodes[cur].altitude <= p.oceanLevel) break;
            cur = downstream[cur];
        }
    }

    // 5. Tri topologique exact amont -> aval (algorithme de Kahn) + cumul des débits
    for (int i = 0; i < kCount; ++i) {
        if (!inPlate[i] || outNodes[i].altitude <= p.oceanLevel) continue;
        const float elevFactor =
            glm::smoothstep(p.oceanLevel + 10.0f, p.highMountainHeight * 0.7f, outNodes[i].altitude);
        const float runoff    = 0.20f + 1.3f * climates[i].mountainStrength + 0.7f * elevFactor;
        outNodes[i].waterFlow = std::max(outNodes[i].waterFlow, runoff);
    }

    for (int u = 0; u < kCount; ++u) {
        const int v = downstream[u];
        if (v != -1) ++inDegree[v];
    }
    order.reserve(kCount);
    for (int u = 0; u < kCount; ++u) {
        if (inDegree[u] == 0) order.push_back(u);
    }
    for (std::size_t head = 0; head < order.size(); ++head) {
        const int u = order[head];
        const int v = downstream[u];
        if (v != -1 && --inDegree[v] == 0) order.push_back(v);
    }

    for (int u : order) {
        const int v = downstream[u];
        if (v != -1 && inPlate[u] && outNodes[u].altitude > p.oceanLevel) {
            outNodes[v].waterFlow += outNodes[u].waterFlow;
        }
    }

    auto calcHalfWidth = [&](float flow) {
        const float w = std::max(p.riverWidthMin, 5.0f) + std::sqrt(std::max(flow, 0.0f)) * 3.2f;
        return glm::clamp(w, 5.0f, p.riverWidthMax) * 0.5f;
    };

    // Seuil d'affluent calibré pour la grille 128x128 (réseau hiérarchisé sans surcharge)
    const float flowThreshold = std::max(p.minRiverFlow * 8.0f, 32.0f);
    auto isActiveEdge = [&](int u) {
        if (!inPlate[u]) return false;
        const int v = downstream[u];
        if (v == -1) return false;
        if (outNodes[u].altitude <= p.oceanLevel) return false;
        return onMainPath[u] || outNodes[u].waterFlow >= flowThreshold;
    };

    for (int u = 0; u < kCount; ++u) {
        if (isActiveEdge(u)) hasActiveUpstream[downstream[u]] = true;
    }

    // 5b. Profil altimétrique strictement décroissant et collé au sol réel (breaching, pas de filledAlt aérien)
    riverAlt.resize(kCount);
    for (int i = 0; i < kCount; ++i) {
        riverAlt[i] = outNodes[i].altitude;
    }
    for (int u : order) {
        if (!isActiveEdge(u)) continue;
        const int v = downstream[u];
        if (v == -1) continue;
        const float dist       = glm::length(outNodes[v].position - outNodes[u].position);
        const float minDrop    = std::max(0.08f, dist * 0.0008f);
        const float oceanFloor = p.oceanLevel - 1.0f;
        const float targetV    = (!inPlate[v] || outNodes[v].altitude <= p.oceanLevel)
                                     ? (p.oceanLevel - 2.5f)
                                     : std::max(oceanFloor, riverAlt[u] - minDrop);
        riverAlt[v] = std::min(riverAlt[v], targetV);
    }

    // 6. Émission des courbes de Bézier quadratiques C1 monotones + embouchures mer
    auto pushEdge = [&](glm::vec2 p0, glm::vec2 p1, float h0, float h1, float w0, float w1) {
        if (static_cast<int>(outEdges.size()) >= kMaxEdgesPerPlate) return;
        h1 = std::min(h1, h0);
        outEdges.push_back(MacroEdge{p0, p1, h0, h1, std::max(w0, 0.0f), std::max(w1, 0.0f)});
    };

    for (int u : order) {
        if (!isActiveEdge(u)) continue;

        const int       v     = downstream[u];
        const float     altU  = riverAlt[u];
        const float     altV  = std::min(riverAlt[v], altU);
        const glm::vec2 midUV = 0.5f * (outNodes[u].position + outNodes[v].position);
        const float     altUV = 0.5f * (altU + altV);
        const float     wU    = calcHalfWidth(outNodes[u].waterFlow);
        const float     wV    = calcHalfWidth(outNodes[v].waterFlow);
        const float     wMidU = 0.5f * (wU + wV);

        if (!hasActiveUpstream[u]) {
            const float startW = 1.2f;
            pushEdge(outNodes[u].position, midUV, altU, altUV, startW, wMidU);
        }

        if (isActiveEdge(v)) {
            const int       w     = downstream[v];
            const float     altW  = std::min(riverAlt[w], altV);
            const glm::vec2 midVW = 0.5f * (outNodes[v].position + outNodes[w].position);
            const float     altVW = 0.5f * (altV + altW);
            const float     wW    = calcHalfWidth(outNodes[w].waterFlow);
            const float     wMidV = 0.5f * (wV + wW);

            glm::vec2 prevP = midUV;
            float     prevH = altUV;
            float     prevW = wMidU;

            for (int s = 1; s <= kSubdivs; ++s) {
                const float t  = static_cast<float>(s) / static_cast<float>(kSubdivs);
                const float it = 1.0f - t;

                const glm::vec2 curP = (it * it) * midUV + (2.0f * it * t) * outNodes[v].position + (t * t) * midVW;
                const float     curH = std::min(prevH, (it * it) * altUV + (2.0f * it * t) * altV + (t * t) * altVW);
                const float     curW = glm::mix(wMidU, wMidV, t);

                pushEdge(prevP, curP, prevH, curH, prevW, curW);
                prevP = curP;
                prevH = curH;
                prevW = curW;
            }
        } else {
            // Embouchure : prolongée jusque dans l'océan de la plaque avec estuaire élargi
            const bool  hitsOcean = !inPlate[v] || outNodes[v].altitude <= p.oceanLevel;
            const float endH      = hitsOcean ? (p.oceanLevel - 3.0f) : altV;
            const float endW      = hitsOcean ? std::min(wV * 1.45f, p.riverWidthMax * 0.65f) : wV * 1.15f;
            pushEdge(midUV, outNodes[v].position, altUV, endH, wMidU, endW);
        }
    }
}

void BuildPlateHydrology(glm::ivec2 plateCell, const WorldGenParams& p,
                         std::vector<MacroNode>& outNodes, std::vector<MacroEdge>& outEdges) {
    MacroGraphScratch scratch;
    BuildPlateHydrology(plateCell, p, outNodes, outEdges, scratch);
}

}  // namespace env::world

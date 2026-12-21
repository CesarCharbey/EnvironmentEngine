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
            if (climates[idx].mountainStrength <= 0.20f || climates[idx].desert > 0.45f) continue;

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

    // 3b. Décale légèrement chaque source hors des pics pointus vers son cirque / replat aval
    for (int& src : sources) {
        const int d1 = downstream[src];
        if (d1 != -1 && inPlate[d1] && outNodes[d1].altitude > p.oceanLevel + 25.0f && climates[d1].desert <= 0.45f) {
            src = d1;
        }
    }
    std::sort(sources.begin(), sources.end());
    sources.erase(std::unique(sources.begin(), sources.end()), sources.end());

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

    // 5. Tri topologique exact amont -> aval (algorithme de Kahn) + cumul des débits pondéré par le climat
    for (int i = 0; i < kCount; ++i) {
        if (!inPlate[i] || outNodes[i].altitude <= p.oceanLevel) continue;
        const float elevFactor =
            glm::smoothstep(p.oceanLevel + 10.0f, p.highMountainHeight * 0.7f, outNodes[i].altitude);
        const float desertDamp = 1.0f - 0.92f * glm::clamp(climates[i].desert, 0.0f, 1.0f);
        const float humBoost   = 0.55f + 0.85f * climates[i].moisture + 0.35f * climates[i].swamp;
        const float runoff     = (0.18f + 1.35f * climates[i].mountainStrength + 0.65f * elevFactor)
                               * humBoost * desertDamp;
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

    // Seuil d'affluent calibré + interdiction de naissance spontanée d'affluents en désert aride
    const float flowThreshold = std::max(p.minRiverFlow * 8.0f, 32.0f);
    std::vector<std::uint8_t> activeEdge(kCount, 0);
    for (int u : order) {
        if (!inPlate[u]) continue;
        const int v = downstream[u];
        if (v == -1 || outNodes[u].altitude <= p.oceanLevel) continue;
        const bool dryDesertSpawn = (climates[u].desert > 0.45f && climates[u].mountainStrength < 0.25f);
        const bool spawnOk        = outNodes[u].waterFlow >= flowThreshold && !dryDesertSpawn;
        if (onMainPath[u] || hasActiveUpstream[u] || spawnOk) {
            activeEdge[u]        = 1;
            hasActiveUpstream[v] = true;
        }
    }
    auto isActiveEdge = [&](int u) { return activeEdge[u] != 0; };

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

    // Altitudes médianes unifiées par segment actif (garantit riverAlt[u] >= edgeMidAlt[u] >= riverAlt[v])
    // + parent principal par nœud (évite les doublons de segments aux confluences).
    std::vector<float> edgeMidAlt(kCount, 0.0f);
    std::vector<int>   mainParent(kCount, -1);
    for (int u : order) {
        if (!isActiveEdge(u)) continue;
        const int       v         = downstream[u];
        const glm::vec2 midUV     = 0.5f * (outNodes[u].position + outNodes[v].position);
        const bool      nearSwamp = (climates[u].swamp > 0.005f || climates[v].swamp > 0.005f);
        float           mAlt      = 0.5f * (riverAlt[u] + riverAlt[v]);
        if (nearSwamp) {
            mAlt = std::min(mAlt, std::max(EvalMacroBaseHeightCpu(midUV, p), p.oceanLevel - 2.5f));
        }
        edgeMidAlt[u] = std::clamp(mAlt, riverAlt[v], riverAlt[u]);

        if (mainParent[v] == -1 || outNodes[u].waterFlow > outNodes[mainParent[v]].waterFlow) {
            mainParent[v] = u;
        }
    }

    // 6. Émission des courbes de Bézier quadratiques C1 monotones, sources réalistes & embouchures mer
    auto pushEdge = [&](glm::vec2 p0, glm::vec2 p1, float h0, float h1, float w0, float w1) {
        if (static_cast<int>(outEdges.size()) >= kMaxEdgesPerPlate) return;
        h1 = std::min(h1, h0);
        outEdges.push_back(MacroEdge{p0, p1, h0, h1, std::max(w0, 0.0f), std::max(w1, 0.0f)});
    };

    auto emitCurvedSource = [&](glm::vec2 pStart, glm::vec2 pEnd, float altStart, float altEnd, float wStart, float wEnd) {
        const glm::vec2 diff   = pEnd - pStart;
        const float     segLen = glm::length(diff);
        if (segLen < 1.0f) {
            pushEdge(pStart, pEnd, altStart, altEnd, wStart, wEnd);
            return;
        }
        const glm::vec2 perp  = glm::vec2(-diff.y, diff.x) / segLen;
        const glm::vec2 hBend = Hash22Cpu(pStart * 0.03f, p.seed + 503);
        const glm::vec2 ctrl  = 0.5f * (pStart + pEnd) + perp * (hBend.x * 0.14f * segLen);
        constexpr int   kSrcSubdivs = 3;
        glm::vec2       prevP = pStart;
        float           prevH = altStart;
        float           prevW = wStart;
        for (int s = 1; s <= kSrcSubdivs; ++s) {
            const float     t    = static_cast<float>(s) / static_cast<float>(kSrcSubdivs);
            const float     it   = 1.0f - t;
            const glm::vec2 curP = (it * it) * pStart + (2.0f * it * t) * ctrl + (t * t) * pEnd;
            const float     curH = (s == kSrcSubdivs) ? std::min(prevH, altEnd) : std::clamp(glm::mix(altStart, altEnd, t), altEnd, prevH);
            const float     curW = glm::mix(wStart, wEnd, t);
            pushEdge(prevP, curP, prevH, curH, prevW, curW);
            prevP = curP;
            prevH = curH;
            prevW = curW;
        }
    };

    for (int u : order) {
        if (!isActiveEdge(u)) continue;

        const int       v     = downstream[u];
        const float     altU  = riverAlt[u];
        const float     altV  = std::min(riverAlt[v], altU);
        const glm::vec2 midUV = 0.5f * (outNodes[u].position + outNodes[v].position);
        const float     altUV = edgeMidAlt[u];
        const float     wU    = calcHalfWidth(outNodes[u].waterFlow);
        const float     wV    = calcHalfWidth(outNodes[v].waterFlow);
        const float     wMidU = 0.5f * (wU + wV);

        if (!hasActiveUpstream[u]) {
            const glm::vec2 srcPos = outNodes[u].position;
            const float     mtnF   = std::max(climates[u].alpineMask, climates[u].plateauMask);
            const float     hPick  = Hash22Cpu(srcPos * 0.01f, p.seed + 719).x * 0.5f + 0.5f;

            // Direction amont pour tester une résurgence karstique adossée à une falaise intacte
            const int gxU = u % kSide;
            const int gyU = u / kSide;
            glm::vec2 flowOut = midUV - srcPos;
            const float fLen  = glm::length(flowOut);
            glm::vec2 upDir   = (fLen > 1e-4f) ? (-flowOut / fLen) : glm::vec2(0.0f, 1.0f);
            float     bestGain = 10.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int nx = gxU + dx, ny = gyU + dy;
                    if (nx < 0 || nx >= kSide || ny < 0 || ny >= kSide) continue;
                    const int nb = ny * kSide + nx;
                    if (!inPlate[nb]) continue;
                    const float gain = outNodes[nb].altitude - outNodes[u].altitude;
                    if (gain > bestGain) {
                        const glm::vec2 dVec = outNodes[nb].position - srcPos;
                        const float     dLen = glm::length(dVec);
                        if (dLen > 1e-4f) {
                            bestGain = gain;
                            upDir    = dVec / dLen;
                        }
                    }
                }
            }

            bool emitted = false;
            // 1. Résurgence karstique en grotte 3D
            if (mtnF > 0.25f && altU > p.oceanLevel + 60.0f && hPick < 0.42f &&
                static_cast<int>(outEdges.size()) + 4 <= kMaxEdgesPerPlate) {
                const glm::vec2 pBack = srcPos + upDir * 95.0f;
                const float     hBack = EvalTerrainHeightCpu(pBack, p);
                const float     hExit = EvalTerrainHeightCpu(midUV, p);
                if (hBack - altU > 42.0f && hExit - altUV < 36.0f) {
                    const float wSpring = glm::clamp(wMidU * 0.85f, 2.2f, 4.5f);
                    outEdges.push_back(MacroEdge{pBack, srcPos, altU + 0.6f, altU, wSpring, wSpring,
                                                 1.0f, 0.0f, -1.0f, 0.0f});
                    emitCurvedSource(srcPos, midUV, altU, altUV, wSpring, wMidU);
                    emitted = true;
                }
            }

            // 2. Lac de cirque / tarn d'altitude
            if (!emitted && mtnF > 0.30f && altU > p.oceanLevel + 95.0f && hPick < 0.82f &&
                static_cast<int>(outEdges.size()) + 4 <= kMaxEdgesPerPlate) {
                const float R = glm::mix(
                    16.0f, 30.0f, Hash22Cpu(srcPos * 0.02f, p.seed + 811).x * 0.5f + 0.5f);
                const float     lakeAlt = std::max(altUV + 0.35f, std::min(altU, altUV + 2.5f));
                const glm::vec2 dir     = (fLen > 1e-4f) ? (flowOut / fLen) : glm::vec2(1.0f, 0.0f);
                const glm::vec2 perp(-dir.y, dir.x);
                const glm::vec2 axis = glm::normalize(perp * 0.85f + dir * 0.35f);
                const glm::vec2 pA   = srcPos - axis * (0.45f * R);
                const glm::vec2 pB   = srcPos + axis * (0.45f * R);
                outEdges.push_back(MacroEdge{pA, pB, lakeAlt, lakeAlt, R, -1.0f});
                emitCurvedSource(srcPos, midUV, lakeAlt, altUV, glm::clamp(wMidU * 0.65f, 1.4f, 3.0f), wMidU);
                emitted = true;
            }

            // 3. Mare / source de forêt ou de plaine humide
            if (!emitted && mtnF <= 0.30f && climates[u].swamp < 0.35f && climates[u].desert < 0.35f &&
                hPick < 0.52f && static_cast<int>(outEdges.size()) + 4 <= kMaxEdgesPerPlate) {
                const float R = glm::mix(
                    11.0f, 22.0f, Hash22Cpu(srcPos * 0.02f, p.seed + 823).x * 0.5f + 0.5f);
                const float     lakeAlt = std::max(altUV + 0.35f, std::min(altU, altUV + 2.5f));
                const glm::vec2 dir     = (fLen > 1e-4f) ? (flowOut / fLen) : glm::vec2(1.0f, 0.0f);
                const glm::vec2 perp(-dir.y, dir.x);
                const glm::vec2 axis = glm::normalize(perp * 0.80f + dir * 0.40f);
                const glm::vec2 pA   = srcPos - axis * (0.50f * R);
                const glm::vec2 pB   = srcPos + axis * (0.50f * R);
                outEdges.push_back(MacroEdge{pA, pB, lakeAlt, lakeAlt, R, -1.0f});
                emitCurvedSource(srcPos, midUV, lakeAlt, altUV, 1.2f, wMidU);
                emitted = true;
            }

            // 4. Tête de vallon progressive ou exutoire de marécage (départ lisse à w = 0)
            if (!emitted) {
                emitCurvedSource(srcPos, midUV, altU, altUV, 0.0f, wMidU);
            }
        }

        if (isActiveEdge(v)) {
            const int       w          = downstream[v];
            const float     altVClamped = std::min(riverAlt[v], altUV);
            const float     altVW       = std::min(edgeMidAlt[v], altVClamped);
            const glm::vec2 midVW      = 0.5f * (outNodes[v].position + outNodes[w].position);
            const bool      nearSwampV = (climates[u].swamp > 0.005f || climates[v].swamp > 0.005f || climates[w].swamp > 0.005f);
            const float     wW         = calcHalfWidth(outNodes[w].waterFlow);
            const float     wMidV      = 0.5f * (wV + wW);

            if (u == mainParent[v]) {
                glm::vec2 prevP = midUV;
                float     prevH = altUV;
                float     prevW = wMidU;

                for (int s = 1; s <= kSubdivs; ++s) {
                    const float t  = static_cast<float>(s) / static_cast<float>(kSubdivs);
                    const float it = 1.0f - t;

                    const glm::vec2 curP = (it * it) * midUV + (2.0f * it * t) * outNodes[v].position + (t * t) * midVW;
                    const float     bezH = (it * it) * altUV + (2.0f * it * t) * altVClamped + (t * t) * altVW;
                    float           curH = (s == kSubdivs) ? altVW : std::clamp(bezH, altVW, prevH);
                    if (nearSwampV && s < kSubdivs) {
                        curH = std::max(altVW, std::min(curH, std::max(EvalMacroBaseHeightCpu(curP, p), p.oceanLevel - 2.5f)));
                    }
                    const float     curW = glm::mix(wMidU, wMidV, t);

                    pushEdge(prevP, curP, prevH, curH, prevW, curW);
                    prevP = curP;
                    prevH = curH;
                    prevW = curW;
                }
            } else {
                // Affluent secondaire : se raccorde exactement en midVW (début du tronçon v -> w)
                // Garantit altUV >= riverAlt[v] >= edgeMidAlt[v] = altVW (0 jonction montante, 0 écart).
                const glm::vec2 pEnd = midVW;
                const float     hEnd = std::min(altUV, altVW);
                const glm::vec2 ctrl = glm::mix(0.5f * (midUV + pEnd), outNodes[v].position, 0.55f);

                constexpr int kTribSubdivs = 4;
                const float   wEnd         = std::min(wMidU, wMidV);
                glm::vec2     prevP        = midUV;
                float         prevH        = altUV;
                float         prevW        = wMidU;
                for (int s = 1; s <= kTribSubdivs; ++s) {
                    const float     t    = static_cast<float>(s) / static_cast<float>(kTribSubdivs);
                    const float     it   = 1.0f - t;
                    const glm::vec2 curP = (it * it) * midUV + (2.0f * it * t) * ctrl + (t * t) * pEnd;
                    const float     tAlt = std::pow(t, 0.55f);
                    const float     curH = (s == kTribSubdivs)
                                               ? hEnd
                                               : std::clamp(glm::mix(altUV, hEnd, tAlt), hEnd, prevH);
                    const float     curW = glm::mix(wMidU, wEnd, t);
                    pushEdge(prevP, curP, prevH, curH, prevW, curW);
                    prevP = curP;
                    prevH = curH;
                    prevW = curW;
                }
            }
        } else {
            // Embouchure : prolongée loin dans l'océan pour franchir les dunes côtières et méandres
            const bool  hitsOcean = !inPlate[v] || outNodes[v].altitude <= p.oceanLevel;
            const float endH      = std::min(altUV, hitsOcean ? (p.oceanLevel - 4.0f) : altV);
            const float endW      = hitsOcean ? std::min(wV * 1.65f, p.riverWidthMax * 0.70f) : wV * 1.15f;
            glm::vec2   endP      = outNodes[v].position;
            if (hitsOcean) {
                const glm::vec2 dir = outNodes[v].position - midUV;
                const float     len = glm::length(dir);
                if (len > 1e-3f) endP += (dir / len) * 75.0f;
            }
            pushEdge(midUV, endP, altUV, endH, wMidU, endW);
        }
    }
}

void BuildPlateHydrology(glm::ivec2 plateCell, const WorldGenParams& p,
                         std::vector<MacroNode>& outNodes, std::vector<MacroEdge>& outEdges) {
    MacroGraphScratch scratch;
    BuildPlateHydrology(plateCell, p, outNodes, outEdges, scratch);
}

}  // namespace env::world

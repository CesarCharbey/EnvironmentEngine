// shaders/world/world_hydrology.glsl                                   [DEV 1]
// Cuvettes de marais et creusement / blending à la demande des rivières locales par plaque
// (arXiv:2610.00301v1) : distance exacte aux segments Bézier mis en cache et vallée monotone.
#ifndef ENV_WORLD_HYDROLOGY_GLSL
#define ENV_WORLD_HYDROLOGY_GLSL

#if defined(ENV_HYDRO_SHARED_EDGES) || defined(ENV_HORIZON_TILE_EDGES)
shared MacroEdge sEdges[64];
#endif

// Parcourt uniquement les segments de rivière et lobes de lacs retenus pour ce chunk / tuile.
vec3 getSignedRiverInfo(vec2 worldPos, float mtnFactor, int edgeOffset, int edgeCount,
                        out float outBestTunnel, out float outSmoothTunnel, out float outVaultH, out float outIsLake) {
    if (edgeCount <= 0) {
        outBestTunnel   = 0.0;
        outSmoothTunnel = 0.0;
        outVaultH       = 0.0;
        outIsLake       = 0.0;
        return vec3(RIVER_SDF_FAR, 0.0, 0.0);
    }

    // Méandres doux en plaine, fortement amortis en montagne pour préserver la cohérence de la vallée
    vec2 meanderPos = worldPos;
    if (uMeanderStrength > 0.01) {
        vec2  mq       = worldPos / 300.0;
        float safeMean = min(uMeanderStrength, 32.0) * mix(1.0, 0.12, smoothstep(0.05, 0.35, mtnFactor));
        meanderPos += vec2(perlin(mq + vec2(3.1, 7.4)), perlin(mq + vec2(8.2, 1.9))) * safeMean;
    }

    float minSdf     = RIVER_SDF_FAR;
    float secSdf     = RIVER_SDF_FAR;
    float bestAlt    = 0.0;
    float secAlt     = 0.0;
    float bestWidth  = 0.0;
    float bestTunnel = 0.0;
    float secTunnel  = 0.0;
    float bestVaultH = 0.0;
    float bestIsLake = 0.0;
    float altNum         = 0.0;
    float tunNum         = 0.0;
    float altDen         = 0.0;
    bool  hasShoreNoise  = false;
    float shoreNoiseBase = 0.0;

    for (int i = 0; i < edgeCount; ++i) {
#if defined(ENV_HYDRO_SHARED_EDGES)
        MacroEdge e          = (i < 64) ? sEdges[i] : uMacroEdges[edgeOffset + i];
#elif defined(ENV_HORIZON_TILE_EDGES)
        MacroEdge e          = (i < 64) ? sEdges[i] : uMacroEdges[uHorizonGrid[uint(edgeOffset + i)]];
#else
        MacroEdge e          = uMacroEdges[edgeOffset + i];
#endif
        bool      isLakeEdge = (e.w1 < 0.0);
        vec2      pa         = (isLakeEdge ? worldPos : meanderPos) - e.p0;
        vec2      ba         = e.p1 - e.p0;
        float     ba2        = dot(ba, ba);
        float     t          = (ba2 > 1e-4) ? clamp(dot(pa, ba) / ba2, 0.0, 1.0) : 0.0;
        float     w, d, alt, tun, vh;
        if (isLakeEdge) {
            if (!hasShoreNoise) {
                shoreNoiseBase = perlin(worldPos / 32.0 + vec2(9.3, 4.7)) * 0.22
                               + perlin(worldPos / 14.0 + vec2(2.1, 13.4)) * 0.07;
                hasShoreNoise = true;
            }
            w   = max(e.w0 * (1.0 + shoreNoiseBase), 4.0);
            d   = length(pa - ba * t) - w;
            alt = e.h0;
            tun = 0.0;
            vh  = 0.0;
        } else {
            w   = mix(e.w0, e.w1, t);
            d   = length(pa - ba * t) - w;
            alt = mix(e.h0, e.h1, t);
            tun = mix(e.tunnel0, e.tunnel1, t);
            vh  = mix(e.vaultH0, e.vaultH1, t);
        }
        if (d < minSdf) {
            secSdf     = minSdf;
            secAlt     = bestAlt;
            secTunnel  = bestTunnel;
            minSdf     = d;
            bestAlt    = alt;
            bestWidth  = w;
            bestTunnel = tun;
            bestVaultH = vh;
            bestIsLake = isLakeEdge ? 1.0 : 0.0;
        } else if (d < secSdf) {
            secSdf    = d;
            secAlt    = alt;
            secTunnel = tun;
        }
        float distPos = max(d, 0.0);
        if (distPos < 280.0) {
            float wt = exp(-distPos * 0.06);
            altNum += alt * wt;
            tunNum += tun * wt;
            altDen += wt;
        }
    }
    // Fusion C1 des confluences : lisse la crête brune en V et unifie l'altitude de façon symétrique
    if (minSdf < 6.0 && secSdf < 12.0) {
        const float kS = 6.0;
        float hS       = max(kS - (secSdf - minSdf), 0.0) / kS;
        minSdf        -= hS * hS * kS * 0.25;
        float overlapW = 0.5 * (1.0 - smoothstep(0.0, 14.0, secSdf - minSdf)) * smoothstep(10.0, 0.0, minSdf);
        bestAlt        = mix(bestAlt, secAlt, overlapW);
        bestTunnel     = mix(bestTunnel, secTunnel, overlapW);
    }
    float smoothAlt = (altDen > 1e-6) ? (altNum / altDen) : bestAlt;
    float smoothTun = (altDen > 1e-6) ? (tunNum / altDen) : bestTunnel;
    float altBlend  = smoothstep(10.0, 34.0, minSdf);
    float finalAlt  = mix(bestAlt, smoothAlt, altBlend);
    outBestTunnel   = bestTunnel;
    outSmoothTunnel = mix(bestTunnel, smoothTun, altBlend);
    outVaultH       = bestVaultH;
    outIsLake       = bestIsLake;
    return vec3(clamp(minSdf, -RIVER_SDF_FAR, RIVER_SDF_FAR), finalAlt, bestWidth);
}

float applySwampBasin(vec2 worldPos, float h, ClimateData c, float riverSDF) {
    if (c.swamp <= 0.001) return h;
    float basinBlend = smoothstep(0.18, 0.58, c.swamp);
    float waterBase  = max(uSwampLevel, uOceanLevel + 0.5);

    // Réseau de chenaux sinueux (bayous / roubines)
    vec2  chWarp  = worldPos + vec2(perlin(worldPos / 110.0), perlin(worldPos / 110.0 + vec2(5.2, 8.7))) * 26.0;
    float chN     = abs(perlin(chWarp / 85.0 + vec2(3.4, 11.2)));
    float channel = 1.0 - smoothstep(0.0, 0.22, chN);

    // Mosaïque d'îlots / buttes tourbeuses émergées (~40-55 %) et mares / chenaux peu profonds
    float macroIsland = perlin(worldPos / 72.0 + vec2(17.1, 4.3)) * 0.65
                      + perlin(worldPos / 26.0 + vec2(8.4, 21.7)) * 0.35;
    float microBump   = perlin(worldPos / 11.0 + vec2(2.7, 13.9)) * 0.16;
    float islandH     = waterBase + 0.38 + macroIsland * 1.15 + microBump - channel * 1.15;
    islandH           = smoothMax(islandH, uOceanLevel + 0.25, 0.35);

    // Garde le chenal fluvial principal ouvert et empêche les buttes de tourbe de rehausser les berges
    float riverBedKeep  = 1.0 - smoothstep(-1.5, 1.5, riverSDF);
    float riverBankKeep = 1.0 - smoothstep(1.5, 8.5, riverSDF);
    float bankH         = min(islandH, max(h, waterBase + 0.15));
    float swampH        = mix(islandH, bankH, riverBankKeep);
    float bayouTarget   = mix(swampH, min(h, waterBase - 1.5), riverBedKeep);
    return mix(h, bayouTarget, basinBlend);
}

// Option 1 + Option 2 (cavernes 3D) + Sources réalistes (lacs de cirque, mares, têtes progressives, résurgences)
float applyDrainageValleyAndRiver(vec2 worldPos, float hMacro, float hDetail, ClimateData c,
                                  int edgeOffset, int edgeCount,
                                  out float outRiverSDF, out float outHoleMask) {
    if (edgeCount <= 0) {
        outRiverSDF = RIVER_SDF_FAR;
        outHoleMask = 0.0;
        return hMacro + hDetail;
    }

    float mtnFactor  = max(c.alpineMask, c.plateauMask);
    float bestTunnel, smoothTunnel, bestVaultH, bestIsLake;
    vec3  riverInfo  = getSignedRiverInfo(worldPos, mtnFactor, edgeOffset, edgeCount, bestTunnel, smoothTunnel, bestVaultH, bestIsLake);
    float rawSdf     = riverInfo.x;
    float riverAlt   = max(riverInfo.y, uOceanLevel - 2.5);
    float localWidth = riverInfo.z;

    float sourceFade    = (bestIsLake > 0.5) ? 1.0 : smoothstep(0.0, 2.2, localWidth);
    float headScale     = (bestIsLake > 0.5) ? 1.0 : mix(0.28, 1.0, smoothstep(0.0, 2.8, localWidth));
    float oceanFade     = smoothstep(uOceanLevel - 6.0, uOceanLevel - 2.5, hMacro);
    float swampCarveDamp = 1.0 - 0.55 * smoothstep(0.30, 0.65, c.swamp);
    float intensity     = oceanFade * sourceFade;

    float maxPush = uRiverHalfWidth + uBankWidth + 20.0;
    float sdf     = clamp(rawSdf + (1.0 - intensity) * maxPush, -RIVER_SDF_FAR, RIVER_SDF_FAR);

    float widthNorm     = clamp((localWidth - 1.2) / max(uRiverHalfWidth - 1.2, 1.0), 0.0, 1.0);
    float bankFlat      = (bestIsLake > 0.5) ? max(uBankWidth, 7.5) : max(uBankWidth, 5.5 + 0.18 * localWidth);
    float macroOver     = max(0.0, hMacro - (riverAlt + 0.35));
    float wallJitter    = 1.0 + perlin(worldPos / 75.0 + vec2(4.2, 11.7)) * 0.14 * mtnFactor;
    float detailValleyW = clamp(mix(mix(44.0, 92.0, widthNorm), mix(52.0, 180.0, widthNorm), mtnFactor) * wallJitter,
                                40.0, 210.0) * headScale;
    float macroValleyW  = clamp(max(detailValleyW, (44.0 + macroOver * 2.2) * headScale), detailValleyW, 255.0);

    float dBank         = max(sdf - bankFlat, 0.0);
    float channelTunnel = mix(bestTunnel, smoothTunnel, smoothstep(6.0, 24.0, dBank));
    float carveKeep     = 1.0 - smoothstep(0.18, 0.65, channelTunnel);
    float carveInt      = intensity * carveKeep;
    float outerDamp     = mix(1.0, swampCarveDamp, smoothstep(0.0, 12.0, dBank));
    float valleyInt     = intensity * carveKeep * outerDamp;
    float dMask         = smoothstep(0.0, detailValleyW, dBank);
    dMask               = mix(dMask, dMask * dMask, 0.35 + 0.40 * widthNorm);
    float mMask         = smoothstep(0.0, macroValleyW, dBank);
    float effDMask      = mix(1.0, dMask, valleyInt);
    float effMMask      = mix(1.0, mMask, valleyInt);

    float h = mix(riverAlt + 0.35, hMacro, effMMask) + hDetail * effDMask;

    // Lit de la rivière / cuvette de lac sous des berges horizontales (river_surface.comp Dev 2)
    float bedBlend       = 1.0 - smoothstep(-1.5, 0.5, sdf);
    float lakeExtra      = (bestIsLake > 0.5) ? clamp(-sdf * 0.14, 0.0, 3.2) : 0.0;
    float effectiveDepth = max(uRiverDepth * 0.85, 2.4) + lakeExtra;
    h -= effectiveDepth * bedBlend * carveInt;

    // Coupe nette avant la remontée de falaise (carveKeep démarre à 0.18) pour un raccord plat avec cave_water
    outRiverSDF = (bestTunnel > 0.16) ? RIVER_SDF_FAR : sdf;

    // Masque de portail : reste strictement sous la voûte 3D pour éviter toute fente verticale sur les falaises
    float dAxis    = rawSdf + localWidth;
    float innerW   = max(localWidth + 6.0, 10.0);
    float uArch    = clamp(dAxis / innerW, 0.0, 1.0);
    float archTopY = riverAlt + 1.5 + max(bestVaultH, 14.0) * sqrt(max(0.0, 1.0 - uArch * uArch));
    bool  isHole   = (bestTunnel > 0.14) && (dAxis < innerW - 1.5) && (h < archTopY - 1.0) && (intensity > 0.25);
    outHoleMask    = isHole ? 1.0 : 0.0;
    return h;
}

#endif  // ENV_WORLD_HYDROLOGY_GLSL

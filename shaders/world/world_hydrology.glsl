// shaders/world/world_hydrology.glsl                                   [DEV 1]
// Cuvettes de marais et creusement / blending à la demande des rivières locales par plaque
// (arXiv:2610.00301v1) : distance exacte aux segments Bézier mis en cache et vallée monotone.
#ifndef ENV_WORLD_HYDROLOGY_GLSL
#define ENV_WORLD_HYDROLOGY_GLSL

// Parcourt uniquement les segments de rivière retenus pour ce chunk (culling spatial CPU).
vec3 getSignedRiverInfo(vec2 worldPos, float mtnFactor,
                        out float outBestTunnel, out float outSmoothTunnel, out float outVaultH) {
    if (uChunkEdgeCount <= 0) {
        outBestTunnel   = 0.0;
        outSmoothTunnel = 0.0;
        outVaultH       = 0.0;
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
    float bestAlt    = 0.0;
    float bestWidth  = 0.0;
    float bestTunnel = 0.0;
    float bestVaultH = 0.0;
    float altNum     = 0.0;
    float tunNum     = 0.0;
    float altDen     = 0.0;

    for (int i = 0; i < uChunkEdgeCount; ++i) {
        MacroEdge e   = uMacroEdges[uChunkEdgeOffset + i];
        vec2      pa  = meanderPos - e.p0;
        vec2      ba  = e.p1 - e.p0;
        float     t   = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
        float     w   = mix(e.w0, e.w1, t);
        float     d   = length(pa - ba * t) - w;
        float     alt = mix(e.h0, e.h1, t);
        float     tun = mix(e.tunnel0, e.tunnel1, t);
        float     vh  = mix(e.vaultH0, e.vaultH1, t);
        if (d < minSdf) {
            minSdf     = d;
            bestAlt    = alt;
            bestWidth  = w;
            bestTunnel = tun;
            bestVaultH = vh;
        }
        float distPos = max(d, 0.0);
        if (distPos < 280.0) {
            float wt = exp(-distPos * 0.06);
            altNum += alt * wt;
            tunNum += tun * wt;
            altDen += wt;
        }
    }
    float smoothAlt = (altDen > 1e-6) ? (altNum / altDen) : bestAlt;
    float smoothTun = (altDen > 1e-6) ? (tunNum / altDen) : bestTunnel;
    float altBlend  = smoothstep(4.5, 28.0, minSdf);
    float finalAlt  = mix(bestAlt, smoothAlt, altBlend);
    outBestTunnel   = bestTunnel;
    outSmoothTunnel = mix(bestTunnel, smoothTun, altBlend);
    outVaultH       = bestVaultH;
    return vec3(clamp(minSdf, -RIVER_SDF_FAR, RIVER_SDF_FAR), finalAlt, bestWidth);
}

float applySwampBasin(vec2 worldPos, float h, ClimateData c) {
    if (c.swamp <= 0.001) return h;
    float basinBlend = smoothstep(0.25, 0.60, c.swamp);
    float hSwamp     = max(uSwampLevel - 0.6, uOceanLevel + 0.3) + perlin(worldPos / 55.0) * 0.25;
    return mix(h, hSwamp, basinBlend);
}

// Option 1 + Option 2 (cavernes 3D) : le relief haute fréquence s'efface en vallée ouverte, mais la
// montagne reste 100 % INTACTE au-dessus des tunnels (carveKeep -> 0) ; un masque de portail (outHoleMask)
// découpe uniquement les bouches d'entrée/sortie où la galerie 3D Surface Nets prend le relais.
float applyDrainageValleyAndRiver(vec2 worldPos, float hMacro, float hDetail, ClimateData c,
                                  out float outRiverSDF, out float outHoleMask) {
    if (uChunkEdgeCount <= 0) {
        outRiverSDF = RIVER_SDF_FAR;
        outHoleMask = 0.0;
        return hMacro + hDetail;
    }

    float mtnFactor  = max(c.alpineMask, c.plateauMask);
    float bestTunnel, smoothTunnel, bestVaultH;
    vec3  riverInfo  = getSignedRiverInfo(worldPos, mtnFactor, bestTunnel, smoothTunnel, bestVaultH);
    float rawSdf     = riverInfo.x;
    float riverAlt   = max(riverInfo.y, uOceanLevel - 2.5);
    float localWidth = riverInfo.z;

    float sourceFade = smoothstep(0.0, 1.0, localWidth);
    float oceanFade  = smoothstep(uOceanLevel - 3.5, uOceanLevel - 0.5, hMacro);
    float swampFade  = 1.0 - smoothstep(0.35, 0.55, c.swamp);
    float intensity  = oceanFade * sourceFade * swampFade;

    float carveKeep  = 1.0 - smoothstep(0.08, 0.68, smoothTunnel);
    float carveInt   = intensity * carveKeep;

    float maxPush = uRiverHalfWidth + uBankWidth + 20.0;
    float sdf     = clamp(rawSdf + (1.0 - intensity) * maxPush, -RIVER_SDF_FAR, RIVER_SDF_FAR);

    float widthNorm     = clamp((localWidth - 1.2) / max(uRiverHalfWidth - 1.2, 1.0), 0.0, 1.0);
    float bankFlat      = max(uBankWidth * 0.75, 4.5);
    float macroOver     = max(0.0, hMacro - (riverAlt + 0.35));
    float wallJitter    = 1.0 + perlin(worldPos / 75.0 + vec2(4.2, 11.7)) * 0.14 * mtnFactor;
    float detailValleyW = clamp(mix(mix(44.0, 92.0, widthNorm), mix(52.0, 180.0, widthNorm), mtnFactor) * wallJitter,
                                40.0, 210.0);
    float macroValleyW  = clamp(max(detailValleyW, 44.0 + macroOver * 2.2), detailValleyW, 255.0);

    float dBank    = max(sdf - bankFlat, 0.0);
    float dMask    = smoothstep(0.0, detailValleyW, dBank);
    dMask          = mix(dMask, dMask * dMask, 0.35 + 0.40 * widthNorm);
    float mMask    = smoothstep(0.0, macroValleyW, dBank);
    float effDMask = mix(1.0, dMask, carveInt);
    float effMMask = mix(1.0, mMask, carveInt);

    float h = mix(riverAlt + 0.35, hMacro, effMMask) + hDetail * effDMask;

    // Lit de la rivière sous des berges rigoureusement horizontales (river_surface.comp Dev 2)
    float bedBlend       = 1.0 - smoothstep(-1.5, 0.5, sdf);
    float effectiveDepth = max(uRiverDepth * 0.85, 2.4);
    h -= effectiveDepth * bedBlend * carveInt;

    // Coupe la rivière à ciel ouvert à l'entrée du tunnel (le ruban 3D souterrain prend le relais)
    float openRiverFade = 1.0 - smoothstep(0.10, 0.22, bestTunnel);
    outRiverSDF = clamp(rawSdf + (1.0 - intensity * openRiverFade) * maxPush, -RIVER_SDF_FAR, RIVER_SDF_FAR);

    // Masque de portail : perce le terrain intact aux embouchures sur toute la section du tunnel (pas de seuil en Y)
    float dAxis    = rawSdf + localWidth;
    float innerW   = max(localWidth + 6.0, 10.0);
    float uArch    = clamp(dAxis / innerW, 0.0, 1.0);
    float archTopY = riverAlt + 1.5 + max(bestVaultH, 14.0) * sqrt(max(0.0, 1.0 - uArch * uArch));
    bool  isHole   = (bestTunnel > 0.09) && (dAxis < innerW - 0.5) && (h < archTopY - 0.2) && (intensity > 0.25);
    outHoleMask    = isHole ? 1.0 : 0.0;
    return h;
}

#endif  // ENV_WORLD_HYDROLOGY_GLSL

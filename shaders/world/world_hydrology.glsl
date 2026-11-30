// shaders/world/world_hydrology.glsl                                   [DEV 1]
// Cuvettes de marais et creusement des rivières issues du graphe macro (de la montagne à l'océan).
#ifndef ENV_WORLD_HYDROLOGY_GLSL
#define ENV_WORLD_HYDROLOGY_GLSL

vec3 getSignedRiverInfo(vec2 worldPos) {
    if (uMacroEdgeCount <= 0) return vec3(RIVER_SDF_FAR, 0.0, 0.0);

    vec2 meanderPos = worldPos;
    if (uMeanderStrength > 0.01) {
        vec2 q = worldPos / 300.0;
        meanderPos += vec2(perlin(q + vec2(3.1, 7.4)), perlin(q + vec2(8.2, 1.9))) * uMeanderStrength;
    }

    float minSdf    = RIVER_SDF_FAR;
    float bestAlt   = 0.0;
    float bestWidth = 0.0;

    for (int i = 0; i < uMacroEdgeCount; ++i) {
        MacroEdge e = uMacroEdges[i];
        vec2  pa = meanderPos - e.p0;
        vec2  ba = e.p1 - e.p0;
        float t  = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
        float w  = mix(e.w0, e.w1, t);
        float d  = length(pa - ba * t) - w;
        if (d < minSdf) {
            minSdf    = d;
            bestAlt   = mix(e.h0, e.h1, t);
            bestWidth = w;
        }
    }
    return vec3(clamp(minSdf, -RIVER_SDF_FAR, RIVER_SDF_FAR), bestAlt, bestWidth);
}

float applySwampBasin(vec2 worldPos, float h, ClimateData c) {
    if (c.swamp <= 0.001) return h;
    float basinBlend = smoothstep(0.25, 0.60, c.swamp);
    float hSwamp     = max(uSwampLevel - 0.6, uOceanLevel + 0.3) + perlin(worldPos / 55.0) * 0.25;
    return mix(h, hSwamp, basinBlend);
}

// Creuse les vallées et le lit des rivières depuis le cœur des massifs montagneux jusqu'à l'océan
// (aucune coupure en altitude : peakFade supprimé par rapport à 74bc28c).
float applyRiverCarving(vec2 worldPos, float h, ClimateData c, out float outRiverSDF) {
    vec3  riverInfo  = getSignedRiverInfo(worldPos);
    float rawSdf     = riverInfo.x;
    float riverAlt   = max(riverInfo.y, uOceanLevel - 1.5);
    float localWidth = riverInfo.z;

    float sourceFade = smoothstep(0.0, 2.5, localWidth);
    float oceanFade  = smoothstep(uOceanLevel - 3.0, uOceanLevel + 0.5, h);
    float swampFade  = 1.0 - smoothstep(0.35, 0.55, c.swamp);
    float intensity  = oceanFade * sourceFade * swampFade;

    float maxPush = uRiverHalfWidth + uBankWidth + 20.0;
    float sdf     = clamp(rawSdf + (1.0 - intensity) * maxPush, -RIVER_SDF_FAR, RIVER_SDF_FAR);

    float mtnFactor   = max(c.alpineMask, c.plateauMask);
    float valleyWidth = uBankWidth * mix(3.2, 4.2, mtnFactor);
    if (sdf < valleyWidth && intensity > 0.001) {
        float valleyBlend = 1.0 - smoothstep(0.0, max(valleyWidth, 0.1), sdf);
        float maxCarve    = mix(22.0, 68.0, mtnFactor);
        float safeTargetH = max(riverAlt + 1.2, h - maxCarve);
        float targetBankH = min(h, safeTargetH);
        h = mix(h, targetBankH, valleyBlend * valleyBlend * intensity);

        float bedBlend       = 1.0 - smoothstep(-uRiverHalfWidth * 0.15, max(uBankWidth * 0.55, 0.1), sdf);
        float effectiveDepth = max(uRiverDepth * 0.85, 2.4);
        h -= effectiveDepth * bedBlend * intensity;
    }

    outRiverSDF = sdf;
    return h;
}

#endif  // ENV_WORLD_HYDROLOGY_GLSL

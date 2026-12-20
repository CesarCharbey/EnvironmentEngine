#version 460 core
//  shaders/render/gbuffer_horizon.frag                                 [DEV 2]
//  Matériau G-Buffer PBR du clipmap d'horizon (32.768 km) :
//    * early_fragment_tests actif (rejet matériel gratuit derrière les chunks)
//    * Utilise directement uTerrainMaterialArray & terrain_pbr.glsl (triplanaire
//      roche, macro-variation, canopée forestière texturée, neige, pluie, sable)
layout(early_fragment_tests) in;

#include "common/global_ubo.glsl"
#include "render/terrain_pbr.glsl"

layout(binding = TEX_HydroMacro)           uniform sampler2D      uHorizonMacro;
layout(binding = TEX_CloudWeatherMap)      uniform sampler2D      uCloudWeatherMap;
layout(binding = TEX_TerrainMaterialArray) uniform sampler2DArray uTerrainMaterialArray;

uniform bool  uUseTerrainTextures;
uniform float uTerrainTileScale;
uniform float uTerrainNormalStrength;
uniform float uTerrainHeightBlend;

in VS_OUT {
    vec3 worldPos;
    vec2 uv;
    vec4 clipCurr;
    vec4 clipPrev;
} fsIn;

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oMaterial;
layout(location = 3) out vec2 oVelocity;

void main() {
    // Dérivées calculées en flux uniforme
    vec3  dPosX      = dFdx(fsIn.worldPos);
    vec3  dPosY      = dFdy(fsIn.worldPos);
    float distMeters = length(fsIn.worldPos - envCameraPosition());

    vec4  hm    = textureLod(uHorizonMacro, fsIn.uv, 0.0);
    float ny    = sqrt(max(1.0 - hm.g * hm.g - hm.b * hm.b, 0.01));
    vec3  N     = normalize(vec3(hm.g, ny, hm.b));
    int   biome = clamp(int(round(hm.a)), 0, 7);

    vec3  absPos = fsIn.worldPos + vec3(float(uEnv.originChunk.x & 63) * CHUNK_SIZE_METERS, 0.0,
                                        float(uEnv.originChunk.y & 63) * CHUNK_SIZE_METERS);
    float macro  = TerrainMacroFbm(absPos.xz);
    float lush   = TerrainLushFactor(absPos.xz, RIVER_SDF_FAR);

    float localWet, localRain;
    EvaluateLocalWetness(uCloudWeatherMap, fsIn.worldPos.xz, localWet, localRain);

    vec3  albedo    = vec3(0.08, 0.12, 0.05);
    vec3  detailN   = N;
    float roughness = 0.88;
    float ao        = 1.0;
    float wetness   = smoothstep(0.0, 0.45, clamp(localWet, 0.0, 1.0));

    if (uUseTerrainTextures) {
        PbrSample ground = SampleBiomeGroundPbr(uTerrainMaterialArray, biome, absPos.xz, dPosX.xz, dPosY.xz,
                                                N, uTerrainTileScale, distMeters, uTerrainNormalStrength,
                                                macro, lush);

        // Variation macro monde identique à terrain_pbr.glsl
        float macroBig   = PbrValueNoise(absPos.xz * 0.0045 + vec2(5.1, -11.7));
        float macroMid   = PbrValueNoise(absPos.xz * 0.015  + vec2(-17.3, 23.9));
        float macroMix   = macroBig * 0.62 + macroMid * 0.38;
        vec3  macroTint  = mix(vec3(0.84, 0.88, 0.86), vec3(1.14, 1.10, 0.96), macroMix);
        ground.albedo   *= mix(vec3(1.0), macroTint, 0.85);

        // Micro-ondulation de normale sur les collines lointaines
        if (N.y > 0.72) {
            float mgx = PbrValueNoise(absPos.xz * 0.025 + vec2(0.5, 0.0)) - PbrValueNoise(absPos.xz * 0.025 - vec2(0.5, 0.0));
            float mgz = PbrValueNoise(absPos.xz * 0.025 + vec2(0.0, 0.5)) - PbrValueNoise(absPos.xz * 0.025 - vec2(0.0, 0.5));
            float hillW = smoothstep(0.72, 0.95, N.y) * uTerrainNormalStrength;
            ground.worldNormal = normalize(ground.worldNormal - vec3(mgx, 0.0, mgz) * (0.45 * hillW));
        }

        // Pentes intermédiaires (MAT_ROCKY_SOIL)
        float slope    = 1.0 - N.y;
        float soilMask = smoothstep(0.14, 0.30, slope);
        if (soilMask > 0.02 && biome != BIOME_HIGH_MOUNTAIN) {
            PbrSample rSoil = SamplePlanarPbr(uTerrainMaterialArray, MAT_ROCKY_SOIL, absPos.xz, dPosX.xz, dPosY.xz,
                                              N, uTerrainTileScale * 1.15, distMeters, uTerrainNormalStrength);
            ground = BlendPbrHeight(ground, rSoil, soilMask, uTerrainHeightBlend);
        }

        // Falaises & fortes pentes (MAT_ROCK_CLIFF triplanaire)
        float cliffMask = smoothstep(0.24, 0.45, slope);
        if (cliffMask > 0.02) {
            PbrSample cliff = SampleTriplanarPbr(uTerrainMaterialArray, MAT_ROCK_CLIFF, absPos, dPosX, dPosY,
                                                 N, uTerrainTileScale * 1.35, distMeters, uTerrainNormalStrength);
            cliff.albedo *= mix(vec3(0.84, 0.85, 0.88), vec3(1.12, 1.05, 0.96), macro);
            ground = BlendPbrHeight(ground, cliff, cliffMask, uTerrainHeightBlend);
        }

        // Pluie / porosité
        float rockWeight = max(cliffMask, biome == BIOME_HIGH_MOUNTAIN ? 0.55 : 0.0);
        float porosity   = mix(BiomePorosity(biome), 0.25, rockWeight);
        float soak       = wetness * porosity;
        vec3  sat        = max(mix(vec3(TerrainLuminance(ground.albedo)), ground.albedo, 1.0 + 0.35 * soak), vec3(0.0));
        ground.albedo    = sat * mix(1.0, 0.50, soak);
        ground.roughness = mix(ground.roughness, mix(0.10, 0.38, porosity), wetness);

        // Poussière
        float dust = DustCoverage(N.y) * (1.0 - wetness * 0.65);
        ground.albedo    = mix(ground.albedo, kDustAlbedo, dust);
        ground.roughness = mix(ground.roughness, kDustRoughness, dust);

        // Neige PBR texturée
        float snowMask = SnowCoverage(fsIn.worldPos.y, N.y);
        if (snowMask > 0.01) {
            PbrSample snowPbr = SamplePlanarPbr(uTerrainMaterialArray, MAT_SNOW, absPos.xz, dPosX.xz, dPosY.xz,
                                                N, uTerrainTileScale * 1.1, distMeters, uTerrainNormalStrength * 0.55);
            snowPbr.albedo    = mix(snowPbr.albedo, kSnowAlbedo, 0.35);
            snowPbr.roughness = mix(snowPbr.roughness, kSnowRoughness, 0.45);
            ground = BlendPbrHeight(ground, snowPbr, snowMask, uTerrainHeightBlend * 0.9);
            wetness *= 1.0 - snowMask;
        }

        albedo    = ground.albedo;
        detailN   = normalize(ground.worldNormal);
        roughness = clamp(ground.roughness, 0.05, 1.0);
        ao        = clamp(ground.ao, 0.30, 1.0);
    } else {
        vec4 bg = BiomeGround(biome);
        albedo    = bg.rgb;
        roughness = bg.a;
        float snowMask = SnowCoverage(fsIn.worldPos.y, N.y);
        albedo    = mix(albedo, kSnowAlbedo, snowMask);
        roughness = mix(roughness, kSnowRoughness, snowMask);
        wetness  *= 1.0 - snowMask;
    }

    vec2 ndcCurr = fsIn.clipCurr.xy / fsIn.clipCurr.w;
    vec2 ndcPrev = fsIn.clipPrev.xy / fsIn.clipPrev.w;

    oAlbedo   = vec4(albedo, ao);
    oNormal   = vec4(detailN, 0.0);
    oMaterial = vec4(roughness, 0.0, wetness, float(biome) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}

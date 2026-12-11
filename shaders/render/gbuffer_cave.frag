#version 460 core
//  shaders/render/gbuffer_cave.frag                                    [DEV 2]
//  Matériau rocheux 3D triplanaire PBR pour les voûtes et cavernes -> G-Buffer.
//  * Utilise TEX_TerrainMaterialArray (rock_cliff / rocky_soil / snow) en projection
//    triplanaire sans étirement sur les parois, voûtes et plafonds.
//  * Repli procédural 3D propre si les textures ne sont pas chargées.
//  * gbuffer.normal.w transporte l'occlusion ciel (1 - skyVisibility) vers deferred_lighting.frag.
#include "common/global_ubo.glsl"
#include "render/terrain_pbr.glsl"

in VS_OUT {
    vec3  worldPos;
    vec3  normal;
    float skyVis;
    float wetness;
    vec4  clipCurr;
    vec4  clipPrev;
} fsIn;

layout(binding = TEX_TerrainMaterialArray) uniform sampler2DArray uTerrainMaterialArray;

uniform bool  uUseTerrainTextures;
uniform float uTerrainTileScale;
uniform float uTerrainNormalStrength;

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oMaterial;
layout(location = 3) out vec2 oVelocity;

float Hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

float Noise3(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float c00 = mix(Hash31(i + vec3(0, 0, 0)), Hash31(i + vec3(1, 0, 0)), u.x);
    float c10 = mix(Hash31(i + vec3(0, 1, 0)), Hash31(i + vec3(1, 1, 0)), u.x);
    float c01 = mix(Hash31(i + vec3(0, 0, 1)), Hash31(i + vec3(1, 0, 1)), u.x);
    float c11 = mix(Hash31(i + vec3(0, 1, 1)), Hash31(i + vec3(1, 1, 1)), u.x);
    return mix(mix(c00, c10, u.y), mix(c01, c11, u.y), u.z);
}

float FbmRock3(vec3 p) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < 2; ++i) {
        s += Noise3(p) * a;
        p *= 2.13;
        a *= 0.48;
    }
    return s;
}

void main() {
    vec3  dPosX      = dFdx(fsIn.worldPos);
    vec3  dPosY      = dFdy(fsIn.worldPos);
    vec3  N          = normalize(fsIn.normal);
    float skyVis     = clamp(fsIn.skyVis, 0.0, 1.0);
    float wet        = clamp(fsIn.wetness, 0.0, 1.0);
    float distMeters = length(fsIn.worldPos - envCameraPosition());

    // Coordonnée monde stable modulo 64 chunks (évite le saut visuel au recalage d'origine)
    vec3 absPos = fsIn.worldPos + vec3(float(uEnv.originChunk.x & 63) * CHUNK_SIZE_METERS, 0.0,
                                       float(uEnv.originChunk.y & 63) * CHUNK_SIZE_METERS);
    float macroTex = FbmRock3(absPos * 0.075);

    vec3  albedo    = vec3(0.16);
    vec3  detailN   = N;
    float roughness = 0.85;
    float texAo     = 1.0;

    if (uUseTerrainTextures) {
        PbrSample rock      = SampleTriplanarPbr(uTerrainMaterialArray, MAT_ROCK_CLIFF, absPos, dPosX, dPosY, N,
                                                 uTerrainTileScale * 1.25, distMeters, uTerrainNormalStrength);
        float     soilBlend = smoothstep(0.32, 0.72, macroTex) * 0.45;
        if (soilBlend > 0.04) {
            PbrSample soil = SampleTriplanarPbr(uTerrainMaterialArray, MAT_ROCKY_SOIL, absPos, dPosX, dPosY, N,
                                                uTerrainTileScale * 1.15, distMeters, uTerrainNormalStrength * 0.8);
            rock = BlendPbrHeight(rock, soil, soilBlend, 0.28);
        }

        // Parois rocheuses un peu plus sombres en profondeur, accordées aux falaises près des portails
        float depthDark = mix(0.78, 1.0, smoothstep(0.05, 0.85, skyVis));
        albedo    = rock.albedo * depthDark;
        detailN   = rock.worldNormal;
        roughness = rock.roughness;
        texAo     = rock.ao;

        // Neige uniquement à l'extérieur (jamais sous la voûte ni au plafond)
        float snow = SnowCoverage(fsIn.worldPos.y, N.y) * smoothstep(0.88, 0.98, skyVis);
        if (snow > 0.01) {
            PbrSample snowPbr = SamplePlanarPbr(uTerrainMaterialArray, MAT_SNOW, absPos.xz, dPosX.xz, dPosY.xz, N,
                                                uTerrainTileScale, distMeters, uTerrainNormalStrength * 0.5);
            albedo    = mix(albedo, mix(snowPbr.albedo, kSnowAlbedo, 0.35), snow);
            detailN   = normalize(mix(detailN, snowPbr.worldNormal, snow));
            roughness = mix(roughness, kSnowRoughness, snow);
            wet      *= 1.0 - snow;
        }
    } else {
        float microTex  = FbmRock3(absPos * 0.45);
        vec3  caveRock  = mix(vec3(0.11, 0.105, 0.10), vec3(0.19, 0.18, 0.17), macroTex);
        albedo          = caveRock * mix(0.75, 1.12, microTex);
        roughness       = mix(0.78, 0.92, microTex);
        texAo           = mix(0.75, 1.0, microTex);

        float snow = SnowCoverage(fsIn.worldPos.y, N.y) * smoothstep(0.88, 0.98, skyVis);
        albedo     = mix(albedo, kSnowAlbedo, snow);
        roughness  = mix(roughness, kSnowRoughness, snow);
        wet       *= 1.0 - snow;
    }

    // Humidité sur les parois proches du cours d'eau
    float porous = 0.28;
    albedo    = albedo * mix(1.0, 0.52, wet * porous);
    roughness = mix(roughness, 0.22, wet);

    float ao = mix(0.65, 1.0, skyVis) * texAo;

    vec2 ndcCurr = fsIn.clipCurr.xy / fsIn.clipCurr.w;
    vec2 ndcPrev = fsIn.clipPrev.xy / fsIn.clipPrev.w;

    oAlbedo   = vec4(albedo, ao);
    oNormal   = vec4(normalize(detailN), clamp(1.0 - skyVis, 0.0, 1.0));
    oMaterial = vec4(roughness, 0.0, wet, float(BIOME_HIGH_MOUNTAIN) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}

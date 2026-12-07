#version 460 core
//  shaders/render/gbuffer_cave.frag                                    [DEV 2]
//  Matériau rocheux 3D / triplanar pour les voûtes et cavernes -> G-Buffer.
//  * Aucune projection UV 2D : bruit 3D + strates horizontales sans étirement sur parois / plafonds.
//  * Dessus extérieur de voûte raccordé à l'éboulis / herbe / neige ; intérieur rocheux humide et sombre.
//  * gbuffer.normal.w transporte l'occlusion ciel (1 - skyVisibility) vers deferred_lighting.frag.
#include "common/global_ubo.glsl"
#include "render/material_params.glsl"

in VS_OUT {
    vec3  worldPos;
    vec3  normal;
    float skyVis;
    float wetness;
    vec4  clipCurr;
    vec4  clipPrev;
} fsIn;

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
    for (int i = 0; i < 3; ++i) {
        s += Noise3(p) * a;
        p *= 2.13;
        a *= 0.48;
    }
    return s;
}

void main() {
    vec3 N       = normalize(fsIn.normal);
    float skyVis = clamp(fsIn.skyVis, 0.0, 1.0);
    float wet    = clamp(fsIn.wetness, 0.0, 1.0);

    // Coordonnée monde stable modulo 64 chunks (évite le saut visuel au recalage d'origine)
    vec3 pNoise = fsIn.worldPos + vec3(float(uEnv.originChunk.x & 63) * CHUNK_SIZE_METERS, 0.0,
                                       float(uEnv.originChunk.y & 63) * CHUNK_SIZE_METERS);

    float macroTex = FbmRock3(pNoise * 0.075);
    float microTex = FbmRock3(pNoise * 0.45);
    float strata   = 0.90 + 0.10 * sin(fsIn.worldPos.y * 0.72 + macroTex * 3.0);

    // Roche granit/calcaire : accordée aux falaises du terrain près des portails, sombre en profondeur
    vec3 caveRock   = mix(vec3(0.11, 0.105, 0.10), vec3(0.19, 0.18, 0.17), macroTex);
    vec3 portalRock = vec3(0.20, 0.19, 0.18) * (0.90 + 0.10 * sin(fsIn.worldPos.y * 0.70));
    vec3 rockAlbedo = mix(caveRock * mix(0.75, 1.12, microTex) * strata, portalRock,
                          smoothstep(0.55, 0.95, skyVis) * 0.55);
    float roughness = mix(0.78, 0.92, microTex);

    // Raccord herbe / neige uniquement à ciel pleinement ouvert (jamais à l'intérieur des tunnels)
    float topBlend   = smoothstep(0.70, 0.92, N.y) * smoothstep(0.88, 0.98, skyVis);
    vec3  grassTint  = mix(vec3(0.10, 0.18, 0.05), vec3(0.28, 0.27, 0.25), smoothstep(0.22, 0.42, 1.0 - N.y));
    vec3  albedo     = mix(rockAlbedo, grassTint, topBlend * 0.55);

    // Humidité sur les parois proches du cours d'eau
    float porous = 0.28;
    albedo    = albedo * mix(1.0, 0.52, wet * porous);
    roughness = mix(roughness, 0.22, wet);

    // Neige uniquement à l'extérieur (jamais sous la voûte ni au plafond)
    float snow = SnowCoverage(fsIn.worldPos.y, N.y) * smoothstep(0.88, 0.98, skyVis);
    albedo     = mix(albedo, kSnowAlbedo, snow);
    roughness  = mix(roughness, kSnowRoughness, snow);
    wet       *= 1.0 - snow;

    float ao = mix(0.22, 1.0, skyVis) * mix(0.75, 1.0, microTex);

    vec2 ndcCurr = fsIn.clipCurr.xy / fsIn.clipCurr.w;
    vec2 ndcPrev = fsIn.clipPrev.xy / fsIn.clipPrev.w;

    oAlbedo   = vec4(albedo, ao);
    oNormal   = vec4(N, clamp(1.0 - skyVis, 0.0, 1.0));
    oMaterial = vec4(roughness, 0.0, wet, float(BIOME_HIGH_MOUNTAIN) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}

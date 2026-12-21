#version 460 core
// =============================================================================
//  shaders/render/gbuffer_foliage_rock.frag                           [DEV 2]
//  Variante opaque Early-Z pour les rochers (bucket 5) : zéro discard afin
//  d'activer early_fragment_tests côté matériel.
// =============================================================================
layout(early_fragment_tests) in;

#include "common/global_ubo.glsl"
#include "render/material_params.glsl"

layout(binding = TEX_CloudWeatherMap)    uniform sampler2D uCloudWeatherMap;
layout(binding = TEX_FoliageAlbedoAtlas) uniform sampler2D uFoliageAlbedoAtlas;

in VS_OUT {
    vec3       normal;
    vec2       uv;
    vec3       vertexColor;
    float      ao;
    float      leafMask;
    float      worldY;
    vec2       worldXZ;
    float      distCam;
    vec4       clipCurr;
    vec4       clipPrev;
    flat int   archetype;
    flat int   variant;
    flat float variation;
    flat vec2  impCell0;
    flat vec2  impCell1;
    flat vec2  impCell2;
    flat vec3  impWeights;
    flat float impYaw;
    flat float impDistCam;
} fsIn;

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oMaterial;
layout(location = 3) out vec2 oVelocity;

void main() {
    vec3 texRgb = texture(uFoliageAlbedoAtlas, fsIn.uv).rgb;
    vec3 albedo = fsIn.vertexColor * texRgb;

    vec3 geomN = normalize(fsIn.normal);
    if (!gl_FrontFacing) {
        geomN = -geomN;
    }

    // Variation organique par instance (chaleur / luminosité)
    vec3 varTint = mix(vec3(0.88, 0.92, 0.86), vec3(1.14, 1.08, 0.94), fsIn.variation);
    albedo *= varTint;

    float roughness = 0.82;
    vec3  N         = geomN;

    // Pluie : roche poreuse sombre et brillante
    float localWet, localRain;
    EvaluateLocalWetness(uCloudWeatherMap, fsIn.worldXZ, localWet, localRain);
    float wet = smoothstep(0.0, 0.45, clamp(localWet, 0.0, 1.0));
    albedo   *= mix(1.0, 0.52, wet * 0.28);
    roughness = mix(roughness, 0.18, wet);

    // Poussière (tempête de sable)
    float dust = DustCoverage(geomN.y) * 0.75 * (1.0 - wet * 0.5);
    albedo    = mix(albedo, kDustAlbedo, dust);
    roughness = mix(roughness, kDustRoughness, dust);

    // Neige : accumulation sur les surfaces tournées vers le ciel
    float snow = SnowCoverage(fsIn.worldY, geomN.y);
    albedo    = mix(albedo, kSnowAlbedo, snow);
    roughness = mix(roughness, kSnowRoughness, snow);
    wet      *= 1.0 - snow;

    vec2 ndcCurr = fsIn.clipCurr.xy / fsIn.clipCurr.w;
    vec2 ndcPrev = fsIn.clipPrev.xy / fsIn.clipPrev.w;

    oAlbedo   = vec4(albedo, clamp(fsIn.ao, 0.25, 1.0));
    oNormal   = vec4(N, 0.0);
    oMaterial = vec4(roughness, 0.0, wet, float(16 + FOLIAGE_ROCK) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}

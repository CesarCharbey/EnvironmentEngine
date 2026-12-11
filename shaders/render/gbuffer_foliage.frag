#version 460 core
// =============================================================================
//  shaders/render/gbuffer_foliage.frag                                [DEV 2]
//  Matériau G-Buffer de la végétation :
//    * Supporte couleur vertex (écorce vs feuillage), atlas TEX_FoliageAlbedoAtlas,
//      et palettes biomiques par archétype / variante
//    * Préserve l'AO interne des houppiers, la pluie (cuticule cireuse), la
//      poussière (tempête de sable) et la neige posée vers +Y.
// =============================================================================
#include "common/global_ubo.glsl"
#include "render/material_params.glsl"

layout(binding = TEX_CloudWeatherMap)    uniform sampler2D uCloudWeatherMap;
layout(binding = TEX_FoliageAlbedoAtlas) uniform sampler2D uFoliageAlbedoAtlas;

uniform uvec4 uArchetypeFromAsset;

in VS_OUT {
    vec3       normal;
    vec2       uv;
    vec3       vertexColor;
    float      ao;
    float      leafMask;
    float      worldY;
    vec2       worldXZ;
    vec4       clipCurr;
    vec4       clipPrev;
    flat int   archetype;
    flat int   variant;
    flat float variation;
} fsIn;

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oMaterial;
layout(location = 3) out vec2 oVelocity;

vec3 BiomeFoliageTint(int archetype, int variant) {
    if (archetype == FOLIAGE_TREE) {
        if (variant == 0) return vec3(0.040, 0.115, 0.048);  // conifère profond
        if (variant == 2) return vec3(0.055, 0.185, 0.045);  // jungle émeraude
        if (variant == 3) return vec3(0.085, 0.140, 0.042);  // cyprès / saule marais
        return vec3(0.070, 0.165, 0.038);                    // feuillu tempéré
    }
    if (archetype == FOLIAGE_SHRUB) {
        if (variant == 1) return vec3(0.145, 0.155, 0.065);  // broussaille aride
        if (variant == 2) return vec3(0.055, 0.155, 0.048);  // buisson humide
        return vec3(0.085, 0.175, 0.048);
    }
    // Herbe
    if (variant == 1) return vec3(0.195, 0.180, 0.075);      // touffe sèche / dune
    if (variant == 2) return vec3(0.095, 0.175, 0.055);      // roseaux / herbe humide
    return vec3(0.145, 0.185, 0.055);                        // herbe verte harmonisee au sol PBR
}

void main() {
    vec4 texSample = texture(uFoliageAlbedoAtlas, fsIn.uv);
    vec3 albedo    = fsIn.vertexColor * texSample.rgb;

    bool customAsset = (uArchetypeFromAsset[clamp(fsIn.archetype, 0, 3)] != 0u);
    if (!customAsset && fsIn.leafMask > 0.5) {
        albedo *= BiomeFoliageTint(fsIn.archetype, fsIn.variant);
    }

    // Variation organique par instance (chaleur / luminosité)
    vec3 varTint = mix(vec3(0.86, 0.90, 0.84), vec3(1.16, 1.10, 0.92), fsIn.variation);
    albedo *= varTint;

    float roughness = (fsIn.archetype == FOLIAGE_ROCK) ? 0.82 : (fsIn.leafMask > 0.5 ? 0.86 : 0.93);
    float bendUp    = (fsIn.archetype == FOLIAGE_GRASS) ? 0.78 : (fsIn.leafMask * 0.50);  // herbe alignee au sol ; houppier adouci

    vec3 geomN = normalize(fsIn.normal);
    if (!gl_FrontFacing) geomN = -geomN;
    vec3 N = normalize(mix(geomN, vec3(0.0, 1.0, 0.0), bendUp));

    // Pluie : feuilles cireuses brillantes vs écorce / rocher poreux
    float localWet, localRain;
    EvaluateLocalWetness(uCloudWeatherMap, fsIn.worldXZ, localWet, localRain);
    float wet      = smoothstep(0.0, 0.45, clamp(localWet, 0.0, 1.0));
    float porosity = (fsIn.archetype == FOLIAGE_ROCK || fsIn.leafMask < 0.5) ? 0.28 : 0.14;
    albedo   *= mix(1.0, 0.52, wet * porosity);
    roughness = mix(roughness, (fsIn.archetype == FOLIAGE_ROCK || fsIn.leafMask < 0.5) ? 0.18 : 0.34, wet);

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
    oMaterial = vec4(roughness, 0.0, wet, float(16 + fsIn.archetype) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}

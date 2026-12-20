#version 460 core
// =============================================================================
//  shaders/render/gbuffer_grass_ring.frag                             [DEV 2]
//  Fragment shader herbe dynamique :
//    * early_fragment_tests actif (zéro discard, zéro fetch alpha)
//    * Miroir EXACT de TerrainLushFactor() pour fondre la racine dans le sol
//    * Normale inclinée vers +Y (0.90), rugosité 0.78, météo identique au feuillage
// =============================================================================
layout(early_fragment_tests) in;

#include "common/global_ubo.glsl"
#include "render/material_params.glsl"

layout(binding = TEX_CloudWeatherMap) uniform sampler2D uCloudWeatherMap;

in VS_OUT {
    vec3       normal;
    float      h01;
    float      bladeU;
    float      partType;
    float      bladeTone;
    float      ao;
    float      worldY;
    vec2       worldXZ;
    float      distCam;
    float      fadeFactor;
    vec4       clipCurr;
    vec4       clipPrev;
    flat int   variant;
    flat int   biome;
    flat float variation;
    flat float lush;
    flat vec3  macroMul;
} fsIn;

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oMaterial;
layout(location = 3) out vec2 oVelocity;

void main() {
    float lush     = fsIn.lush;
    vec3  macroMul = fsIn.macroMul;

    // Palettes alignées sur la vraie teinte de sol PBR par biome
    vec3 safariRoot = vec3(0.118, 0.110, 0.044);
    vec3 safariTip  = vec3(0.228, 0.200, 0.074);
    vec3 lushRoot   = vec3(0.056, 0.114, 0.032);
    vec3 lushTip    = vec3(0.118, 0.226, 0.050);

    vec3 rootCol = mix(safariRoot, lushRoot, lush);
    vec3 tipCol  = mix(safariTip,  lushTip,  lush);

    if (fsIn.biome == BIOME_FOREST || fsIn.biome == BIOME_JUNGLE) {
        rootCol = mix(vec3(0.046, 0.068, 0.024), vec3(0.034, 0.082, 0.026), lush);
        tipCol  = mix(vec3(0.092, 0.132, 0.040), vec3(0.076, 0.158, 0.044), lush);
    } else if (fsIn.biome == BIOME_SWAMP || fsIn.variant == 2) {
        rootCol = vec3(0.046, 0.072, 0.026);
        tipCol  = vec3(0.098, 0.152, 0.044);
    } else if (fsIn.biome == BIOME_HIGH_MOUNTAIN || fsIn.variant == 1) {
        rootCol = mix(vec3(0.125, 0.112, 0.054), rootCol, lush * 0.35);
        tipCol  = mix(vec3(0.235, 0.198, 0.088), tipCol,  lush * 0.35);
    }

    rootCol *= macroMul;
    tipCol  *= macroMul;

    vec3 albedo  = mix(rootCol, tipCol, smoothstep(0.0, 0.92, fsIn.h01));
    vec3 varTint = mix(vec3(0.90, 0.93, 0.87), vec3(1.10, 1.06, 0.94), fsIn.variation);
    albedo      *= varTint * fsIn.bladeTone;

    // Détail botanique par partie (0.5=trèfle, 1.0=brin, 2.0=épi doré, 3.0=pétale fleur)
    float roughness = mix(0.56, 0.94, smoothstep(14.0, 68.0, fsIn.distCam));
    if (fsIn.partType >= 2.5) {
        // Pétales de fleurs sauvages européennes (pâquerette crème, bouton d'or, bleuet/lavande)
        vec3 flowerCol = (fsIn.variation < 0.45) ? vec3(0.76, 0.74, 0.65)
                       : ((fsIn.variation < 0.78) ? vec3(0.72, 0.56, 0.10) : vec3(0.36, 0.38, 0.68));
        float fFade = 1.0 - smoothstep(18.0, 32.0, fsIn.distCam);
        albedo      = mix(albedo, flowerCol * macroMul, fFade);
        roughness   = mix(roughness, 0.72, fFade);
    } else if (fsIn.partType >= 1.5) {
        // Panicules / épis dorés d'avoine sauvage
        vec3 seedCol = mix(vec3(0.36, 0.29, 0.12), vec3(0.46, 0.38, 0.16), fsIn.h01)
                     * mix(vec3(1.06, 1.00, 0.88), vec3(0.88, 0.98, 0.78), lush) * macroMul;
        albedo    = mix(albedo, seedCol, 0.85);
        roughness = mix(roughness, 0.78, 0.75);
    } else if (fsIn.partType < 0.75) {
        // Feuilles larges de trèfle / plante de sous-bois : vert émeraude profond + nervure centrale
        float midVein = 1.0 - smoothstep(0.0, 0.18, abs(fsIn.bladeU - 0.5));
        albedo *= mix(vec3(0.74, 0.92, 0.68), vec3(0.92, 1.08, 0.80), midVein * 0.55);
        roughness = mix(0.50, 0.88, smoothstep(12.0, 50.0, fsIn.distCam));
    } else {
        // Brins d'herbe : nervures longitudinales parallèles + pointe légèrement dorée par le soleil
        float ribShade = 0.90 + 0.14 * sin(fsIn.bladeU * 3.14159265) + 0.04 * sin(fsIn.bladeU * 18.85);
        albedo *= ribShade;
        albedo = mix(albedo, albedo * vec3(1.16, 1.12, 0.84), smoothstep(0.72, 1.0, fsIn.h01) * 0.45);
    }

    // Raccord couleur doux vers la teinte exacte du sol à la bordure de l'anneau
    float groundBlend = clamp(smoothstep(38.0, 145.0, fsIn.distCam) * 0.70 + (1.0 - fsIn.fadeFactor) * 0.45, 0.0, 0.88);
    vec3  groundMatch = mix(rootCol, tipCol, 0.36);
    albedo            = mix(albedo, groundMatch, groundBlend);
    float finalAo     = mix(clamp(fsIn.ao, 0.48, 1.0), 0.90, groundBlend * 0.80);

    // Normale vers +Y SANS inversion backface (supprime les triangles noirs sur l'envers des brins)
    vec3 geomN = normalize(fsIn.normal);
    geomN.y    = max(abs(geomN.y), 0.45);
    geomN      = normalize(geomN);
    vec3 curve = vec3((fsIn.bladeU - 0.5) * 0.32, 0.0, 0.0);
    vec3 N     = normalize(mix(normalize(geomN + curve), vec3(0.0, 1.0, 0.0), 0.78));

    // Pluie : cuticule légèrement brillante
    float localWet, localRain;
    EvaluateLocalWetness(uCloudWeatherMap, fsIn.worldXZ, localWet, localRain);
    float wet = smoothstep(0.0, 0.45, clamp(localWet, 0.0, 1.0));
    albedo   *= mix(1.0, 0.56, wet * 0.14);
    roughness = mix(roughness, 0.34, wet);

    // Poussière (tempête de sable)
    float dust = DustCoverage(geomN.y) * 0.75 * (1.0 - wet * 0.5);
    albedo    = mix(albedo, kDustAlbedo, dust);
    roughness = mix(roughness, kDustRoughness, dust);

    // Neige : accumulation vers +Y
    float snow = SnowCoverage(fsIn.worldY, geomN.y);
    albedo    = mix(albedo, kSnowAlbedo, snow);
    roughness = mix(roughness, kSnowRoughness, snow);
    wet      *= 1.0 - snow;

    vec2 ndcCurr = fsIn.clipCurr.xy / fsIn.clipCurr.w;
    vec2 ndcPrev = fsIn.clipPrev.xy / fsIn.clipPrev.w;

    oAlbedo   = vec4(albedo, finalAo);
    oNormal   = vec4(N, 0.0);
    oMaterial = vec4(roughness, 0.0, wet, float(16 + FOLIAGE_GRASS) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}

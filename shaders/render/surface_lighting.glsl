//  shaders/render/surface_lighting.glsl                                [DEV 2]
//  Éclairage d'une surface opaque ou de l'eau, partagé par la résolution différée
//  (deferred_lighting.frag) et le rendu de l'eau (water_surface.frag) : même BRDF, mêmes ombres
//  (relief, contact, cône VXGI, nuages), même ambiant (IBL split-sum / VXGI) et même brouillard.
//  Les uniforms sont renseignés côté C++ par SetSurfaceLightingUniforms (LightingShared.hpp).
//
//  Le shader qui inclut ce fichier doit avoir inclus "common/global_ubo.glsl",
//  "render/atmo_common.glsl", "render/sky_lighting.glsl" et "render/voxel_common.glsl".
#ifndef ENV_SURFACE_LIGHTING_GLSL
#define ENV_SURFACE_LIGHTING_GLSL

#include "render/color_utils.glsl"

layout(binding = TEX_GBufferDepth)      uniform sampler2D   uGDepth;     // DEPTH32F reverse-Z
layout(binding = TEX_IblIrradiance)     uniform samplerCube uIblIrradiance;   // convention : radiance diffuse (E / π)
layout(binding = TEX_IblPrefiltered)    uniform samplerCube uIblPrefiltered;  // mip = rugosité perceptuelle
layout(binding = TEX_IblBrdfLut)        uniform sampler2D   uIblBrdfLut;      // (NoV, rugosité) -> (scale, bias)
layout(binding = TEX_CloudShadow)          uniform sampler2D   uCloudShadow;     // transmittance des nuages
layout(binding = TEX_HeightNormal)         uniform sampler2D   uFocusHeight;     // world.focus.heightNormal (R = hauteur)
layout(binding = TEX_TerrainMaterialArray) uniform sampler2D   uTerrainShadowMap; // ombre macro relief (R=shadowY, G=occDist)
layout(binding = TEX_BlueNoise)            uniform sampler2DArrayShadow uCsmShadowMap; // CSM 2048x2048x3
layout(binding = TEX_FoliageAlbedoAtlas)   uniform sampler2D   uSsgiTex;          // SSILVB champ proche (rgb=bounce, a=vis)
layout(binding = TEX_GodRays)              uniform sampler2D   uVxgiFullTex;      // VXGI demi-res upsamplé bilatéral (rgb=rad, a=vis)

layout(std140, binding = UBO_PostParams) uniform SurfaceLightingBlock {
    ivec4 flags0;
    ivec4 flags1;
    ivec4 flags2;
    vec4  scales;
    vec4  shadowParams;
    vec4  focusChunkOrigin;
    vec4  cloudShadow0;
    vec4  cloudShadow1;
    vec4  lightning0;
    vec4  lightning1;
    vec4  terrainShadow0;
    vec4  terrainShadow1;
    mat4  csmViewProj[3];
    vec4  csmSplits;
    vec4  csmTexelSizes;
    vec4  csmLightDir;
    vec4  ssgiParams;
} uLight;

#define uGBufferAvailable     (uLight.flags0.x != 0)
#define uIblAvailable         (uLight.flags0.y != 0)
#define uCloudShadowAvailable (uLight.flags0.z != 0)
#define uSpecularOcclusion    (uLight.flags0.w != 0)
#define uVoxelAvailable       (uLight.flags1.x != 0)
#define uVoxelShadows         (uLight.flags1.y != 0)
#define uVoxelGI              (uLight.flags1.z != 0)
#define uTerrainShadows       (uLight.flags1.w != 0)
#define uContactShadows       (uLight.flags2.x != 0)
#define uFocusAvailable       (uLight.flags2.y != 0)
#define uFogShadows           (uLight.flags2.z != 0)
#define uSunScale             (uLight.scales.x)
#define uMoonScale            (uLight.scales.y)
#define uIblScale             (uLight.scales.z)
#define uGiIntensity          (uLight.scales.w)
#define uVoxelShadowSoftness  (uLight.shadowParams.x)
#define uShadowPenumbra       (uLight.shadowParams.y)
#define uFogHeightFalloff     (uLight.shadowParams.z)
#define uGodRayDistance       (uLight.shadowParams.w)
#define uFocusChunkOrigin     (uLight.focusChunkOrigin.xyz)
#define uCloudShadowOrigin    (uLight.cloudShadow0.xy)
#define uCloudLayerAltitude   (uLight.cloudShadow0.z)
#define uCloudShadowExtent    (uLight.cloudShadow0.w)
#define uCloudShadowLight     (uLight.cloudShadow1.xyz)
#define uSurfLightningStart     (uLight.lightning0.xyz)
#define uSurfLightningIntensity (uLight.lightning0.w)
#define uSurfLightningEnd       (uLight.lightning1.xyz)
#define uSurfLightningHasBolt   (uLight.lightning1.w > 0.5)
#define uTerrainShadowOrigin    (uLight.terrainShadow0.xy)
#define uTerrainShadowExtent    (uLight.terrainShadow0.z)
#define uTerrainShadowTexel     (uLight.terrainShadow0.w)
#define uTerrainShadowLight     (uLight.terrainShadow1.xyz)
#define uTerrainShadowAvailable (uLight.terrainShadow1.w > 0.5)
#define uCsmAvailable           (uLight.csmSplits.w > 0.5 && uLight.csmLightDir.w > 0.5)
#define uCsmSoftness            (uLight.csmTexelSizes.w)
#define uCsmLightDir            (uLight.csmLightDir.xyz)
#define uSsgiAvailable          (uLight.ssgiParams.x > 0.5)
#define uSsgiAoStrength         (uLight.ssgiParams.y)
#define uSsgiBounceScale        (uLight.ssgiParams.z)
#define uSsgiMaxDist            (uLight.ssgiParams.w)

const float kHalfMax = 65000.0;  // borne du RGBA16F de scene.color

// =============================================================================
// Utilitaires
// =============================================================================

// Angle (rad) entre deux directions unitaires, précis pour les petits angles (disques des astres).
float AngleBetween(vec3 a, vec3 b) { return 2.0 * asin(clamp(length(a - b) * 0.5, 0.0, 1.0)); }

// Taille angulaire d'un pixel (rad) : sert d'anticrénelage aux bords des disques, sans dérivées.
float PixelAngle() { return 2.0 * uEnv.cameraParams.z * uEnv.viewportSize.w; }


// =============================================================================
// BRDF
// =============================================================================
float D_GGX(float NoH, float a) {
    float a2 = a * a;
    float f = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / (PI * f * f);
}

float V_SmithGGXCorrelated(float NoV, float NoL, float a) {
    float a2 = a * a;
    float gv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    float gl = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

vec3 F_Schlick(vec3 f0, float VoH) {
    float f = pow(1.0 - VoH, 5.0);
    return f0 + (vec3(1.0) - f0) * f;
}

// Approximation analytique de la LUT split-sum (Karis 2014, mobile) : utilisée sans IBL.
vec2 EnvBrdfApprox(float NoV, float roughness) {
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}

struct Surface {
    vec3  albedo;
    vec3  diffuseColor;
    vec3  f0;
    float roughness;  // perceptuelle
    float alpha;      // roughness²
    float metal;
    float ao;
    vec3  N;
};

// Luminance réfléchie (cd/m²) pour un astre d'éclairement E (lux) dans la direction L.
vec3 DirectLight(Surface s, vec3 V, vec3 L, vec3 E) {
    float NoL = dot(s.N, L);
    if (NoL <= 0.0) return vec3(0.0);
    vec3  H   = normalize(V + L);
    float NoV = max(dot(s.N, V), 1e-4);
    float NoH = clamp(dot(s.N, H), 0.0, 1.0);
    float VoH = clamp(dot(V, H), 0.0, 1.0);

    vec3 F = F_Schlick(s.f0, VoH);
    vec3 specular = D_GGX(NoH, s.alpha) * V_SmithGGXCorrelated(NoV, NoL, s.alpha) * F;
    vec3 diffuse  = (vec3(1.0) - F) * s.diffuseColor / PI;
    float specTerm = smoothstep(0.0, 0.06, NoL);
    return (diffuse + specular * specTerm) * E * NoL;
}

// Éclairement (lux) et direction vers la source d'éclair (segment nuage-sol ou point intra-nuageux).
vec3 LightningIlluminanceAt(vec3 P, out vec3 outL) {
    outL = vec3(0.0, 1.0, 0.0);
    if (uSurfLightningIntensity <= 0.001) return vec3(0.0);

    vec3 Q = uSurfLightningStart;
    if (uSurfLightningHasBolt) {
        vec3  seg     = uSurfLightningEnd - uSurfLightningStart;
        float segLen2 = max(dot(seg, seg), 1e-4);
        float tSeg    = clamp(dot(P - uSurfLightningStart, seg) / segLen2, 0.0, 1.0) * 0.80;
        Q = uSurfLightningStart + seg * tSeg;
    }

    vec3  toQ   = Q - P;
    float d     = length(toQ);
    outL        = d > 1e-3 ? toQ / d : vec3(0.0, 1.0, 0.0);
    float range = uSurfLightningHasBolt ? 7500.0 : 9500.0;
    if (d >= range) return vec3(0.0);

    float ratio      = d / range;
    float win        = max(1.0 - ratio * ratio, 0.0);
    float atten      = (win * win) / (1.0 + (d / 1100.0) * (d / 1100.0));
    float skyLum     = Luminance(SkyAverage());
    float sunRef     = max(normalize(envSunDirection()).y, 0.0) * uEnv.sunDirIlluminance.w * uSunScale / PI;
    float refLum     = max(skyLum, max(0.18 * sunRef, 0.02));
    float nightBoost = mix(3.2, 1.0, smoothstep(0.05, 5.0, skyLum));
    float scale      = uSurfLightningHasBolt ? 4.2 : 1.6;
    return vec3(0.72, 0.84, 1.0) * (uSurfLightningIntensity * refLum * PI * scale * nightBoost * atten);
}

vec3 LightningDirect(Surface s, vec3 P, vec3 V) {
    if (uSurfLightningIntensity <= 0.001) return vec3(0.0);
    vec3 L;
    vec3 E = LightningIlluminanceAt(P, L);
    return DirectLight(s, V, L, E);
}

// Ombre des nuages (clouds.shadowMap, VolumetricGodRaysSystem / cloud_shadow.comp, mêmes formules) :
// projection le long de la lumière de l'astre pour lequel la carte a été calculée (uCloudShadowLight) sur
// le plan de la base des nuages, origine de la carte calée sur un texel et stockée avec elle (recalée
// ici sur l'origine de rendu courante). L'autre astre (la lune le jour, le soleil la nuit, négligeables
// alors) n'est pas ombré. Hors de la carte : 1 (la carte s'y fond déjà vers 1).
float CloudShadowSample(vec3 P, vec3 L, bool pcf) {
    if (!uCloudShadowAvailable) return 1.0;
    // Transmittance de repli hors carte : 1.0 par temps clair, 0.0 (ombre totale) à couverture 1.0.
    float fallback = 1.0 - smoothstep(0.35, 0.98, uEnv.weatherExtra.x);
    if (dot(L, uCloudShadowLight) < 0.99) return fallback;
    vec3  Lm = normalize(vec3(uCloudShadowLight.x, max(uCloudShadowLight.y, 0.22), uCloudShadowLight.z));
    vec2  xz = P.xz + Lm.xz * ((uCloudLayerAltitude - P.y) / Lm.y);
    vec2  uv = (xz - uCloudShadowOrigin) / uCloudShadowExtent + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return fallback;
    float edge = smoothstep(0.35, 0.5, max(abs(uv.x - 0.5), abs(uv.y - 0.5)));
    float s;
    if (pcf) {
        float pcfScale = mix(3.5, 1.25, smoothstep(0.05, 0.35, uCloudShadowLight.y));
        vec2  tex      = pcfScale / vec2(textureSize(uCloudShadow, 0));
        s = 0.25 * (textureLod(uCloudShadow, uv + vec2( 0.9,  0.4) * tex, 0.0).r
                  + textureLod(uCloudShadow, uv + vec2(-0.9, -0.4) * tex, 0.0).r
                  + textureLod(uCloudShadow, uv + vec2(-0.4,  0.9) * tex, 0.0).r
                  + textureLod(uCloudShadow, uv + vec2( 0.4, -0.9) * tex, 0.0).r);
    } else {
        s = textureLod(uCloudShadow, uv, 0.0).r;
    }
    return mix(s, fallback, edge);
}

float CloudShadow(vec3 P, vec3 L) { return CloudShadowSample(P, L, true); }

// =============================================================================
// Ombres portées : relief (heightfield du chunk focus) + contact (espace écran)
// =============================================================================
// Bruit par pixel stable (Jimenez 2014) : décale les pas de marche pour casser les bandes.
float InterleavedGradientNoise(vec2 pixel) {
    return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

// a) Ombre douce du relief : marche le long de L dans la carte de hauteur du chunk focus
//    (world.focus.heightNormal, R = hauteur absolue). À chaque pas, la "hauteur libre" du rayon
//    au-dessus du terrain divisée par la distance donne l'angle sous lequel le relief masque l'astre ;
//    un smoothstep sur ±uShadowPenumbra produit la pénombre. Hors du chunk : on ne sait pas -> éclairé.
float HeightfieldShadow(vec3 P, vec3 L, float noise) {
    if (!uFocusAvailable || !uTerrainShadows || L.y <= 0.0) return 1.0;
    const int   kSteps   = 20;
    const float kMaxDist = 400.0;   // m (diagonale d'un chunk ≈ 362 m)
    const float kBias    = 0.35;    // m : écart grille rendue / carte bilinéaire
    float vis = 1.0;
    for (int i = 0; i < kSteps; ++i) {
        float f  = (float(i) + noise) / float(kSteps);
        float t  = 1.0 + kMaxDist * f * f;                 // pas resserrés près du point (contact)
        vec3  p  = P + L * t;
        vec2  uv = (p.xz - uFocusChunkOrigin.xz) / CHUNK_SIZE_METERS;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
        float h  = textureLod(uFocusHeight, uv, 0.0).r;
        float clearance = (p.y + kBias - h) / t;           // tangente de l'angle libre
        vis = min(vis, smoothstep(-uShadowPenumbra, uShadowPenumbra, clearance));
        if (vis <= 0.001) break;
    }
    return vis;
}

// b) Ombre de contact : 8 pas courts en espace écran contre gbuffer.depth (petits reliefs, pied de la
//    végétation, objets non présents dans la carte de hauteur). Longueur et épaisseur croissent avec
//    la distance pour rester à l'échelle de quelques pixels.
float ContactShadow(vec3 P, vec3 N, vec3 L, float dist, float noise) {
    if (!uGBufferAvailable || !uContactShadows) return 1.0;
    if (uCsmAvailable && dist >= 60.0) return 1.0;
    float distFade = uCsmAvailable ? (1.0 - smoothstep(40.0, 60.0, dist)) : 1.0;
    const int kSteps = 8;
    float len       = uCsmAvailable ? clamp(dist * 0.015, 0.35, 3.5) : clamp(dist * 0.025, 0.4, 40.0);
    float thickness = uCsmAvailable ? clamp(dist * 0.008, 0.10, 1.0) : clamp(dist * 0.015, 0.20, 20.0);
    // Anti-acné : le maillage rendu (grille de 2 m) et la normale lisse de la carte de hauteur divergent
    // de quelques cm, et un pixel couvre plus de terrain avec la distance -> départ décalé le long de la
    // normale et seuil de détection proportionnels à la distance.
    float bias  = 0.05 + 0.004 * dist;
    vec3  start = P + N * bias;
    vec4  c0    = uEnv.viewProj * vec4(start, 1.0);
    if (c0.w <= 0.0) return 1.0;
    vec4  c1    = uEnv.viewProj * vec4(start + L * len, 1.0);
    float minVis = 1.0;
    for (int i = 0; i < kSteps; ++i) {
        float frac = (float(i) + 0.5 + 0.5 * noise) / float(kSteps);
        vec4  clip = mix(c0, c1, frac);
        if (clip.w <= 0.0) break;
        vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
        float sceneDepth = textureLod(uGDepth, uv, 0.0).r;
        if (envIsSky(sceneDepth)) continue;
        float diff = clip.w - envLinearDepth(sceneDepth);  // > 0 : la géométrie est devant le rayon
        if (diff > bias && diff < thickness) {
            vec2  edge     = min(uv, 1.0 - uv);                  // fondu près des bords de l'écran
            float edgeW    = smoothstep(0.0, 0.05, min(edge.x, edge.y));
            float thickW   = 1.0 - smoothstep(thickness * 0.5, thickness, diff);
            float stepFade = 1.0 - float(i) / float(kSteps);
            float occ      = edgeW * thickW * distFade * mix(0.45, 1.0, stepFade);
            minVis = min(minVis, 1.0 - occ);
            if (minVis <= 0.02) return 0.0;
        }
    }
    return minVis;
}

// worldPos : position reconstruite du G-Buffer ; normal : normale monde (décalages anti-acné).
float ComputeTerrainAndContactShadow(vec3 worldPos, vec3 normal, vec3 lightDir, vec2 screenUv) {
    float noise = InterleavedGradientNoise(screenUv * uEnv.viewportSize.xy);
    float s     = HeightfieldShadow(worldPos + normal * 0.15, lightDir, noise);
    if (s > 0.001) {
        float dist = length(envCameraPosition() - worldPos);
        s = min(s, ContactShadow(worldPos, normal, lightDir, dist, noise));
    }
    return s;
}

// Ombre macro du relief en espace monde (TerrainShadowSystem) :
// R = altitude d'ombre amont, G = distance horizontale à la crête occultante.
// Filtrage bilinéaire sur la visibilité (4 texelFetch) + pénombre angulaire physique.
float TerrainMacroShadow(vec3 P, vec3 L, float selfBias) {
    if (!uTerrainShadowAvailable || !uTerrainShadows || L.y <= -0.02) return 1.0;
    if (dot(L, uTerrainShadowLight) < 0.99) return 1.0;
    vec2 uv = (P.xz - uTerrainShadowOrigin) / uTerrainShadowExtent;
    if (any(lessThanEqual(uv, vec2(0.0))) || any(greaterThanEqual(uv, vec2(1.0)))) return 1.0;

    ivec2 sz    = textureSize(uTerrainShadowMap, 0);
    vec2  coord = uv * vec2(sz) - 0.5;
    ivec2 i0    = clamp(ivec2(floor(coord)), ivec2(0), sz - ivec2(1));
    ivec2 i1    = min(i0 + ivec2(1), sz - ivec2(1));
    vec2  f     = clamp(coord - vec2(i0), 0.0, 1.0);

    vec2 s00 = texelFetch(uTerrainShadowMap, ivec2(i0.x, i0.y), 0).rg;
    vec2 s10 = texelFetch(uTerrainShadowMap, ivec2(i1.x, i0.y), 0).rg;
    vec2 s01 = texelFetch(uTerrainShadowMap, ivec2(i0.x, i1.y), 0).rg;
    vec2 s11 = texelFetch(uTerrainShadowMap, ivec2(i1.x, i1.y), 0).rg;

    float tanPen = max(uShadowPenumbra, 0.012);
    float minPen = max(uTerrainShadowTexel * 0.45, 2.0);
    float py     = P.y + selfBias;

    float v00 = s00.x < -1500.0 ? 1.0 : smoothstep(s00.x - max(minPen, s00.y * tanPen), s00.x + max(minPen, s00.y * tanPen), py);
    float v10 = s10.x < -1500.0 ? 1.0 : smoothstep(s10.x - max(minPen, s10.y * tanPen), s10.x + max(minPen, s10.y * tanPen), py);
    float v01 = s01.x < -1500.0 ? 1.0 : smoothstep(s01.x - max(minPen, s01.y * tanPen), s01.x + max(minPen, s01.y * tanPen), py);
    float v11 = s11.x < -1500.0 ? 1.0 : smoothstep(s11.x - max(minPen, s11.y * tanPen), s11.x + max(minPen, s11.y * tanPen), py);

    float vis      = mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
    float edgeFade = smoothstep(0.0, 0.03, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
    return mix(1.0, vis, edgeFade);
}

// Disque de Vogel tourné + filtrage PCF matériel (GL_COMPARE_REF_TO_TEXTURE, 16 échantillons) sur une cascade CSM.
float SampleCsmCascade(int c, vec3 P, vec3 N, vec3 L, float noise) {
    float texelW   = max(uLight.csmTexelSizes[c], 0.02);
    float NoL      = clamp(dot(N, L), 0.0, 1.0);
    float nBias    = texelW * (1.2 + 2.4 * (1.0 - NoL)) * (0.65 + 0.35 * uCsmSoftness);
    vec4  clip     = uLight.csmViewProj[c] * vec4(P + N * nBias, 1.0);
    vec3  ndc      = clip.xyz / clip.w;
    vec2  uv       = ndc.xy * 0.5 + 0.5;
    if (ndc.z < 0.0 || ndc.z > 1.0) return 1.0;

    float dBias    = 0.00020 + 0.00015 * texelW;
    float depthRef = clamp(ndc.z - dBias, 0.0, 1.0);
    float penUv    = max(texelW * (1.15 + 0.90 * uCsmSoftness), 0.0005 * float(c + 1));
    // Taille UV du rayon PCF dans l'atlas [0..1] (2*radius = texelW * shadowRes)
    float shadowRes = float(max(textureSize(uCsmShadowMap, 0).x, 1));
    float invExt    = 1.0 / max(texelW * shadowRes, 1.0);
    float uvRad     = max(1.5 / shadowRes, penUv * invExt * 1.5);

    float angle    = noise * 6.2831853;
    float ca       = cos(angle), sa = sin(angle);
    const int   kTaps = 8;
    const float kGold = 2.39996323;
    float acc = 0.0;
    for (int i = 0; i < kTaps; ++i) {
        float r   = sqrt((float(i) + 0.5) / float(kTaps)) * uvRad;
        float th  = float(i) * kGold;
        vec2  off = vec2(cos(th), sin(th));
        off       = vec2(ca * off.x - sa * off.y, sa * off.x + ca * off.y) * r;
        vec2  suv = clamp(uv + off, vec2(0.0005), vec2(0.9995));
        acc += texture(uCsmShadowMap, vec4(suv, float(c), depthRef));
    }
    return acc / float(kTaps);
}

// Ombre CSM 3 cascades avec transition douce de 12 % entre cascades et fondu vers TerrainMacroShadow au bord.
float CascadedShadow(vec3 P, vec3 N, vec3 L, float viewDist, float noise, out int outCascade) {
    outCascade = -1;
    if (!uCsmAvailable || L.y <= 0.015 || dot(L, uCsmLightDir) < 0.99) return 1.0;

    float elevFade = smoothstep(0.015, 0.055, L.y);
    for (int c = 0; c < 3; ++c) {
        vec4 clip = uLight.csmViewProj[c] * vec4(P, 1.0);
        vec2 uv   = (clip.xy / clip.w) * 0.5 + 0.5;
        float dEdge = 0.485 - max(abs(uv.x - 0.5), abs(uv.y - 0.5));
        float distLimit = uLight.csmSplits[c] * 1.15;
        if (dEdge > 0.0 && viewDist <= distLimit) {
            outCascade = c;
            float vis   = SampleCsmCascade(c, P, N, L, noise);
            float dDist = 1.0 - smoothstep(uLight.csmSplits[c] * 0.92, distLimit, viewDist);
            float blend = min(clamp(dEdge / 0.06, 0.0, 1.0), dDist);
            if (blend < 1.0) {
                float nextVis = 1.0;
                if (c < 2) {
                    vec4 clipN = uLight.csmViewProj[c + 1] * vec4(P, 1.0);
                    vec2 uvN   = (clipN.xy / clipN.w) * 0.5 + 0.5;
                    if (all(greaterThan(uvN, vec2(0.01))) && all(lessThan(uvN, vec2(0.99)))) {
                        nextVis = SampleCsmCascade(c + 1, P, N, L, noise);
                    }
                }
                vis = mix(nextVis, vis, blend);
            }
            return mix(1.0, vis, elevFade);
        }
    }
    return 1.0;
}

float CascadedShadow(vec3 P, vec3 N, vec3 L, float viewDist, float noise) {
    int unusedCascade;
    return CascadedShadow(P, N, L, viewDist, noise, unusedCascade);
}

// =============================================================================
// VXGI (ADR-008) : cone tracing dans voxel.grid
// =============================================================================
bool VoxelGridUsable(vec3 P) {
    return uVoxelAvailable && uVoxel.uGridExtent.w > 0.5 && VoxelUvwInside(VoxelUvw(P, uVoxel.uGridMin.xyz));
}

// Ombre LOINTAINE : cône fin vers l'astre, à partir d'un voxel et demi (en deçà, la grille de 8 m
// s'auto-occulterait ; l'ombre proche est assurée par le heightfield + le contact écran).
// minLod > 0 + jitter du départ suppriment les angles carrés des voxels de 8 m (surtout visibles la nuit).
float VoxelShadow(vec3 P, vec3 N, vec3 L, float noise) {
    if (!uVoxelShadows || !VoxelGridUsable(P)) return 1.0;
    float voxel = VoxelSize();
    return VoxelConeVisibility(uVoxel.uGridMin.xyz, P + N * (0.5 * voxel), L, uVoxelShadowSoftness,
                               (1.35 + 0.5 * noise) * voxel, 2000.0, 22, 0.85);
}

float VoxelShadow(vec3 P, vec3 N, vec3 L) { return VoxelShadow(P, N, L, 0.5); }

// VXAO + rebond diffus : 5 cônes (normale + 4 inclinés de 60°, ouverture 60° -> tan 30° = 0.577),
// pondérés par le cosinus. Chaque cône ramène la lumière des voxels rencontrés ; la part non occultée
// voit le ciel. Résultat : radiance diffuse entrante moyenne (E/π) et visibilité du ciel (VXAO).
vec3  gVxgiRadiance    = vec3(0.0);
float gVxao            = 1.0;
float gSsao            = 1.0;
vec3  gSsBounce        = vec3(0.0);
vec3  gTotalGiRadiance = vec3(0.0);

bool VoxelDiffuse(vec3 P, vec3 N, float noise, out vec3 radiance, out float visibility) {
    radiance   = vec3(0.0);
    visibility = 1.0;
    if (!uVoxelGI || !VoxelGridUsable(P)) return false;

    vec3 T0 = normalize(cross(abs(N.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N));
    vec3 B0 = cross(N, T0);
    float ang = noise * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    vec3 T = ca * T0 + sa * B0;
    vec3 B = cross(N, T);
    const float kTanHalf = 0.48;
    const float kSinTilt = 0.7660, kCosTilt = 0.6428;  // 50° : garde positive (+14°) au-dessus d'un sol plat
    vec3  dirs[5]    = vec3[5](N, N * kCosTilt + T * kSinTilt, N * kCosTilt - T * kSinTilt,
                               N * kCosTilt + B * kSinTilt, N * kCosTilt - B * kSinTilt);
    const float w[5] = float[5](0.28, 0.18, 0.18, 0.18, 0.18);  // ∝ cos, somme = 1

    float l0W       = FineVoxelEdgeWeight(P);
    float v0        = FineVoxelSize() > 0.0 ? FineVoxelSize() : VoxelSize();
    float v1        = VoxelSize();
    vec3  origin    = P + N * mix(v1, 1.5 * v0, l0W);
    float startDist = mix(0.5 * v1, 0.75 * v0, l0W);
    float minDiam   = mix(v1, v0, l0W);
    int   maxSteps  = l0W > 0.01 ? 12 : 8;
    visibility = 0.0;
    for (int i = 0; i < 5; ++i) {
        vec4 c = VoxelConeRadianceClipmap(origin, dirs[i], kTanHalf, startDist, 256.0, maxSteps, minDiam, false);
        // Part du cône qui voit le ciel : l'IBL (nuages compris, cf. ibl_capture.comp) quand elle existe ;
        // l'irradiance dans l'axe du cône (convention E/π) approche la radiance moyenne d'un cône de 60°.
        vec3 sky = uIblAvailable ? textureLod(uIblIrradiance, dirs[i], 0.0).rgb : SkyLuminanceAbove(dirs[i]);
        radiance   += w[i] * (c.rgb * uGiIntensity + (1.0 - c.a) * sky);
        visibility += w[i] * (1.0 - c.a);
    }
    return true;
}

bool VoxelDiffuse(vec3 P, vec3 N, out vec3 radiance, out float visibility) {
    return VoxelDiffuse(P, N, 0.5, radiance, visibility);
}

// Éclairage ambiant : composition champ proche SSILVB (bounce + visibilité) et champ lointain VXGI / IBL.
void Ambient(Surface s, vec3 P, vec3 V, vec2 uv, float noise, out vec3 diffuse, out vec3 specular) {
    float NoV = max(dot(s.N, V), 1e-4);
    vec3  R   = reflect(-V, s.N);

    // VXGI disponible : réutilise la passe demi-résolution upsamplée (flags1.z == 2) ou trace à la volée.
    vec3  vxRadiance   = vec3(0.0);
    float vxVisibility = 1.0;
    bool  hasVoxelGI   = false;
    if (uLight.flags1.z == 2 && uv.x >= 0.0) {
        vec4 vx      = textureLod(uVxgiFullTex, uv, 0.0);
        vxRadiance   = max(vx.rgb, vec3(0.0));
        vxVisibility = clamp(vx.a, 0.0, 1.0);
        hasVoxelGI   = true;
    } else {
        hasVoxelGI = VoxelDiffuse(P, s.N, noise, vxRadiance, vxVisibility);
    }
    float l1W    = hasVoxelGI ? CoarseVoxelEdgeWeight(P) : 0.0;
    float farVis = mix(1.0, vxVisibility, l1W);

    vec3  ssBounce = vec3(0.0);
    float ssVis    = 1.0;
    if (uSsgiAvailable && uv.x >= 0.0) {
        vec4  ss       = textureLod(uSsgiTex, uv, 0.0);
        float distCam  = length(envCameraPosition() - P);
        float distFade = 1.0 - smoothstep(uSsgiMaxDist * 0.55, uSsgiMaxDist, distCam);
        ssVis          = clamp(mix(1.0, pow(clamp(ss.a, 0.0, 1.0), uSsgiAoStrength), distFade), 0.0, 1.0);
        ssBounce       = max(ss.rgb, vec3(0.0)) * (uSsgiBounceScale * distFade);
    }

    if (uIblAvailable) {
        // Split-sum (Karis 2013)
        vec3 irradiance = texture(uIblIrradiance, s.N).rgb;
        float maxLod = float(textureQueryLevels(uIblPrefiltered) - 1);
        vec3 prefiltered = textureLod(uIblPrefiltered, R, s.roughness * maxLod).rgb;
        vec2 brdf = texture(uIblBrdfLut, vec2(NoV, s.roughness)).rg;
        vec3  farRad   = mix(irradiance, vxRadiance, l1W);
        vec3  totalRad = ssBounce + ssVis * farRad;
        float totalVis = ssVis * farVis;
        gVxgiRadiance    = farRad;
        gVxao            = farVis;
        gSsao            = ssVis;
        gSsBounce        = ssBounce;
        gTotalGiRadiance = totalRad;
        diffuse  = totalRad * s.diffuseColor;
        specular = prefiltered * (s.f0 * brdf.x + brdf.y) * totalVis;
    } else {
        // Repli physique sur la sky-view (mêmes unités cd/m² que le ciel affiché).
        // Ambiant hémisphérique doux : ciel (moyenne + direction de la normale) au-dessus, rebond du sol
        // (albédo de l'atmosphère éclairé par le soleil, la lune et le ciel) en dessous, mélangés par N.y.
        // C'est lui qui détaille les zones à l'ombre, de jour comme sous la lune.
        vec3  up      = vec3(0.0, 1.0, 0.0);
        float skyVis  = 0.5 + 0.5 * s.N.y;
        vec3  skyAvg  = SkyAverage();
        vec3  skyL    = 0.5 * (SkyLuminanceAbove(normalize(s.N + up)) + skyAvg);
        vec3  sunDir  = normalize(envSunDirection());
        vec3  moonDir = normalize(envMoonDirection());
        vec3  groundE = SunIlluminanceTOA()  * LightTransmittance(0.0, sunDir,  SunAngularRadius())  * max(sunDir.y, 0.0)  * uSunScale
                      + MoonIlluminanceTOA() * LightTransmittance(0.0, moonDir, MoonAngularRadius()) * max(moonDir.y, 0.0) * uMoonScale
                      + PI * skyAvg;
        vec3  groundL = AtmoValid() ? uAtmo.uGroundAlbedoAndTurb.xyz * groundE / PI : vec3(0.0);
        vec3  diffuseRadiance = skyL * skyVis + groundL * (1.0 - skyVis);

        vec3  farRad   = mix(diffuseRadiance, vxRadiance, l1W);
        vec3  totalRad = ssBounce + ssVis * farRad;
        float totalVis = ssVis * farVis;
        gVxgiRadiance    = farRad;
        gVxao            = farVis;
        gSsao            = ssVis;
        gSsBounce        = ssBounce;
        gTotalGiRadiance = totalRad;

        // Spéculaire : ciel dans la direction réfléchie occulté progressivement par totalVis, flouté vers le diffus.
        vec3 specL = mix(SkyLuminanceAbove(R) * totalVis, totalRad, s.alpha);
        vec2 ab = EnvBrdfApprox(NoV, s.roughness);
        diffuse  = totalRad * s.diffuseColor;
        specular = specL * (s.f0 * ab.x + ab.y);
    }

    diffuse *= s.ao;
    if (uSpecularOcclusion) {
        // Lagarde & de Rousiers 2014 (Frostbite)
        float so = clamp(pow(NoV + s.ao, exp2(-16.0 * s.alpha - 1.0)) - 1.0 + s.ao, 0.0, 1.0);
        specular *= so;
    } else {
        specular *= s.ao;
    }
}

void Ambient(Surface s, vec3 P, vec3 V, float noise, out vec3 diffuse, out vec3 specular) {
    Ambient(s, P, V, vec2(-1.0), noise, diffuse, specular);
}

void Ambient(Surface s, vec3 P, vec3 V, out vec3 diffuse, out vec3 specular) {
    Ambient(s, P, V, vec2(-1.0), 0.5, diffuse, specular);
}

// Luminance diffusée par le brouillard lui-même (milieu optiquement épais, albédo de diffusion ≈ 1) :
// soleil et lune atténués (phase de Henyey-Greenstein, gouttelettes -> diffusion vers l'avant), rendus
// séparément (sunTerm, moonTerm) pour qu'ApplyHeightFog les multiplie par leur visibilité moyenne le long
// du rayon (ombre volumétrique) ; retourne le ciel moyen, ambiant isotrope. Surtout PAS la luminance du ciel à l'horizon (sky-view) : elle intègre des centaines de km
// d'atmosphère et la lueur crépusculaire, ce qui délavait tout le terrain (flash du crépuscule).
// Jamais les disques du soleil ni de la lune non plus.
vec3 FogInscatter(vec3 P, vec3 rayDir, out vec3 sunTerm, out vec3 moonTerm) {
    const float g = 0.50;
    vec3  sunDir  = normalize(envSunDirection());
    vec3  moonDir = normalize(envMoonDirection());
    float fogAlt  = min(P.y, max(envCameraPosition().y, 0.0) + 250.0);
    float fogFall = max(uFogHeightFalloff, 1e-5);
    // Auto-extinction rasante du soleil/lune à travers la couche de brouillard elle-même :
    // à faible élévation (~3°), le rayon parcourt plusieurs km dans la brume de vallée avant de diffuser.
    float sunSelfExt  = sunDir.y  > -0.02
                      ? exp(-ExpFogOpticalDepth(uEnv.weatherExtra.z, fogFall, max(fogAlt, 0.0), 30000.0, max(sunDir.y, 0.025)))
                      : 0.0;
    float moonSelfExt = moonDir.y > -0.02
                      ? exp(-ExpFogOpticalDepth(uEnv.weatherExtra.z, fogFall, max(fogAlt, 0.0), 30000.0, max(moonDir.y, 0.025)))
                      : 0.0;
    sunTerm  = SunIlluminanceTOA() * LightTransmittance(fogAlt, sunDir, SunAngularRadius())
             * PhaseHenyeyGreenstein(dot(rayDir, sunDir), g) * uSunScale * sunSelfExt;
    moonTerm = MoonIlluminanceTOA() * LightTransmittance(fogAlt, moonDir, MoonAngularRadius())
             * PhaseHenyeyGreenstein(dot(rayDir, moonDir), g) * uMoonScale * moonSelfExt;

    float sunAtten;
    vec3  amb = WeatherFogAmbient(SkyAverage(), sunAtten);
    sunTerm *= sunAtten * WeatherFogSunTint();
    return amb;
}

// Épaisseur optique du brouillard de vallée σ0 exp(-k y) + brume météo troposphérique (~1250 m).
float FogOpticalDepth(float t, float dirY) {
    return ExpFogOpticalDepth(uEnv.weatherExtra.z, max(uFogHeightFalloff, 1e-5), envCameraPosition().y, t, dirY)
         + WeatherFogOpticalDepth(t, dirY);
}

// Ombre VOLUMÉTRIQUE du brouillard : visibilité moyenne de l'astre L le long du rayon caméra -> point
// visé, chaque tronçon pondéré par ce qu'il apporte à la diffusion (T(début) - T(fin)). Combine la
// grille VXGI (~1 km) et la carte d'ombre macro du relief (TerrainShadowSystem).
const int kFogShadowSamples = 6;
float FogLightVisibility(vec3 rayDir, float startDist, float dist, vec3 L, float noise) {
    if (!uFogShadows || dist <= startDist + 1e-3) return 1.0;
    bool hasVox = uVoxelAvailable && uVoxel.uGridExtent.w > 0.5;
    if (!hasVox && !uTerrainShadowAvailable) return 1.0;
    vec3  cam   = envCameraPosition();
    float voxel = VoxelSize();
    float Tprev = startDist > 0.0 ? exp(-max(FogOpticalDepth(startDist, rayDir.y), 0.0)) : 1.0;
    float acc   = 0.0, wsum = 0.0;
    for (int i = 0; i < kFogShadowSamples; ++i) {
        float t1 = mix(startDist, dist, float(i + 1) / float(kFogShadowSamples));
        float tm = mix(startDist, dist, (float(i) + 0.25 + 0.5 * noise) / float(kFogShadowSamples));
        float T1 = exp(-max(FogOpticalDepth(t1, rayDir.y), 0.0));
        float w  = Tprev - T1;
        Tprev    = T1;
        if (w <= 0.0) continue;
        vec3  p = cam + rayDir * tm;
        float v = 1.0;
        if (hasVox && VoxelUvwInside(VoxelUvw(p, uVoxel.uGridMin.xyz))) {
            v = min(v, VoxelConeVisibility(uVoxel.uGridMin.xyz, p, L, 0.12, 0.5 * voxel, 1500.0, 14, 1.0));
        }
        if (uTerrainShadowAvailable) {
            v = min(v, TerrainMacroShadow(p, L, 0.0));
        }
        acc  += w * v;
        wsum += w;
    }
    return wsum > 0.0 ? acc / wsum : 1.0;
}

// 1.0 quand la caméra est sous la surface du terrain (à l'intérieur d'une caverne), 0.0 à l'extérieur.
float CameraUndergroundFactor() {
    if (!uFocusAvailable) return 0.0;
    vec3 cam = envCameraPosition();
    vec2 uv  = (cam.xz - uFocusChunkOrigin.xz) / CHUNK_SIZE_METERS;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 0.0;
    float terrainY = textureLod(uFocusHeight, uv, 0.0).r;
    return smoothstep(0.4, 2.2, terrainY - cam.y);
}

// Brouillard de hauteur : densité σ(y) = σ0 exp(-k y), intégrée analytiquement le long du rayon.
// sunShadow / moonShadow : visibilité de l'astre AU POINT VISÉ (0 si la face lui tourne le dos).
vec3 ApplyHeightFog(vec3 color, vec3 P, vec3 rayDir, float dist, float sunShadow, float moonShadow, float noise) {
    if (uEnv.weatherExtra.z <= 0.0 && WeatherFogSigma() <= 0.0) return color;
    float fog = 1.0 - exp(-max(FogOpticalDepth(dist, rayDir.y), 0.0));
    if (fog < 1e-4) return color;

    vec3 sunTerm, moonTerm;
    vec3 ambient      = FogInscatter(P, rayDir, sunTerm, moonTerm);
    vec3 lightningFog = vec3(0.0);
    if (uSurfLightningIntensity > 0.001) {
        vec3  lDir       = normalize(uSurfLightningStart - envCameraPosition());
        float cosL       = max(dot(rayDir, lDir), 0.0);
        float skyLum     = Luminance(SkyAverage());
        float sunRef     = max(normalize(envSunDirection()).y, 0.0) * uEnv.sunDirIlluminance.w * uSunScale / PI;
        float refLum     = max(skyLum, max(0.18 * sunRef, 0.02));
        float nightBoost = mix(3.2, 1.0, smoothstep(0.05, 5.0, skyLum));
        lightningFog = vec3(0.72, 0.84, 1.0) * uSurfLightningIntensity * refLum * nightBoost
                     * (0.12 + 0.35 * pow(cosL, 4.0));
    }
    // Part de l'astre dominant : tronçon [0, dist] entier, ou seulement [uGodRayDistance, dist] quand les god
    // rays (ombres des nuages et du relief) calculent déjà le premier tronçon (pas de double compte).
    float mainWeight = fog;
    float fogStart   = 0.0;
    if (uGodRayDistance > 0.0) {
        fogStart   = min(uGodRayDistance, dist);
        float Tm   = exp(-max(FogOpticalDepth(fogStart, rayDir.y), 0.0));
        mainWeight = max(Tm - (1.0 - fog), 0.0);
    }

    // Ombre volumétrique pour l'astre dominant (le soleil tant qu'il est levé, sinon la lune). Calculée
    // quand le point est à l'ombre OU face à un astre bas (montagne lointaine devant l'astre).
    bool  sunUp      = envSunDirection().y > -0.02;
    vec3  mainL      = normalize(sunUp ? envSunDirection() : envMoonDirection());
    vec3  mainTerm   = sunUp ? sunTerm : moonTerm;
    float surfShadow = sunUp ? sunShadow : moonShadow;
    float vis        = 1.0;
    bool  facingLow  = dot(rayDir, mainL) > 0.45 && mainL.y < 0.45;
    if (mainWeight > 0.002 && (surfShadow < 0.99 || facingLow) &&
        mainWeight * Luminance(mainTerm) > 0.02 * Luminance(mix(color, ambient, fog)))
        vis = FogLightVisibility(rayDir, fogStart, dist, mainL, noise);
    vec3 otherTerm = sunUp ? moonTerm : sunTerm;

    // Atténuation par intégration le long du rayon de la couverture nuageuse sur le brouillard lointain :
    // évite de projeter une seconde silhouette d'ombre fantôme en mi-distance sur l'ambiant de brume.
    if (uCloudShadowAvailable) {
        float overcast   = smoothstep(0.35, 0.95, uEnv.weatherExtra.x);
        float dryFogFrac = 1.0 - smoothstep(0.0, 0.0012, WeatherFogSigma());
        float rayCloud   = 0.0;
        vec3  camPos     = envCameraPosition();
        for (int i = 0; i < 4; ++i) {
            float t = mix(fogStart, dist, (float(i) + noise) * 0.25);
            rayCloud += CloudShadowSample(camPos + rayDir * t, mainL, false);
        }
        rayCloud *= 0.25;
        vis     *= (1.0 - overcast * 0.95) * mix(1.0, rayCloud, 0.85);
        ambient *= mix(1.0, 1.0 - 0.25 * overcast, dryFogFrac);
    }
    return color * (1.0 - fog) + (ambient + lightningFog + otherTerm) * fog + mainTerm * vis * mainWeight;
}

vec3 ApplyHeightFog(vec3 color, vec3 P, vec3 rayDir, float dist, float sunShadow, float moonShadow) {
    return ApplyHeightFog(color, P, rayDir, dist, sunShadow, moonShadow, 0.5);
}


// =============================================================================
// Anti-aliasing spéculaire géométrique (Tokuyoshi & Kaplanyan 2019) : élargit α² selon la variation
// de la normale entre pixels voisins. Sans lui, une surface quasi miroir (eau, sol mouillé, α ≈ 0.0025)
// fait scintiller le reflet du soleil dès que la normale ou l'astre bouge d'un rien.
const float kSpecAaSigma2 = 0.15915494;  // 1 / (2π)
const float kSpecAaKappa  = 0.18;

#endif  // ENV_SURFACE_LIGHTING_GLSL

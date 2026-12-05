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
layout(binding = TEX_CloudShadow)       uniform sampler2D   uCloudShadow;     // transmittance des nuages
layout(binding = TEX_HeightNormal)      uniform sampler2D   uFocusHeight;     // world.focus.heightNormal (R = hauteur)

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
    vec3  Lm = normalize(vec3(uCloudShadowLight.x, max(uCloudShadowLight.y, 0.08), uCloudShadowLight.z));
    vec2  xz = P.xz + Lm.xz * ((uCloudLayerAltitude - P.y) / Lm.y);
    vec2  uv = (xz - uCloudShadowOrigin) / uCloudShadowExtent + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return fallback;
    float edge = smoothstep(0.35, 0.5, max(abs(uv.x - 0.5), abs(uv.y - 0.5)));
    float s;
    if (pcf) {
        vec2 tex = 1.25 / vec2(textureSize(uCloudShadow, 0));
        s = 0.25 * (textureLod(uCloudShadow, uv + vec2( 0.9,  0.4) * tex, 0.0).r
                  + textureLod(uCloudShadow, uv + vec2(-0.9, -0.4) * tex, 0.0).r
                  + textureLod(uCloudShadow, uv + vec2(-0.4,  0.9) * tex, 0.0).r
                  + textureLod(uCloudShadow, uv + vec2( 0.4, -0.9) * tex, 0.0).r);
    } else {
        s = textureLod(uCloudShadow, uv, 0.0).r;
    }
    return min(s, mix(1.0, fallback, edge));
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
    const int kSteps = 8;
    float len       = clamp(dist * 0.025, 0.4, 60.0);
    float thickness = clamp(dist * 0.015, 0.25, 30.0);
    // Anti-acné : le maillage rendu (grille de 2 m) et la normale lisse de la carte de hauteur divergent
    // de quelques cm, et un pixel couvre plus de terrain avec la distance -> départ décalé le long de la
    // normale et seuil de détection proportionnels à la distance.
    float bias  = 0.05 + 0.004 * dist;
    vec3  start = P + N * bias;
    vec4  c0    = uEnv.viewProj * vec4(start, 1.0);
    if (c0.w <= 0.0) return 1.0;
    vec4  c1    = uEnv.viewProj * vec4(start + L * len, 1.0);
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
            vec2 edge = min(uv, 1.0 - uv);                  // fondu près des bords de l'écran
            return 1.0 - smoothstep(0.0, 0.05, min(edge.x, edge.y));
        }
    }
    return 1.0;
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

float ClipScreenRayToBox(vec2 uv0, vec2 dUv) {
    float uMax = 1.0;
    if (abs(dUv.x) > 1e-6) {
        float tx = (dUv.x > 0.0 ? (1.0 - uv0.x) : -uv0.x) / dUv.x;
        uMax = min(uMax, tx);
    }
    if (abs(dUv.y) > 1e-6) {
        float ty = (dUv.y > 0.0 ? (1.0 - uv0.y) : -uv0.y) / dUv.y;
        uMax = min(uMax, ty);
    }
    return max(uMax, 0.0);
}

// Ombre longue portée des montagnes par marche EN ESPACE ÉCRAN le long de uv0 -> uvSun :
// identité perspective exacte zRay(u) = z0 / (1 - u). Pas denses en pixels -> ne saute jamais
// une crête étroite, zéro cascade d'ombres fantômes, zéro auto-ombrage sur sol/océan plat.
float ScreenSpaceMountainShadow(vec3 P, vec3 L, float noise, int kSteps) {
    if (!uGBufferAvailable || L.y <= -0.02 || L.y >= 0.50) return 1.0;
    vec4 c0   = uEnv.viewProj * vec4(P, 1.0);
    vec4 cInf = uEnv.viewProj * vec4(L, 0.0);
    if (c0.w <= 0.1 || cInf.w <= 0.05) return 1.0;

    vec2  uv0   = c0.xy / c0.w * 0.5 + 0.5;
    vec2  uvInf = cInf.xy / cInf.w * 0.5 + 0.5;
    vec2  dUv   = uvInf - uv0;
    float uMax  = min(ClipScreenRayToBox(uv0, dUv), 0.999);
    float lenUv = length(dUv * uMax);
    if (lenUv < 0.004) return 1.0;

    float elevFade = 1.0 - smoothstep(0.32, 0.50, L.y);
    float z0       = c0.w;
    float minOccZ  = z0 + max(4.0, 0.006 * z0);
    float uMin     = min(max(0.004 / max(length(dUv), 1e-4), 0.003), uMax * 0.5);
    float occ      = 0.0;

    for (int i = 0; i < kSteps; ++i) {
        float f  = (float(i) + 0.35 + 0.30 * noise) / float(kSteps);
        float u  = uMin + (uMax - uMin) * mix(f, f * f, 0.40);
        vec2  uv = uv0 + dUv * u;
        float d  = textureLod(uGDepth, uv, 0.0).r;
        if (envIsSky(d)) continue;
        float zScene = envLinearDepth(d);
        if (zScene <= minOccZ) continue;
        float zRay   = z0 / max(1.0 - u, 1e-4);
        float bias   = max(4.0, 0.008 * zScene);
        float behind = zRay - zScene;
        if (behind > bias && behind < max(1500.0, 2.5 * zScene)) {
            float edgeW = smoothstep(0.0, 0.04, min(uv.x, min(1.0 - uv.x, uv.y)));
            float soft  = smoothstep(bias, bias + max(20.0, 0.035 * zScene), behind);
            occ = max(occ, edgeW * soft);
            if (occ >= 0.99) break;
        }
    }
    return 1.0 - occ * elevFade;
}

// Marche UNE seule fois en espace écran (uv0 -> uvSun) et calcule l'intervalle continu
// [zShadMin, zShadMax] (en profondeur linéaire) ombré le long du rayon caméra :
// supprime totalement les cascades de silhouettes fantômes (4/8 pas) dans le brouillard et god rays.
float ScreenSpaceMountainShadowInterval(vec2 uv0, float zEnd, vec3 L, float noise,
                                        out float zShadMin, out float zShadMax) {
    zShadMin = 1.0e30;
    zShadMax = -1.0;
    if (!uGBufferAvailable || L.y <= -0.02 || L.y >= 0.50 || zEnd <= 150.0) return 0.0;
    vec4 cInf = uEnv.viewProj * vec4(L, 0.0);
    if (cInf.w <= 0.05) return 0.0;

    vec2  uvInf = cInf.xy / cInf.w * 0.5 + 0.5;
    vec2  dUv   = uvInf - uv0;
    float uMax  = min(ClipScreenRayToBox(uv0, dUv), 0.999);
    float elevFade = 1.0 - smoothstep(0.32, 0.50, L.y);
    if (length(dUv * uMax) < 0.004) {
        // Rayon quasi colinéaire à L : si le pixel cible est une montagne (> 150 m),
        // toute la ligne de vue [0, zEnd] devant lui est directement dans son ombre.
        zShadMin = 0.0;
        zShadMax = zEnd;
        float edgeW = smoothstep(0.0, 0.04, min(uv0.x, min(1.0 - uv0.x, uv0.y)));
        return edgeW * elevFade;
    }

    float uMin     = min(0.002, uMax * 0.25);
    const int kSteps = 24;
    float maxOcc = 0.0;

    for (int i = 0; i < kSteps; ++i) {
        float f  = (float(i) + 0.35 + 0.30 * noise) / float(kSteps);
        float u  = uMin + (uMax - uMin) * mix(f, f * f, 0.40);
        vec2  uv = uv0 + dUv * u;
        float d  = textureLod(uGDepth, uv, 0.0).r;
        if (envIsSky(d)) continue;
        float zScene = envLinearDepth(d);
        if (zScene < 150.0) continue;  // premier plan proche : déjà géré par VXGI
        float bias   = max(8.0, 0.012 * zScene);
        float zEnter = zScene * (1.0 - u) + bias * (1.0 - u);
        if (zEnter >= zEnd) continue;
        float zExit  = min(zScene, (zScene + max(450.0, 0.65 * zScene)) * (1.0 - u));
        float edgeW  = smoothstep(0.0, 0.04, min(uv.x, min(1.0 - uv.x, uv.y)));
        float depthW = smoothstep(zEnter, zEnter + max(25.0, 0.03 * zScene), zEnd);
        float wOcc   = edgeW * depthW;
        if (wOcc > 0.01) {
            zShadMin = min(zShadMin, zEnter);
            zShadMax = max(zShadMax, zExit);
            maxOcc   = max(maxOcc, wOcc);
        }
    }
    return maxOcc * elevFade;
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
vec3  gVxgiRadiance = vec3(0.0);
float gVxao         = 1.0;

bool VoxelDiffuse(vec3 P, vec3 N, out vec3 radiance, out float visibility) {
    radiance   = vec3(0.0);
    visibility = 1.0;
    if (!uVoxelGI || !VoxelGridUsable(P)) return false;

    vec3 T = normalize(cross(abs(N.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N));
    vec3 B = cross(N, T);
    const float kTanHalf = 0.577;
    const float kSinTilt = 0.866, kCosTilt = 0.5;  // 60°
    vec3  dirs[5]    = vec3[5](N, N * kCosTilt + T * kSinTilt, N * kCosTilt - T * kSinTilt,
                               N * kCosTilt + B * kSinTilt, N * kCosTilt - B * kSinTilt);
    const float w[5] = float[5](1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0);  // ∝ cos, somme = 1

    float voxel  = VoxelSize();
    vec3  origin = P + N * voxel;  // hors du voxel de surface (sinon auto-occlusion)
    visibility = 0.0;
    for (int i = 0; i < 5; ++i) {
        vec4 c = VoxelConeRadiance(uVoxel.uGridMin.xyz, origin, dirs[i], kTanHalf, 0.5 * voxel, 256.0, 8);
        // Part du cône qui voit le ciel : l'IBL (nuages compris, cf. ibl_capture.comp) quand elle existe ;
        // l'irradiance dans l'axe du cône (convention E/π) approche la radiance moyenne d'un cône de 60°.
        vec3 sky = uIblAvailable ? texture(uIblIrradiance, dirs[i]).rgb : SkyLuminanceAbove(dirs[i]);
        radiance   += w[i] * (c.rgb * uGiIntensity + (1.0 - c.a) * sky);
        visibility += w[i] * (1.0 - c.a);
    }
    return true;
}

// Éclairage ambiant : radiance diffuse (E/π) et radiance spéculaire déjà pondérée par la BRDF.
void Ambient(Surface s, vec3 P, vec3 V, out vec3 diffuse, out vec3 specular) {
    float NoV = max(dot(s.N, V), 1e-4);
    vec3  R   = reflect(-V, s.N);

    // VXGI disponible : il remplace le diffus (IBL ou repli sky-view) et occulte le spéculaire.
    vec3  vxRadiance;
    float vxVisibility;
    bool  hasVoxelGI = VoxelDiffuse(P, s.N, vxRadiance, vxVisibility);
    gVxgiRadiance = vxRadiance;
    gVxao         = vxVisibility;

    if (uIblAvailable) {
        // Split-sum (Karis 2013)
        vec3 irradiance = texture(uIblIrradiance, s.N).rgb;
        float maxLod = float(textureQueryLevels(uIblPrefiltered) - 1);
        vec3 prefiltered = textureLod(uIblPrefiltered, R, s.roughness * maxLod).rgb;
        vec2 brdf = texture(uIblBrdfLut, vec2(NoV, s.roughness)).rg;
        diffuse  = (hasVoxelGI ? vxRadiance : irradiance) * s.diffuseColor;
        specular = prefiltered * (s.f0 * brdf.x + brdf.y) * (hasVoxelGI ? vxVisibility : 1.0);
    } else if (hasVoxelGI) {
        // VXGI : rebond coloré des voxels + ciel non occulté ; le spéculaire (ciel réfléchi) est occulté
        // par la visibilité du ciel (VXAO), faute de cône de réflexion dédié.
        vec3 specL = mix(SkyLuminanceAbove(R) * vxVisibility, vxRadiance, s.alpha);
        vec2 ab = EnvBrdfApprox(NoV, s.roughness);
        diffuse  = vxRadiance * s.diffuseColor;
        specular = specL * (s.f0 * ab.x + ab.y);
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

        // Spéculaire : ciel dans la direction réfléchie, flouté vers le diffus quand la rugosité monte.
        vec3 specL = mix(SkyLuminanceAbove(R), diffuseRadiance, s.alpha);
        vec2 ab = EnvBrdfApprox(NoV, s.roughness);
        diffuse  = diffuseRadiance * s.diffuseColor;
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
// grille VXGI (~1 km) et l'intervalle continu ScreenSpaceMountainShadowInterval (zéro cascade).
const int kFogShadowSamples = 4;
float FogLightVisibility(vec3 rayDir, float startDist, float dist, vec3 L, float noise) {
    if (!uFogShadows || dist <= startDist + 1e-3) return 1.0;
    bool hasVox = uVoxelAvailable && uVoxel.uGridExtent.w > 0.5;
    if (!hasVox && !uGBufferAvailable) return 1.0;
    vec3  cam   = envCameraPosition();
    float voxel = VoxelSize();
    float Tprev = startDist > 0.0 ? exp(-max(FogOpticalDepth(startDist, rayDir.y), 0.0)) : 1.0;
    float acc   = 0.0, wsum = 0.0;
    if (hasVox) {
        for (int i = 0; i < kFogShadowSamples; ++i) {
            float t1 = mix(startDist, dist, float(i + 1) / float(kFogShadowSamples));
            float tm = mix(startDist, dist, (float(i) + 0.5) / float(kFogShadowSamples));
            float T1 = exp(-max(FogOpticalDepth(t1, rayDir.y), 0.0));
            float w  = Tprev - T1;
            Tprev    = T1;
            if (w <= 0.0) continue;
            vec3 p = cam + rayDir * tm;
            acc  += w * VoxelConeVisibility(uVoxel.uGridMin.xyz, p, L, 0.12, 0.5 * voxel, 1500.0, 14, 1.0);
            wsum += w;
        }
    }
    float voxVis = wsum > 0.0 ? acc / wsum : 1.0;

    float mtnVis = 1.0;
    if (uGBufferAvailable) {
        vec4 cEnd = uEnv.viewProj * vec4(cam + rayDir * dist, 1.0);
        if (cEnd.w > 150.0) {
            vec2  uv0    = cEnd.xy / cEnd.w * 0.5 + 0.5;
            float cosCam = max(cEnd.w / max(dist, 1e-3), 1e-3);
            float zShadMin, zShadMax;
            float occ = ScreenSpaceMountainShadowInterval(uv0, cEnd.w, L, noise, zShadMin, zShadMax);
            if (occ > 0.001 && zShadMax > zShadMin) {
                float t0 = clamp(zShadMin / cosCam, startDist, dist);
                float t1 = clamp(zShadMax / cosCam, startDist, dist);
                if (t1 > t0) {
                    float T0   = exp(-max(FogOpticalDepth(startDist, rayDir.y), 0.0));
                    float Tend = exp(-max(FogOpticalDepth(dist, rayDir.y), 0.0));
                    float Ts0  = exp(-max(FogOpticalDepth(t0, rayDir.y), 0.0));
                    float Ts1  = exp(-max(FogOpticalDepth(t1, rayDir.y), 0.0));
                    float frac = clamp((Ts0 - Ts1) / max(T0 - Tend, 1e-6), 0.0, 1.0);
                    mtnVis     = 1.0 - occ * frac;
                }
            }
        }
    }
    return min(voxVis, mtnVis);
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

    // Atténuation macro et locale par la couverture nuageuse sur le brouillard sec lointain (hors précipitations) :
    // évite qu'une vallée ou montagne sous ombre nuageuse ne soit délavée par une brume trop lumineuse.
    if (uCloudShadowAvailable) {
        float overcast   = smoothstep(0.35, 0.95, uEnv.weatherExtra.x);
        float cloudMid   = CloudShadowSample(mix(envCameraPosition(), P, 0.6), mainL, false);
        float cloudEnd   = CloudShadowSample(P, mainL, false);
        float localVis   = 0.5 * (cloudMid + cloudEnd);
        float dryFogFrac = 1.0 - smoothstep(0.0, 0.0012, WeatherFogSigma());
        vis     *= (1.0 - overcast * 0.95) * mix(1.0, localVis, 0.85);
        ambient *= mix(1.0, mix(0.68, 1.0, cloudMid) * (1.0 - 0.25 * overcast), dryFogFrac);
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

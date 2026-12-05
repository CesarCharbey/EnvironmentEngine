//  shaders/render/cloud_temporal.glsl                                  [DEV 2]
//  Reprojection temporelle des nuages (Schneider 2015) : un pixel sur B×B de la cible en demi-résolution
//  est raymarché chaque frame (motif de Bayer indexé par la frame), les autres sont reprojetés depuis
//  l'historique. Partagé par le raymarching (volumetric_clouds.comp : mélange du pixel frais avec son
//  historique) et la résolution (cloud_reproject.comp : pixels non raymarchés).
//
//  Historique : cible de la frame précédente, lue en bilinéaire sur le slot TEX_GodRays PENDANT les passes
//  des nuages seulement (même système ; le tonemap y lie ensuite les god rays) : pas de nouveau slot.
//  Le shader qui inclut ce fichier doit avoir inclus "common/global_ubo.glsl", "render/atmo_common.glsl"
//  et "render/cloud_density.glsl".
#ifndef ENV_CLOUD_TEMPORAL_GLSL
#define ENV_CLOUD_TEMPORAL_GLSL

layout(binding = TEX_GodRays) uniform sampler2D uCloudHistory;  // rgb luminance, a transmittance

uniform int   uBlock;          // côté du motif (1 = tout est raymarché : pas d'historique cette frame)
uniform ivec2 uBlockOffset;    // pixel raymarché dans chaque bloc cette frame (motif de Bayer)
uniform bool  uHistoryValid;   // false : premier rendu, redimensionnement, saut d'heure / de météo
uniform mat4  uPrevViewProj;   // viewProj de la frame précédente (repère de SON origine de rendu)
uniform vec2  uOriginShift;    // m : (origine courante - origine précédente) en xz
uniform vec2 uWindDelta;       // m : déplacement du vent en xz sur la dernière frame

// Distance représentative des nuages le long du rayon : altitude médiane de la couche quand la
// profondeur mesurée est absente (ciel clair). -1 si le rayon ne rencontre pas la couche.
float CloudLayerDistance(vec3 dir) {
    float Rm   = (AtmoValid() ? uAtmo.uRadiiAndScaleHeights.x : 6360.0) * 1000.0;
    vec3  pc   = vec3(0.0, envCameraPosition().y + Rm, 0.0);
    float hb   = Rm + uCloudBottom;
    float hMid = Rm + uCloudBottom + 0.30 * (uCloudTop - uCloudBottom);
    float ht   = Rm + uCloudTop;
    float b    = dot(pc, dir);
    float r2   = dot(pc, pc);
    float h    = length(pc);
    if (h < hb) {  // sous la couche : altitude représentative (évite la sous-estimation de parallaxe)
        return -b + sqrt(max(b * b - (r2 - hMid * hMid), 0.0));
    }
    if (h <= ht) {  // dans la couche : sortie vers le haut ou vers le bas
        float dTop    = -b + sqrt(max(b * b - (r2 - ht * ht), 0.0));
        float discBot = b * b - (r2 - hb * hb);
        float dBot    = (discBot >= 0.0 && -b - sqrt(discBot) > 0.0) ? (-b - sqrt(discBot)) : 1e30;
        return clamp(min(dTop, dBot), 800.0, 25000.0);
    }
    float discMid = b * b - (r2 - hMid * hMid);
    if (discMid >= 0.0 && -b - sqrt(discMid) > 0.0) return -b - sqrt(discMid);
    float discTop = b * b - (r2 - ht * ht);
    return discTop >= 0.0 && -b - sqrt(discTop) > 0.0 ? -b - sqrt(discTop) : -1.0;
}

// UV de la frame précédente pour le rayon `dir` en utilisant la distance de parallaxe `d`.
vec2 ReprojectCloudUvAtDist(vec3 dir, float d) {
    vec4 clip;
    if (d > 0.0) {
        vec3 X = envCameraPosition() + dir * d;
        // Position à la frame précédente : recalage d'origine + compensation du vent (Nubis Evolved 2022).
        X.xz += uOriginShift - uWindDelta;
        clip = uPrevViewProj * vec4(X, 1.0);
    } else {
        clip = uPrevViewProj * vec4(dir, 0.0);  // point à l'infini : rotation seule
    }
    if (clip.w <= 1e-6) return vec2(-1.0);
    return clip.xy / clip.w * 0.5 + 0.5;
}

vec2 ReprojectCloudUv(vec3 dir) { return ReprojectCloudUvAtDist(dir, CloudLayerDistance(dir)); }

bool UvInside(vec2 uv) { return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0))); }

#endif  // ENV_CLOUD_TEMPORAL_GLSL

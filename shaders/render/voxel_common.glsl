//  shaders/render/voxel_common.glsl                                    [DEV 2]
//  VXGI Clipmap 2 niveaux (ADR-008) : placement et cone tracing partagés par la voxélisation
//  (voxel_inject.comp) et l'éclairage différé / eau (surface_lighting.glsl).
//
//  Niveau 0 (fin, canopée) : Texture3D RGBA16F 256 × 64 × 256, voxels de 2 m (512 × 128 × 512 m).
//  Niveau 1 (macro, relief) : Texture3D RGBA16F 256 × 64 × 256, voxels de 8 m (2048 × 512 × 2048 m).
//    rgb = radiance sortante (cd/m²) PRÉ-MULTIPLIÉE par l'opacité, a = opacité [0, 1].
#ifndef ENV_VOXEL_COMMON_GLSL
#define ENV_VOXEL_COMMON_GLSL

layout(std140, binding = UBO_VoxelParams) uniform VoxelParamsBlock {
    vec4 uGridMin;           // L1 (8 m) : xyz coin min (m), w taille voxel (m)
    vec4 uGridExtent;        // L1 : xyz emprise (m), w = 1 si valide
    vec4 uGridInvExtent;     // L1 : xyz 1 / emprise, w = LOD max
    vec4 uPrevGridMin;       // L1 précédente : xyz coin min, w = 1 si valide
    vec4 uFineGridMin;       // L0 (2 m) : xyz coin min (m), w taille voxel fin (m)
    vec4 uFineGridExtent;    // L0 : xyz emprise (m), w = 1 si valide
    vec4 uFineGridInvExtent; // L0 : xyz 1 / emprise, w = LOD max
    vec4 uFinePrevGridMin;   // L0 précédente : xyz coin min, w = 1 si valide
} uVoxel;

// Grilles échantillonnées : L1 sur TEX_VoxelGrid, L0 sur TEX_CloudDetailNoise.
layout(binding = TEX_VoxelGrid)        uniform sampler3D uVoxelGrid;
layout(binding = TEX_CloudDetailNoise) uniform sampler3D uVoxelGridFine;

float VoxelSize()     { return uVoxel.uGridMin.w; }
float FineVoxelSize() { return uVoxel.uFineGridMin.w; }

vec3 VoxelUvw(vec3 p, vec3 gridMin)     { return (p - gridMin) * uVoxel.uGridInvExtent.xyz; }
vec3 FineVoxelUvw(vec3 p, vec3 gridMin) { return (p - gridMin) * uVoxel.uFineGridInvExtent.xyz; }

bool VoxelUvwInside(vec3 uvw) {
    return all(greaterThanEqual(uvw, vec3(0.0))) && all(lessThanEqual(uvw, vec3(1.0)));
}

bool FineVoxelUsable(vec3 p) {
    return uVoxel.uFineGridExtent.w > 0.5 && FineVoxelSize() > 0.0 &&
           VoxelUvwInside(FineVoxelUvw(p, uVoxel.uFineGridMin.xyz));
}

float FineVoxelEdgeWeight(vec3 p) {
    if (uVoxel.uFineGridExtent.w < 0.5 || FineVoxelSize() <= 0.0) return 0.0;
    vec3 uvw = FineVoxelUvw(p, uVoxel.uFineGridMin.xyz);
    if (!VoxelUvwInside(uvw)) return 0.0;
    vec2  dXZ = min(uvw.xz, 1.0 - uvw.xz);
    float wXZ = smoothstep(0.0, 0.25, min(dXZ.x, dXZ.y));
    float wY  = smoothstep(0.0, 0.05, min(uvw.y, 1.0 - uvw.y));
    return wXZ * wY;
}

float CoarseVoxelEdgeWeight(vec3 p) {
    if (uVoxel.uGridExtent.w < 0.5 || VoxelSize() <= 0.0) return 0.0;
    vec3 uvw = VoxelUvw(p, uVoxel.uGridMin.xyz);
    if (!VoxelUvwInside(uvw)) return 0.0;
    vec2  dXZ  = min(uvw.xz, 1.0 - uvw.xz);
    float wXZ  = smoothstep(0.0, 0.16, min(dXZ.x, dXZ.y));
    float wTop = smoothstep(0.0, 0.04, 1.0 - uvw.y);
    return wXZ * wTop;
}

// Échantillonne le clipmap 2 niveaux : utilise L0 (2 m) dans le champ proche puis fond en douceur vers L1 (8 m)
// aux bords de L0 ou lorsque le diamètre du cône dépasse 4,5–9 m.
vec4 SampleVoxelClipmap(vec3 p, float diam, float minLodL1, bool usePrev) {
    vec3  cMin   = usePrev ? uVoxel.uPrevGridMin.xyz     : uVoxel.uGridMin.xyz;
    vec3  fMin   = usePrev ? uVoxel.uFinePrevGridMin.xyz : uVoxel.uFineGridMin.xyz;
    bool  cValid = usePrev ? (uVoxel.uPrevGridMin.w > 0.5)     : (uVoxel.uGridExtent.w > 0.5);
    bool  fValid = usePrev ? (uVoxel.uFinePrevGridMin.w > 0.5) : (uVoxel.uFineGridExtent.w > 0.5);

    vec4 cVal = vec4(0.0);
    bool cIn  = false;
    if (cValid) {
        vec3 uvw1 = VoxelUvw(p, cMin);
        if (VoxelUvwInside(uvw1)) {
            float v1   = VoxelSize();
            float lod1 = clamp(log2(max(diam, v1 * exp2(minLodL1)) / v1), minLodL1, uVoxel.uGridInvExtent.w);
            cVal = textureLod(uVoxelGrid, uvw1, lod1);
            cIn  = true;
        }
    }

    if (fValid && diam < 14.0) {
        vec3 uvw0 = FineVoxelUvw(p, fMin);
        if (VoxelUvwInside(uvw0)) {
            float v0    = FineVoxelSize();
            float lod0  = clamp(log2(max(diam, v0) / v0), 0.0, uVoxel.uFineGridInvExtent.w);
            vec4  fVal  = textureLod(uVoxelGridFine, uvw0, lod0);
            vec2  edgeXZ = min(uvw0.xz, 1.0 - uvw0.xz);
            float edgeW  = smoothstep(0.0, 0.22, min(edgeXZ.x, edgeXZ.y))
                         * smoothstep(0.0, 0.05, min(uvw0.y, 1.0 - uvw0.y));
            float diamW = 1.0 - smoothstep(8.0, 14.0, diam);
            float wFine = edgeW * diamW;
            return cIn ? mix(cVal, fVal, wFine) : fVal * wFine;
        }
    }
    return cVal;
}

// Visibilité [0, 1] le long d'un cône dans L1 (signature historique conservée).
float VoxelConeVisibility(vec3 gridMin, vec3 origin, vec3 dir, float tanHalf, float startDist, float maxDist,
                          int maxSteps, float minLod) {
    float voxel   = VoxelSize();
    float maxLod  = uVoxel.uGridInvExtent.w;
    float minDiam = voxel * exp2(minLod);
    float occ     = 0.0;
    float t       = startDist;
    for (int i = 0; i < maxSteps; ++i) {
        if (t > maxDist || occ > 0.96) break;
        vec3 uvw = VoxelUvw(origin + dir * t, gridMin);
        if (!VoxelUvwInside(uvw)) break;
        float diam = max(minDiam, 2.0 * tanHalf * t + 0.06 * max(t - 80.0, 0.0));
        float lod  = clamp(log2(diam / voxel), minLod, maxLod);
        float a    = clamp(textureLod(uVoxelGrid, uvw, lod).a, 0.0, 0.999);
        if (a <= 1e-4) {
            t += diam;
            continue;
        }
        float stepLen = max(diam * 0.7, voxel * 0.75);
        a    = 1.0 - pow(1.0 - a, stepLen / diam);
        occ += (1.0 - occ) * a;
        t   += stepLen;
    }
    return 1.0 - occ;
}

float VoxelConeVisibility(vec3 gridMin, vec3 origin, vec3 dir, float tanHalf, float startDist, float maxDist,
                          int maxSteps) {
    return VoxelConeVisibility(gridMin, origin, dir, tanHalf, startDist, maxDist, maxSteps, 0.0);
}

// Radiance accumulée le long d'un cône dans L1 (signature historique conservée).
vec4 VoxelConeRadiance(vec3 gridMin, vec3 origin, vec3 dir, float tanHalf, float startDist, float maxDist,
                       int maxSteps, float minLod) {
    float voxel   = VoxelSize();
    float maxLod  = uVoxel.uGridInvExtent.w;
    float minDiam = voxel * exp2(minLod);
    vec4  acc     = vec4(0.0);
    float t       = startDist;
    for (int i = 0; i < maxSteps; ++i) {
        if (t > maxDist || acc.a > 0.97) break;
        float diam = max(minDiam, 2.0 * tanHalf * t);
        vec3  uvw  = VoxelUvw(origin + dir * t, gridMin);
        if (!VoxelUvwInside(uvw)) break;
        float lod     = clamp(log2(diam / voxel), minLod, maxLod);
        vec4  s       = textureLod(uVoxelGrid, uvw, lod);
        float a       = clamp(s.a, 0.0, 0.999);
        float stepLen = max(diam * 0.8, minDiam);
        if (a > 1e-4) {
            float aStep = 1.0 - pow(1.0 - a, stepLen / diam);
            vec3  rgb   = s.rgb * (aStep / a);
            acc.rgb += (1.0 - acc.a) * rgb;
            acc.a   += (1.0 - acc.a) * aStep;
        }
        t += stepLen;
    }
    return acc;
}

vec4 VoxelConeRadiance(vec3 gridMin, vec3 origin, vec3 dir, float tanHalf, float startDist, float maxDist,
                       int maxSteps) {
    return VoxelConeRadiance(gridMin, origin, dir, tanHalf, startDist, maxDist, maxSteps, 0.0);
}

// Radiance et occlusion le long d'un cône à travers le clipmap 2 niveaux (2 m proche -> 8 m lointain).
vec4 VoxelConeRadianceClipmap(vec3 origin, vec3 dir, float tanHalf, float startDist, float maxDist, int maxSteps,
                              float minDiam, bool usePrev) {
    vec4  acc = vec4(0.0);
    float t   = startDist;
    for (int i = 0; i < maxSteps; ++i) {
        if (t > maxDist || acc.a > 0.97) break;
        vec3  p    = origin + dir * t;
        float diam = max(minDiam, 2.0 * tanHalf * t);
        vec4  s    = SampleVoxelClipmap(p, diam, 0.0, usePrev);
        float a    = clamp(s.a, 0.0, 0.999);
        float effD = max(diam, FineVoxelSize() > 0.0 ? FineVoxelSize() : VoxelSize());
        float stepLen = max(effD * 0.78, minDiam);
        if (a > 1e-4) {
            float aStep = 1.0 - pow(1.0 - a, stepLen / effD);
            vec3  rgb   = s.rgb * (aStep / max(a, 1e-5));
            acc.rgb += (1.0 - acc.a) * rgb;
            acc.a   += (1.0 - acc.a) * aStep;
        }
        t += stepLen;
    }
    return acc;
}

#endif  // ENV_VOXEL_COMMON_GLSL

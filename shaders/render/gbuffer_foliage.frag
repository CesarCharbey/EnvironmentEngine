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
// Slot Dev 2 libre en G-Buffer (re-lié plus tard par BindSurfaceLightingResources) :
layout(binding = TEX_BlueNoise)           uniform sampler2D uImpostorNormalAtlas;

uniform uvec4 uArchetypeFromAsset;
uniform int   uIsImpostor;
uniform int   uImpostorGridSize;
uniform int   uLodStage;         // 0=LOD0, 1=LOD1, 2=LOD2, -1=sans dither
uniform vec4  uLodRanges;        // x=lod0End, y=lod1Start, z=lod1End, w=lod2Start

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

float TemporalDither(vec2 fragCoord) {
    float frame = float(uEnv.frameInfo.x & 63u);
    vec2  p     = fragCoord + vec2(5.588238) * frame;
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

layout(location = 0) out vec4 oAlbedo;
layout(location = 1) out vec4 oNormal;
layout(location = 2) out vec4 oMaterial;
layout(location = 3) out vec2 oVelocity;

float FolHash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float FolValueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(FolHash21(i), FolHash21(i + vec2(1.0, 0.0)), u.x),
               mix(FolHash21(i + vec2(0.0, 1.0)), FolHash21(i + vec2(1.0, 1.0)), u.x), u.y);
}

// Miroir EXACT de TerrainLushFactor() dans terrain_pbr.glsl (sans terme riverSdf local)
float FoliageLushFactor(vec2 absXZ) {
    float n0 = FolValueNoise(absXZ * 0.00055 + vec2(13.7, -41.2));
    float n1 = FolValueNoise(absXZ * 0.00145 + vec2(-29.1, 7.4));
    return smoothstep(0.26, 0.66, n0 * 0.70 + n1 * 0.30);
}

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
    // Cross-fade spatio-temporel IGN complémentaire (intégré par le TAA sans motif de grille fixe)
    if (fsIn.archetype == FOLIAGE_TREE && uLodStage >= 0) {
        float dither = TemporalDither(gl_FragCoord.xy);
        if (uLodStage == 0) {
            float fOut = 1.0 - smoothstep(uLodRanges.y, uLodRanges.x, fsIn.distCam);
            if (fOut < 0.999 && dither >= fOut) discard;
        } else if (uLodStage == 1) {
            float fIn  = smoothstep(uLodRanges.y, uLodRanges.x, fsIn.distCam);
            float fOut = 1.0 - smoothstep(uLodRanges.w, uLodRanges.z, fsIn.distCam);
            if (fIn < 0.999 && (1.0 - dither) >= fIn) discard;
            if (fOut < 0.999 && dither >= fOut) discard;
        } else if (uLodStage == 2) {
            float fIn = smoothstep(uLodRanges.w, uLodRanges.z, fsIn.distCam);
            if (fIn < 0.999 && (1.0 - dither) >= fIn) discard;
        }
    }

    vec3  albedo = vec3(0.0);
    vec3  geomN  = vec3(0.0, 1.0, 0.0);
    float outAo  = clamp(fsIn.ao, 0.25, 1.0);

    if (uIsImpostor != 0) {
        int   vIdx     = clamp(fsIn.variant, 0, 3);
        float cellStep = 0.5 / float(max(uImpostorGridSize, 1));
        vec2  uvLocal  = clamp(fsIn.uv, 0.0, 1.0);
        // Gradients continus bornés pour éviter toute fuite mip entre cellules 64x64 voisines
        vec2  duvDx    = dFdx(fsIn.uv) * (60.0 / 64.0) * cellStep;
        vec2  duvDy    = dFdy(fsIn.uv) * (60.0 / 64.0) * cellStep;
        float atlasSz  = float(max(textureSize(uFoliageAlbedoAtlas, 0).x, 1));
        float maxGrad  = 8.0 / atlasSz;
        float gLen     = max(length(duvDx), length(duvDy));
        if (gLen > maxGrad) {
            float gs = maxGrad / gLen;
            duvDx *= gs;
            duvDy *= gs;
        }
        vec2 quadOrigin = vec2(float(vIdx & 1), float(vIdx >> 1)) * 0.5;
        vec2 padUv      = mix(vec2(2.0 / 64.0), vec2(62.0 / 64.0), uvLocal);

        vec4  nSample;
        float blend1Tap = smoothstep(220.0, 320.0, fsIn.impDistCam);
        vec2  domCell   = fsIn.impCell0;
        vec3  domMask   = vec3(1.0, 0.0, 0.0);
        if (fsIn.impWeights.y >= fsIn.impWeights.x && fsIn.impWeights.y >= fsIn.impWeights.z) {
            domCell = fsIn.impCell1;
            domMask = vec3(0.0, 1.0, 0.0);
        } else if (fsIn.impWeights.z >= fsIn.impWeights.x) {
            domCell = fsIn.impCell2;
            domMask = vec3(0.0, 0.0, 1.0);
        }

        if (blend1Tap >= 0.999) {
            vec2 uvA = quadOrigin + (domCell + padUv) * cellStep;
            vec4 tA  = textureGrad(uFoliageAlbedoAtlas, uvA, duvDx, duvDy);
            if (tA.a < 0.42) discard;
            albedo  = tA.rgb * fsIn.vertexColor;
            nSample = textureGrad(uImpostorNormalAtlas, uvA, duvDx, duvDy);
        } else {
            vec2 uv0 = quadOrigin + (fsIn.impCell0 + padUv) * cellStep;
            vec2 uv1 = quadOrigin + (fsIn.impCell1 + padUv) * cellStep;
            vec2 uv2 = quadOrigin + (fsIn.impCell2 + padUv) * cellStep;
            vec4 t0  = textureGrad(uFoliageAlbedoAtlas, uv0, duvDx, duvDy);
            vec4 t1  = textureGrad(uFoliageAlbedoAtlas, uv1, duvDx, duvDy);
            vec4 t2  = textureGrad(uFoliageAlbedoAtlas, uv2, duvDx, duvDy);
            vec3 w   = mix(fsIn.impWeights, domMask, blend1Tap);
            float aAcc = t0.a * w.x + t1.a * w.y + t2.a * w.z;
            if (aAcc < 0.42) discard;
            float iw0 = t0.a * w.x;
            float iw1 = t1.a * w.y;
            float iw2 = t2.a * w.z;
            albedo    = ((t0.rgb * iw0 + t1.rgb * iw1 + t2.rgb * iw2) / max(aAcc, 1e-4)) * fsIn.vertexColor;
            vec4 n0   = textureGrad(uImpostorNormalAtlas, uv0, duvDx, duvDy);
            vec4 n1   = textureGrad(uImpostorNormalAtlas, uv1, duvDx, duvDy);
            vec4 n2   = textureGrad(uImpostorNormalAtlas, uv2, duvDx, duvDy);
            nSample   = (n0 * iw0 + n1 * iw1 + n2 * iw2) / max(aAcc, 1e-4);
        }

        // Normale locale 3D tournée de +yaw vers l'espace monde
        vec3  nLocal = nSample.rgb * 2.0 - 1.0;
        float nlLen  = length(nLocal);
        nLocal       = (nlLen > 1e-4) ? (nLocal / nlLen) : vec3(0.0, 1.0, 0.0);
        float cy     = cos(fsIn.impYaw);
        float sy     = sin(fsIn.impYaw);
        geomN        = normalize(vec3(cy * nLocal.x - sy * nLocal.z, nLocal.y, sy * nLocal.x + cy * nLocal.z));
        outAo        = clamp(nSample.a, 0.32, 1.0);
    } else {
        vec4 texSample = texture(uFoliageAlbedoAtlas, fsIn.uv);
        if (texSample.a < 0.42) discard;
        albedo = fsIn.vertexColor * texSample.rgb;
        geomN  = normalize(fsIn.normal);
        if (!gl_FrontFacing && (fsIn.leafMask <= 0.5 || fsIn.archetype == FOLIAGE_GRASS)) {
            geomN = -geomN;
        }
        if (fsIn.leafMask > 0.5) {
            geomN.y = max(geomN.y, 0.08);
            geomN   = normalize(geomN);
        }
    }

    vec2  originShift = vec2(uEnv.originChunk.xy) * CHUNK_SIZE_METERS;
    float lush        = FoliageLushFactor(fsIn.worldXZ + originShift);

    bool customAsset = (uArchetypeFromAsset[clamp(fsIn.archetype, 0, 3)] != 0u);
    if (uIsImpostor == 0 && !customAsset && fsIn.leafMask > 0.5) {
        albedo *= BiomeFoliageTint(fsIn.archetype, fsIn.variant);
    } else if (fsIn.leafMask > 0.5 || uIsImpostor != 0) {
        // Palette forestière réaliste (tons profonds naturels, sans vert fluo)
        vec3 safariMul = vec3(0.92, 0.84, 0.64);
        vec3 lushMul   = vec3(0.62, 0.90, 0.52);
        vec3 zoneTint  = mix(safariMul, lushMul, lush);
        if (fsIn.archetype == FOLIAGE_TREE) {
            if (fsIn.variant == 0)      zoneTint = mix(vec3(0.74, 0.90, 0.70), vec3(0.66, 0.92, 0.68), lush);  // épicéa alpin naturel
            else if (fsIn.variant == 2) zoneTint *= vec3(0.76, 0.96, 0.68);  // jungle émeraude
            else if (fsIn.variant == 3) zoneTint *= vec3(0.84, 0.84, 0.66);  // marais olive
        } else if (fsIn.archetype == FOLIAGE_GRASS && fsIn.variant == 1) {
            zoneTint = mix(vec3(1.06, 0.90, 0.58), vec3(0.78, 0.94, 0.56), lush);
        }
        if (uIsImpostor != 0) {
            float impLeafMask = smoothstep(0.02, 0.12, albedo.g - albedo.r * 0.78);
            albedo *= mix(vec3(1.0), zoneTint, mix(0.25, 1.0, impLeafMask));
            // Raccord auto-ombrage de canopée là où CSM C2 s'estompe (380..520 m)
            albedo *= mix(1.0, 0.84, smoothstep(380.0, 520.0, fsIn.impDistCam));
        } else {
            albedo *= zoneTint;
        }
    }
    if (uIsImpostor == 0 && fsIn.archetype == FOLIAGE_TREE && fsIn.variant == 0 && fsIn.leafMask <= 0.5) {
        albedo *= vec3(0.78, 0.70, 0.64);
    }

    // Variation organique par instance (chaleur / luminosité)
    vec3 varTint = mix(vec3(0.88, 0.92, 0.86), vec3(1.14, 1.08, 0.94), fsIn.variation);
    albedo *= varTint;

    float roughness = (fsIn.archetype == FOLIAGE_ROCK) ? 0.82 : (fsIn.leafMask > 0.5 ? 0.86 : 0.93);
    float bendUp    = (uIsImpostor != 0) ? 0.58
                    : ((fsIn.archetype == FOLIAGE_GRASS) ? 0.94
                    : ((fsIn.archetype == FOLIAGE_TREE && fsIn.variant == 0) ? 0.38 * fsIn.leafMask
                    : (fsIn.leafMask * 0.58)));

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

    float aoFloor = (fsIn.archetype == FOLIAGE_GRASS) ? 0.62 : 0.25;
    int   matId   = (uIsImpostor != 0) ? 20 : (16 + fsIn.archetype);
    oAlbedo   = vec4(albedo, clamp(outAo, aoFloor, 1.0));
    oNormal   = vec4(N, 0.0);
    oMaterial = vec4(roughness, 0.0, wet, float(matId) / 255.0);
    oVelocity = ndcCurr - ndcPrev;
}

// =============================================================================
//  shaders/render/terrain_pbr.glsl                                    [DEV 2]
//  Évaluation PBR texturée du terrain (GL_TEXTURE_2D_ARRAY 18 couches 2K) :
//    * Dual-scale anti-tiling sur les surfaces planes (proche + loin tourné 37°)
//    * Projection triplanaire + Whiteout normal mapping sur falaises et cavernes
//    * Height-blending via maps de déplacement réelles
//    * Courbure locale, variations macro de couleurs, micro-AO, humidité & neige
// =============================================================================
#ifndef ENV_TERRAIN_PBR_GLSL
#define ENV_TERRAIN_PBR_GLSL

#include "render/terrain_material.glsl"

const int MAT_GRASS      = 0;
const int MAT_FOREST     = 1;
const int MAT_LEAVES     = 2;
const int MAT_MUD        = 3;
const int MAT_SAND       = 4;
const int MAT_ROCK_CLIFF = 5;
const int MAT_ROCK_SCREE = 6;
const int MAT_ROCKY_SOIL = 7;
const int MAT_SNOW       = 8;

struct PbrSample {
    vec3  albedo;
    vec3  worldNormal;
    float roughness;
    float height;
    float ao;
};

vec3 PbrSrgbToLinear(vec3 c) {
    vec3 x = clamp(c, 0.0, 1.0);
    return x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878);
}

float PbrHash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float PbrValueNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = PbrHash21(i);
    float b = PbrHash21(i + vec2(1.0, 0.0));
    float c = PbrHash21(i + vec2(0.0, 1.0));
    float d = PbrHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float TerrainMacroFbm(vec2 absXZ) {
    float n0 = PbrValueNoise(absXZ * 0.018);
    float n1 = PbrValueNoise(absXZ * 0.055 + vec2(17.3, -29.1));
    return n0 * 0.68 + n1 * 0.32;
}

vec3 DecodeTangentNormal(vec2 xy, float strength) {
    vec2 g = (xy * 2.0 - 1.0) * strength;
    float z = sqrt(max(1.0 - clamp(dot(g, g), 0.0, 0.96), 0.04));
    return normalize(vec3(g, z));
}

/// Échantillon PBR planaire avec dual-scale anti-tiling (rotation 37° sur la couche macro).
PbrSample SamplePlanarPbr(sampler2DArray texArr, int matId, vec2 absXZ, vec2 dPosX_xz, vec2 dPosY_xz,
                          vec3 surfN, float tileSize, float distMeters, float normalStrength) {
    float layerA = float(matId * 2);
    float layerN = float(matId * 2 + 1);

    // Rotation de ~37 degrés pour briser toute périodicité à longue distance
    const mat2 kRot = mat2(0.7986355, -0.6018150, 0.6018150, 0.7986355);
    const mat2 kInvRot = mat2(0.7986355, 0.6018150, -0.6018150, 0.7986355);

    float macroNoise = TerrainMacroFbm(absXZ * 0.55);
    float distFar    = smoothstep(45.0, 190.0, distMeters);
    float farBlend   = clamp(mix(mix(0.22, 0.72, macroNoise), 1.0, distFar), 0.0, 1.0);
    // Effacement progressif des micro-normales au loin pour limiter l'aliasing sans TAA
    float nrmFade    = normalStrength * (1.0 - 0.55 * smoothstep(90.0, 420.0, distMeters));

    vec4 col0 = vec4(0.0), nrm0 = vec4(0.5, 0.5, 0.85, 1.0);
    vec4 col1 = vec4(0.0), nrm1 = vec4(0.5, 0.5, 0.85, 1.0);

    float invFar = 1.0 / max(tileSize * 2.9, 0.5);
    vec2  uv1    = kRot * (absXZ * invFar) + vec2(0.37, 0.61);
    vec2  ddx1   = kRot * (dPosX_xz * invFar);
    vec2  ddy1   = kRot * (dPosY_xz * invFar);
    col1         = textureGrad(texArr, vec3(uv1, layerA), ddx1, ddy1);
    nrm1         = textureGrad(texArr, vec3(uv1, layerN), ddx1, ddy1);

    if (farBlend < 0.96) {
        float invNear = 1.0 / max(tileSize, 0.25);
        vec2  uv0     = absXZ * invNear;
        vec2  ddx0    = dPosX_xz * invNear;
        vec2  ddy0    = dPosY_xz * invNear;
        col0          = textureGrad(texArr, vec3(uv0, layerA), ddx0, ddy0);
        nrm0          = textureGrad(texArr, vec3(uv0, layerN), ddx0, ddy0);
    } else {
        col0 = col1;
        nrm0 = nrm1;
    }

    vec3  alb    = mix(PbrSrgbToLinear(col0.rgb), PbrSrgbToLinear(col1.rgb), farBlend);
    float height = mix(col0.a, col1.a, farBlend);
    float rough  = clamp(mix(nrm0.b, nrm1.b, farBlend), 0.08, 1.0);
    float ao     = clamp(mix(nrm0.a, nrm1.a, farBlend), 0.35, 1.0);

    vec2 txy0 = (nrm0.rg * 2.0 - 1.0);
    vec2 txy1 = kInvRot * (nrm1.rg * 2.0 - 1.0);
    vec2 txy  = mix(txy0, txy1, farBlend) * nrmFade;
    vec3 tn   = normalize(vec3(txy, sqrt(max(1.0 - clamp(dot(txy, txy), 0.0, 0.96), 0.04))));

    // Repère tangent monde aligné sur (X, Z), protégé contre surfN = (+/-1, 0, 0)
    vec3 refX = (abs(surfN.x) > 0.92) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 B    = normalize(cross(refX, surfN));
    vec3 T    = cross(surfN, B);
    vec3 worldN = normalize(T * tn.x + B * tn.y + surfN * tn.z);

    PbrSample res;
    res.albedo      = alb;
    res.worldNormal = worldN;
    res.roughness   = rough;
    res.height      = height;
    res.ao          = ao;
    return res;
}

/// Échantillon PBR triplanaire à échelle FIXE avec textureGrad et normales Whiteout.
PbrSample SampleTriplanarFixedScale(sampler2DArray texArr, int matId, vec3 absPos, vec3 dPosX, vec3 dPosY,
                                    vec3 surfN, float fixedTileSize, float nrmFade) {
    float layerA  = float(matId * 2);
    float layerN  = float(matId * 2 + 1);
    float invTile = 1.0 / max(fixedTileSize, 0.5);

    vec3 w = pow(abs(surfN), vec3(4.5));
    w /= max(w.x + w.y + w.z, 1e-4);

    vec3  accAlb   = vec3(0.0);
    float accH     = 0.0;
    float accRough = 0.0;
    float accAo    = 0.0;

    vec3 worldNX = surfN;
    vec3 worldNY = surfN;
    vec3 worldNZ = surfN;

    if (w.x > 0.03) {
        vec2 uvX = absPos.zy * invTile;
        vec2 dxX = dPosX.zy * invTile;
        vec2 dyX = dPosY.zy * invTile;
        vec4 cX  = textureGrad(texArr, vec3(uvX, layerA), dxX, dyX);
        vec4 nX  = textureGrad(texArr, vec3(uvX, layerN), dxX, dyX);
        accAlb   += PbrSrgbToLinear(cX.rgb) * w.x;
        accH     += cX.a * w.x;
        accRough += nX.b * w.x;
        accAo    += nX.a * w.x;
        vec3 tnX = DecodeTangentNormal(nX.rg, nrmFade);
        worldNX  = vec3(tnX.z * surfN.x, tnX.y + surfN.y, tnX.x + surfN.z);
    }
    if (w.y > 0.03) {
        vec2 uvY = absPos.xz * invTile;
        vec2 dxY = dPosX.xz * invTile;
        vec2 dyY = dPosY.xz * invTile;
        vec4 cY  = textureGrad(texArr, vec3(uvY, layerA), dxY, dyY);
        vec4 nY  = textureGrad(texArr, vec3(uvY, layerN), dxY, dyY);
        accAlb   += PbrSrgbToLinear(cY.rgb) * w.y;
        accH     += cY.a * w.y;
        accRough += nY.b * w.y;
        accAo    += nY.a * w.y;
        vec3 tnY = DecodeTangentNormal(nY.rg, nrmFade);
        worldNY  = vec3(tnY.x + surfN.x, tnY.z * surfN.y, tnY.y + surfN.z);
    }
    if (w.z > 0.03) {
        vec2 uvZ = absPos.xy * invTile;
        vec2 dxZ = dPosX.xy * invTile;
        vec2 dyZ = dPosY.xy * invTile;
        vec4 cZ  = textureGrad(texArr, vec3(uvZ, layerA), dxZ, dyZ);
        vec4 nZ  = textureGrad(texArr, vec3(uvZ, layerN), dxZ, dyZ);
        accAlb   += PbrSrgbToLinear(cZ.rgb) * w.z;
        accH     += cZ.a * w.z;
        accRough += nZ.b * w.z;
        accAo    += nZ.a * w.z;
        vec3 tnZ = DecodeTangentNormal(nZ.rg, nrmFade);
        worldNZ  = vec3(tnZ.x + surfN.x, tnZ.y + surfN.y, tnZ.z * surfN.z);
    }

    PbrSample res;
    res.albedo      = accAlb;
    res.worldNormal = normalize(worldNX * w.x + worldNY * w.y + worldNZ * w.z);
    res.roughness   = clamp(accRough, 0.08, 1.0);
    res.height      = accH;
    res.ao          = clamp(accAo, 0.35, 1.0);
    return res;
}

/// Échantillon PBR triplanaire dual-scale (mélange deux échelles fixes sans déformation UV,
/// puis axe dominant unique au-delà de 420 m).
PbrSample SampleTriplanarPbr(sampler2DArray texArr, int matId, vec3 absPos, vec3 dPosX, vec3 dPosY,
                             vec3 surfN, float tileSize, float distMeters, float normalStrength) {
    float nrmFade = normalStrength * (1.0 - 0.50 * smoothstep(90.0, 420.0, distMeters));
    if (distMeters > 420.0) {
        float layerA  = float(matId * 2);
        float layerN  = float(matId * 2 + 1);
        float invTile = 1.0 / max(tileSize * 3.4, 0.5);
        vec3  an      = abs(surfN);
        vec2  uv, dx, dy;
        if (an.x >= an.y && an.x >= an.z) {
            uv = absPos.zy * invTile; dx = dPosX.zy * invTile; dy = dPosY.zy * invTile;
        } else if (an.y >= an.z) {
            uv = absPos.xz * invTile; dx = dPosX.xz * invTile; dy = dPosY.xz * invTile;
        } else {
            uv = absPos.xy * invTile; dx = dPosX.xy * invTile; dy = dPosY.xy * invTile;
        }
        vec4 c = textureGrad(texArr, vec3(uv, layerA), dx, dy);
        vec4 n = textureGrad(texArr, vec3(uv, layerN), dx, dy);
        PbrSample res;
        res.albedo      = PbrSrgbToLinear(c.rgb);
        res.worldNormal = surfN;
        res.roughness   = clamp(n.b, 0.08, 1.0);
        res.height      = c.a;
        res.ao          = clamp(n.a, 0.35, 1.0);
        return res;
    }

    float farT = smoothstep(65.0, 130.0, distMeters);

    if (farT <= 0.01) {
        return SampleTriplanarFixedScale(texArr, matId, absPos, dPosX, dPosY, surfN, tileSize, nrmFade);
    }
    if (farT >= 0.99) {
        return SampleTriplanarFixedScale(texArr, matId, absPos, dPosX, dPosY, surfN, tileSize * 3.4, nrmFade);
    }

    PbrSample nearS = SampleTriplanarFixedScale(texArr, matId, absPos, dPosX, dPosY, surfN, tileSize, nrmFade);
    PbrSample farS  = SampleTriplanarFixedScale(texArr, matId, absPos, dPosX, dPosY, surfN, tileSize * 3.4, nrmFade);

    PbrSample res;
    res.albedo      = mix(nearS.albedo, farS.albedo, farT);
    res.worldNormal = normalize(mix(nearS.worldNormal, farS.worldNormal, farT));
    res.roughness   = mix(nearS.roughness, farS.roughness, farT);
    res.height      = mix(nearS.height, farS.height, farT);
    res.ao          = mix(nearS.ao, farS.ao, farT);
    return res;
}

/// Height-blending PBR basé sur la carte de hauteur de chaque matériau.
PbrSample BlendPbrHeight(PbrSample a, PbrSample b, float mask, float blendDepth) {
    float m = clamp(mask, 0.0, 1.0);
    if (m <= 0.001) return a;
    if (m >= 0.999) return b;

    float ma   = a.height + (1.0 - m);
    float mb   = b.height + m;
    float bMax = max(ma, mb) - max(blendDepth, 0.03);
    float wa   = max(ma - bMax, 0.0);
    float wb   = max(mb - bMax, 0.0);
    float t    = wb / max(wa + wb, 1e-4);

    float edgeBias = smoothstep(0.0, 0.08, m) * (1.0 - smoothstep(0.92, 1.0, m));
    t = mix(m, t, edgeBias);

    PbrSample r;
    r.albedo      = mix(a.albedo, b.albedo, t);
    r.worldNormal = normalize(mix(a.worldNormal, b.worldNormal, t));
    r.roughness   = mix(a.roughness, b.roughness, t);
    r.height      = mix(a.height, b.height, t);
    r.ao          = mix(a.ao, b.ao, t);
    return r;
}

/// Sélection du matériau de sol PBR associé à un biome.
PbrSample SampleBiomeGroundPbr(sampler2DArray texArr, int biome, vec2 absXZ, vec2 dPosX_xz, vec2 dPosY_xz,
                               vec3 surfN, float tileSize, float distMeters, float normalStrength, float macro,
                               float detailFade) {
    if (biome == BIOME_OCEAN) {
        PbrSample s = SamplePlanarPbr(texArr, MAT_SAND, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
        s.albedo *= vec3(0.45, 0.44, 0.38);
        return s;
    }
    if (biome == BIOME_BEACH) {
        PbrSample s = SamplePlanarPbr(texArr, MAT_SAND, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
        s.albedo *= vec3(0.96, 0.92, 0.80);
        return s;
    }
    if (biome == BIOME_DESERT) {
        PbrSample s = SamplePlanarPbr(texArr, MAT_SAND, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 1.15, distMeters, normalStrength);
        s.albedo *= mix(vec3(1.06, 0.82, 0.56), vec3(0.88, 0.68, 0.45), macro);
        return s;
    }
    if (biome == BIOME_FOREST) {
        PbrSample f = SamplePlanarPbr(texArr, MAT_FOREST, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
        float leafPatch = smoothstep(0.45, 0.78, macro) * detailFade;
        if (leafPatch > 0.04) {
            PbrSample l = SamplePlanarPbr(texArr, MAT_LEAVES, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 0.85, distMeters, normalStrength);
            f = BlendPbrHeight(f, l, leafPatch * 0.75, 0.25);
        }
        return f;
    }
    if (biome == BIOME_JUNGLE) {
        PbrSample f = SamplePlanarPbr(texArr, MAT_FOREST, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
        float leafW = (0.35 + 0.45 * macro) * detailFade;
        if (leafW > 0.04) {
            PbrSample l = SamplePlanarPbr(texArr, MAT_LEAVES, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 0.9, distMeters, normalStrength);
            l.albedo *= vec3(0.78, 1.05, 0.72);
            return BlendPbrHeight(f, l, leafW, 0.28);
        }
        f.albedo *= vec3(0.86, 1.02, 0.80);
        return f;
    }
    if (biome == BIOME_SWAMP) {
        PbrSample mud = SamplePlanarPbr(texArr, MAT_MUD, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 0.9, distMeters, normalStrength);
        float grsW    = (0.25 + 0.50 * macro) * detailFade;
        if (grsW > 0.04) {
            PbrSample grs = SamplePlanarPbr(texArr, MAT_GRASS, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
            grs.albedo *= vec3(0.75, 0.82, 0.58);
            return BlendPbrHeight(mud, grs, grsW, 0.25);
        }
        return mud;
    }
    if (biome == BIOME_HIGH_MOUNTAIN) {
        PbrSample scree = SamplePlanarPbr(texArr, MAT_ROCK_SCREE, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 1.25, distMeters, normalStrength);
        return scree;
    }
    // Plains (et défaut) : prairie verte nuancée de zones plus sèches
    PbrSample gr = SamplePlanarPbr(texArr, MAT_GRASS, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
    vec3 dryTint = mix(vec3(0.86, 0.92, 0.78), vec3(1.06, 0.94, 0.68), smoothstep(0.55, 0.88, macro));
    gr.albedo *= dryTint;
    return gr;
}

/// Évaluation PBR complète pour gbuffer_terrain.frag.
TerrainMaterial EvaluateTerrainPbr(sampler2DArray texArr, sampler2D heightNormal, sampler2D biomeHydro,
                                   vec2 uv, vec3 N, vec3 worldPos, vec3 dPosX, vec3 dPosY, float localWet,
                                   float distMeters, float tileSize, float normalStrength,
                                   float heightBlendDepth, out vec3 outNormalWS, out float outAo) {
    vec4  bh       = textureLod(biomeHydro, uv, 0.0);
    float riverSdf = bh.g;
    float marshSdf = bh.b;
    float moisture = clamp(bh.a, 0.0, 1.0);

    vec2  originShift = vec2(uEnv.originChunk.xy & 63) * CHUNK_SIZE_METERS;
    vec3  absPos      = worldPos + vec3(originShift.x, 0.0, originShift.y);
    float macro       = TerrainMacroFbm(absPos.xz * 0.35);

    // 1. Courbure locale du terrain (±3 m, désactivée au-delà de 240 m) -> creux sombres & arêtes pierreuses
    float curvFade   = 1.0 - smoothstep(160.0, 240.0, distMeters);
    float ridgeMask  = 0.0;
    float hollowMask = 0.0;
    if (curvFade > 0.01) {
        float du   = 3.0 / CHUNK_SIZE_METERS;
        float hC   = worldPos.y;
        float hAvg = 0.25 * (textureLod(heightNormal, uv + vec2(du, 0.0), 0.0).r
                           + textureLod(heightNormal, uv - vec2(du, 0.0), 0.0).r
                           + textureLod(heightNormal, uv + vec2(0.0, du), 0.0).r
                           + textureLod(heightNormal, uv - vec2(0.0, du), 0.0).r);
        ridgeMask  = clamp((hC - hAvg) * 0.25, 0.0, 1.0) * curvFade;
        hollowMask = clamp((hAvg - hC) * 0.30, 0.0, 1.0) * curvFade;
    }

    // 2. Sol de biome (voie rapide sur 95% des pixels si les 4 texels voisins sont identiques)
    float detailFade = 1.0 - smoothstep(140.0, 240.0, distMeters);
    vec4  g  = textureGather(biomeHydro, uv, 0);
    int   b0 = clamp(int(floor(g.w + 0.5)), 0, 7);
    int   b1 = clamp(int(floor(g.z + 0.5)), 0, 7);
    int   b2 = clamp(int(floor(g.x + 0.5)), 0, 7);
    int   b3 = clamp(int(floor(g.y + 0.5)), 0, 7);

    PbrSample ground = SampleBiomeGroundPbr(texArr, b0, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize, distMeters, normalStrength, macro, detailFade);
    if (b1 != b0 || b2 != b0 || b3 != b0) {
        vec2 f = fract(uv * vec2(textureSize(biomeHydro, 0)) - 0.5);
        int  secBiome = b0;
        float secW    = 0.0;
        float w1 = f.x * (1.0 - f.y);
        float w2 = (1.0 - f.x) * f.y;
        float w3 = f.x * f.y;
        if (b1 != b0 && w1 > secW) { secBiome = b1; secW = w1; }
        if (b2 != b0 && w2 > secW) { secBiome = b2; secW = w2; }
        if (b3 != b0 && w3 > secW) { secBiome = b3; secW = w3; }
        if (secW > 0.02) {
            PbrSample alt = SampleBiomeGroundPbr(texArr, secBiome, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize, distMeters, normalStrength, macro, detailFade);
            ground = BlendPbrHeight(ground, alt, secW, heightBlendDepth);
        }
    }

    int centerBiome = BiomeAt(biomeHydro, ivec2(clamp(uv, 0.0, 0.9999) * vec2(textureSize(biomeHydro, 0))));
    ground.albedo *= mix(1.06, 0.84, moisture);

    // 3. Pentes intermédiaires & arêtes -> sol rocailleux (rocky_terrain_02, proche/moyen uniquement)
    float slope     = 1.0 - N.y;
    float soilScale = 1.0 - smoothstep(180.0, 260.0, distMeters);
    float soilMask  = clamp(smoothstep(0.14, 0.30, slope) + 0.25 * ridgeMask, 0.0, 1.0) * soilScale;
    if (soilMask > 0.02 && centerBiome != BIOME_HIGH_MOUNTAIN) {
        PbrSample rSoil = SamplePlanarPbr(texArr, MAT_ROCKY_SOIL, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize * 1.15, distMeters, normalStrength);
        ground = BlendPbrHeight(ground, rSoil, soilMask, heightBlendDepth);
    }

    // 4. Falaises & fortes pentes -> projection triplanaire sur rock_ground
    float cliffMask = smoothstep(0.24, 0.45, slope);
    if (cliffMask > 0.02) {
        PbrSample cliff = SampleTriplanarPbr(texArr, MAT_ROCK_CLIFF, absPos, dPosX, dPosY, N, tileSize * 1.35, distMeters, normalStrength);
        cliff.albedo *= mix(vec3(0.84, 0.85, 0.88), vec3(1.12, 1.05, 0.96), macro);
        ground = BlendPbrHeight(ground, cliff, cliffMask, heightBlendDepth);
    }

    // 5. Hydrologie : lit boueux / caillouteux & berges humides
    float waterSdf = min(riverSdf, marshSdf);
    float bedMask  = 1.0 - smoothstep(-0.5, 1.1, waterSdf);
    if (bedMask > 0.02) {
        if (distMeters < 280.0) {
            int       bedMat = (centerBiome == BIOME_HIGH_MOUNTAIN || slope > 0.18) ? MAT_ROCK_SCREE : MAT_MUD;
            PbrSample bedPbr = SamplePlanarPbr(texArr, bedMat, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize * 0.85, distMeters, normalStrength);
            ground = BlendPbrHeight(ground, bedPbr, bedMask, heightBlendDepth * 0.8);
        } else {
            ground.albedo    *= mix(vec3(1.0), vec3(0.55, 0.52, 0.46), bedMask);
            ground.roughness  = mix(ground.roughness, 0.45, bedMask);
        }
    }

    // 6. Réponse d'humidité & pluie (Lagarde 2013)
    float rockWeight = max(cliffMask, centerBiome == BIOME_HIGH_MOUNTAIN ? 0.55 : 0.0);
    float porosity   = mix(mix(BiomePorosity(centerBiome), 0.25, rockWeight), 0.6, bedMask);
    float bankWet    = 1.0 - smoothstep(0.0, 4.0, waterSdf);
    float rainWet    = smoothstep(0.0, 0.45, clamp(localWet, 0.0, 1.0));
    float wetness    = max(bankWet, rainWet);

    float soak       = wetness * porosity;
    vec3  sat        = max(mix(vec3(TerrainLuminance(ground.albedo)), ground.albedo, 1.0 + 0.35 * soak), vec3(0.0));
    ground.albedo    = sat * mix(1.0, 0.50, soak);
    ground.roughness = mix(ground.roughness, mix(0.10, 0.38, porosity), wetness);

    // 7. Poussière (tempête de sable)
    float dust = DustCoverage(N.y) * (1.0 - bedMask) * (1.0 - wetness * 0.65);
    ground.albedo    = mix(ground.albedo, kDustAlbedo, dust);
    ground.roughness = mix(ground.roughness, kDustRoughness, dust);

    // 8. Neige PBR texturée (height-blended pour se loger dans les creux)
    float snowMask = SnowCoverage(worldPos.y, N.y) * (1.0 - bedMask);
    if (snowMask > 0.01) {
        PbrSample snowPbr = SamplePlanarPbr(texArr, MAT_SNOW, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize * 1.1, distMeters, normalStrength * 0.55);
        snowPbr.albedo    = mix(snowPbr.albedo, kSnowAlbedo, 0.35);
        snowPbr.roughness = mix(snowPbr.roughness, kSnowRoughness, 0.45);
        ground = BlendPbrHeight(ground, snowPbr, snowMask, heightBlendDepth * 0.9);
        wetness *= 1.0 - snowMask;
    }

    outNormalWS = normalize(ground.worldNormal);
    outAo       = clamp(ground.ao * mix(1.0, 0.72, hollowMask), 0.30, 1.0);

    TerrainMaterial m;
    m.albedo    = ground.albedo;
    m.roughness = clamp(ground.roughness, 0.05, 1.0);
    m.wetness   = wetness;
    m.porosity  = porosity;
    m.snow      = snowMask;
    m.waterSdf  = waterSdf;
    m.biome     = centerBiome;
    return m;
}

#endif  // ENV_TERRAIN_PBR_GLSL

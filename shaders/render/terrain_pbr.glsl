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

/// Échantillon PBR planaire 3-échelles anti-tiling (proche -> 2.9x tourné 37° -> 11.5x tourné -23°).
PbrSample SamplePlanarPbr(sampler2DArray texArr, int matId, vec2 absXZ, vec2 dPosX_xz, vec2 dPosY_xz,
                          vec3 surfN, float tileSize, float distMeters, float normalStrength) {
    float layerA = float(matId * 2);
    float layerN = float(matId * 2 + 1);

    // Rotations 37° et -23° pour briser toute périodicité à moyenne et longue distance
    const mat2 kRot1    = mat2(0.7986355, -0.6018150, 0.6018150, 0.7986355);
    const mat2 kInvRot1 = mat2(0.7986355,  0.6018150, -0.6018150, 0.7986355);
    const mat2 kRot2    = mat2(0.9205049,  0.3907311, -0.3907311, 0.9205049);
    const mat2 kInvRot2 = mat2(0.9205049, -0.3907311,  0.3907311, 0.9205049);

    float macroNoise = TerrainMacroFbm(absXZ * 0.55);
    float nrmFade    = normalStrength * (1.0 - 0.35 * smoothstep(140.0, 900.0, distMeters));

    vec4 col0 = vec4(0.0), nrm0 = vec4(0.5, 0.5, 0.85, 1.0);
    vec4 col1 = vec4(0.0), nrm1 = vec4(0.5, 0.5, 0.85, 1.0);
    float blendT = 0.0;
    mat2  invR0  = mat2(1.0);
    mat2  invR1  = kInvRot1;

    if (distMeters < 85.0) {
        blendT = clamp(mix(mix(0.20, 0.70, macroNoise), 1.0, smoothstep(25.0, 85.0, distMeters)), 0.0, 1.0);
        float invS1 = 1.0 / max(tileSize * 2.9, 0.5);
        vec2  uv1   = kRot1 * (absXZ * invS1) + vec2(0.37, 0.61);
        col1        = textureGrad(texArr, vec3(uv1, layerA), kRot1 * (dPosX_xz * invS1), kRot1 * (dPosY_xz * invS1));
        nrm1        = textureGrad(texArr, vec3(uv1, layerN), kRot1 * (dPosX_xz * invS1), kRot1 * (dPosY_xz * invS1));

        if (blendT < 0.96) {
            float invS0 = 1.0 / max(tileSize, 0.25);
            vec2  uv0   = absXZ * invS0;
            col0        = textureGrad(texArr, vec3(uv0, layerA), dPosX_xz * invS0, dPosY_xz * invS0);
            nrm0        = textureGrad(texArr, vec3(uv0, layerN), dPosX_xz * invS0, dPosY_xz * invS0);
        } else {
            col0 = col1;
            nrm0 = nrm1;
        }
    } else {
        float tMid = smoothstep(85.0, 145.0, distMeters) * mix(0.35, 0.78, macroNoise);
        blendT     = clamp(mix(tMid, 1.0, smoothstep(130.0, 180.0, distMeters)), 0.0, 1.0);
        invR0      = kInvRot1;
        invR1      = kInvRot2;

        float invS2 = 1.0 / max(tileSize * 11.5, 1.0);
        vec2  uv2   = kRot2 * (absXZ * invS2) + vec2(0.73, -0.41);
        col1        = textureGrad(texArr, vec3(uv2, layerA), kRot2 * (dPosX_xz * invS2), kRot2 * (dPosY_xz * invS2));
        nrm1        = textureGrad(texArr, vec3(uv2, layerN), kRot2 * (dPosX_xz * invS2), kRot2 * (dPosY_xz * invS2));

        if (blendT < 0.96) {
            float invS1 = 1.0 / max(tileSize * 2.9, 0.5);
            vec2  uv1   = kRot1 * (absXZ * invS1) + vec2(0.37, 0.61);
            col0        = textureGrad(texArr, vec3(uv1, layerA), kRot1 * (dPosX_xz * invS1), kRot1 * (dPosY_xz * invS1));
            nrm0        = textureGrad(texArr, vec3(uv1, layerN), kRot1 * (dPosX_xz * invS1), kRot1 * (dPosY_xz * invS1));
        } else {
            col0 = col1;
            nrm0 = nrm1;
        }
    }

    vec3  alb    = mix(PbrSrgbToLinear(col0.rgb), PbrSrgbToLinear(col1.rgb), blendT);
    float height = mix(col0.a, col1.a, blendT);
    float rough  = clamp(mix(nrm0.b, nrm1.b, blendT), 0.08, 1.0);
    float ao     = clamp(mix(nrm0.a, nrm1.a, blendT), 0.35, 1.0);

    vec2 txy0 = invR0 * (nrm0.rg * 2.0 - 1.0);
    vec2 txy1 = invR1 * (nrm1.rg * 2.0 - 1.0);
    vec2 txy  = mix(txy0, txy1, blendT) * nrmFade;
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
/// puis fondu continu vers l'axe dominant unique entre 180 m et 280 m avec normale décodée).
PbrSample SampleTriplanarPbr(sampler2DArray texArr, int matId, vec3 absPos, vec3 dPosX, vec3 dPosY,
                             vec3 surfN, float tileSize, float distMeters, float normalStrength) {
    float nrmFade = normalStrength * mix(1.0, 0.22, smoothstep(90.0, 500.0, distMeters));

    if (distMeters > 180.0) {
        float layerA  = float(matId * 2);
        float layerN  = float(matId * 2 + 1);
        float invTile = 1.0 / max(tileSize * 3.4, 0.5);
        vec3  an      = abs(surfN);
        vec2  uv, dx, dy;
        int   axis;
        if (an.x >= an.y && an.x >= an.z) {
            uv = absPos.zy * invTile; dx = dPosX.zy * invTile; dy = dPosY.zy * invTile;
            axis = 0;
        } else if (an.y >= an.z) {
            uv = absPos.xz * invTile; dx = dPosX.xz * invTile; dy = dPosY.xz * invTile;
            axis = 1;
        } else {
            uv = absPos.xy * invTile; dx = dPosX.xy * invTile; dy = dPosY.xy * invTile;
            axis = 2;
        }
        vec4 c  = textureGrad(texArr, vec3(uv, layerA), dx, dy);
        vec4 n  = textureGrad(texArr, vec3(uv, layerN), dx, dy);
        vec3 tn = DecodeTangentNormal(n.rg, nrmFade);
        vec3 domN;
        if (axis == 0) {
            domN = vec3(tn.z * surfN.x, tn.y + surfN.y, tn.x + surfN.z);
        } else if (axis == 1) {
            domN = vec3(tn.x + surfN.x, tn.z * surfN.y, tn.y + surfN.z);
        } else {
            domN = vec3(tn.x + surfN.x, tn.y + surfN.y, tn.z * surfN.z);
        }
        float domLen2 = dot(domN, domN);
        domN = (domLen2 > 1e-6) ? (domN * inversesqrt(domLen2)) : surfN;

        PbrSample domS;
        domS.albedo      = PbrSrgbToLinear(c.rgb);
        domS.worldNormal = domN;
        domS.roughness   = clamp(n.b, 0.08, 1.0);
        domS.height      = c.a;
        domS.ao          = clamp(n.a, 0.35, 1.0);

        if (distMeters >= 280.0) {
            return domS;
        }
        float domT = smoothstep(180.0, 280.0, distMeters);
        PbrSample triS = SampleTriplanarFixedScale(texArr, matId, absPos, dPosX, dPosY, surfN, tileSize * 3.4, nrmFade);
        PbrSample res;
        res.albedo      = mix(triS.albedo, domS.albedo, domT);
        res.worldNormal = normalize(mix(triS.worldNormal, domS.worldNormal, domT));
        res.roughness   = mix(triS.roughness, domS.roughness, domT);
        res.height      = mix(triS.height, domS.height, domT);
        res.ao          = mix(triS.ao, domS.ao, domT);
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

/// Sélection du matériau de sol PBR associé à un biome (équilibré prairies verdoyantes / savane safari).
float TerrainLushFactor(vec2 absXZ, float riverSdf) {
    float n0   = PbrValueNoise(absXZ * 0.00055 + vec2(13.7, -41.2));
    float n1   = PbrValueNoise(absXZ * 0.00145 + vec2(-29.1, 7.4));
    float base = smoothstep(0.26, 0.66, n0 * 0.70 + n1 * 0.30);
    float rip  = (1.0 - smoothstep(10.0, 75.0, riverSdf)) * 0.45;
    return clamp(base + rip, 0.0, 1.0);
}

PbrSample SampleBiomeGroundPbr(sampler2DArray texArr, int biome, vec2 absXZ, vec2 dPosX_xz, vec2 dPosY_xz,
                               vec3 surfN, float tileSize, float distMeters, float normalStrength, float macro,
                               float lush) {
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
        f.albedo *= mix(vec3(0.86, 0.92, 0.72), vec3(0.60, 1.06, 0.44), lush);
        float leafPatch   = smoothstep(0.34, 0.78, macro) * 0.58;
        float leafTexFade = 1.0 - smoothstep(65.0, 105.0, distMeters);
        float leafTexW    = leafPatch * leafTexFade;
        if (leafTexW > 0.04) {
            PbrSample l = SamplePlanarPbr(texArr, MAT_LEAVES, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 0.85, distMeters, normalStrength);
            l.albedo *= vec3(0.56, 0.66, 0.40);
            f = BlendPbrHeight(f, l, leafTexW, 0.25);
        }
        float leafTintW = leafPatch * (1.0 - leafTexFade);
        if (leafTintW > 0.01) {
            f.albedo    = mix(f.albedo, f.albedo * vec3(0.76, 0.72, 0.56), leafTintW * 0.55);
            f.roughness = mix(f.roughness, 0.92, leafTintW * 0.35);
        }
        // Ombre ambiante naturelle sous la canopée dense (type Chlorophyll Engine)
        float canopyShade = smoothstep(0.28, 0.76, PbrValueNoise(absXZ * 0.011) * 0.68 + PbrValueNoise(absXZ * 0.029 + vec2(37.2, -19.4)) * 0.32);
        f.albedo *= mix(1.0, 0.62, canopyShade * 0.85);
        // Micro-grain herbe/mousse lointain (80..450 m) pour fondre la transition de l'anneau d'herbe
        float turfFade = smoothstep(80.0, 220.0, distMeters) * (1.0 - smoothstep(380.0, 520.0, distMeters));
        if (turfFade > 0.01) {
            float gGrain = PbrValueNoise(absXZ * 0.42) * 0.6 + PbrValueNoise(absXZ * 1.15) * 0.4;
            f.albedo *= mix(1.0, mix(0.84, 1.12, gGrain), turfFade * 0.55);
        }
        // Tapis de canopée lointain (1550-2450 m) calibré sur les conifères/feuillus profonds
        if (distMeters > 1550.0) {
            float canopyT = smoothstep(1550.0, 2450.0, distMeters) * (1.0 - smoothstep(0.26, 0.46, 1.0 - surfN.y));
            if (canopyT > 0.01) {
                float crown   = PbrValueNoise(absXZ * 0.065);
                float grove   = PbrValueNoise(absXZ * 0.015 + vec2(11.3, -7.1));
                float cluster = smoothstep(0.22, 0.72, grove * 0.65 + crown * 0.35) * canopyT * 0.60;
                vec3  canBase = mix(vec3(0.044, 0.078, 0.020), vec3(0.076, 0.125, 0.030), crown);
                vec3  canCol  = canBase * mix(vec3(1.06, 0.96, 0.82), vec3(0.82, 1.08, 0.78), lush);
                f.albedo      = mix(f.albedo, canCol, cluster);
                f.roughness   = mix(f.roughness, 0.88, cluster);
            }
        }
        return f;
    }
    if (biome == BIOME_JUNGLE) {
        PbrSample f = SamplePlanarPbr(texArr, MAT_FOREST, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
        f.albedo *= mix(vec3(0.76, 0.98, 0.68), vec3(0.54, 1.12, 0.44), lush);
        float leafW       = smoothstep(0.32, 0.78, macro) * 0.56;
        float leafTexFade = 1.0 - smoothstep(65.0, 105.0, distMeters);
        float leafTexW    = leafW * leafTexFade;
        if (leafTexW > 0.04) {
            PbrSample l = SamplePlanarPbr(texArr, MAT_LEAVES, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 0.9, distMeters, normalStrength);
            l.albedo *= vec3(0.54, 0.72, 0.42);
            f = BlendPbrHeight(f, l, leafTexW, 0.28);
        }
        float leafTintW = leafW * (1.0 - leafTexFade);
        if (leafTintW > 0.01) {
            f.albedo    = mix(f.albedo, f.albedo * vec3(0.74, 0.78, 0.56), leafTintW * 0.55);
            f.roughness = mix(f.roughness, 0.90, leafTintW * 0.35);
        }
        float canopyShadeJ = smoothstep(0.24, 0.74, PbrValueNoise(absXZ * 0.011) * 0.68 + PbrValueNoise(absXZ * 0.029 + vec2(37.2, -19.4)) * 0.32);
        f.albedo *= mix(1.0, 0.60, canopyShadeJ * 0.85);
        if (distMeters > 1550.0) {
            float canopyT = smoothstep(1550.0, 2450.0, distMeters) * (1.0 - smoothstep(0.26, 0.46, 1.0 - surfN.y));
            if (canopyT > 0.01) {
                float crown   = PbrValueNoise(absXZ * 0.065);
                float grove   = PbrValueNoise(absXZ * 0.015 + vec2(11.3, -7.1));
                float cluster = smoothstep(0.20, 0.70, grove * 0.60 + crown * 0.40) * canopyT * 0.60;
                vec3  canBase = mix(vec3(0.042, 0.086, 0.022), vec3(0.074, 0.135, 0.034), crown);
                vec3  canCol  = canBase * mix(vec3(1.06, 0.98, 0.82), vec3(0.80, 1.10, 0.78), lush);
                f.albedo      = mix(f.albedo, canCol, cluster);
                f.roughness   = mix(f.roughness, 0.86, cluster);
            }
        }
        return f;
    }
    if (biome == BIOME_SWAMP) {
        PbrSample mud = SamplePlanarPbr(texArr, MAT_MUD, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 0.9, distMeters, normalStrength);
        float grsW    = 0.25 + 0.50 * macro;
        if (grsW > 0.04) {
            PbrSample grs = SamplePlanarPbr(texArr, MAT_GRASS, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
            grs.albedo *= vec3(0.70, 0.84, 0.52);
            return BlendPbrHeight(mud, grs, grsW, 0.25);
        }
        return mud;
    }
    if (biome == BIOME_HIGH_MOUNTAIN) {
        PbrSample scree = SamplePlanarPbr(texArr, MAT_ROCK_SCREE, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize * 1.25, distMeters, normalStrength);
        return scree;
    }
    // Plains : équilibre organique entre prairies verdoyantes (Europe) et savane safari dorée
    PbrSample gr    = SamplePlanarPbr(texArr, MAT_GRASS, absXZ, dPosX_xz, dPosY_xz, surfN, tileSize, distMeters, normalStrength);
    vec3 safariTint = mix(vec3(0.96, 0.90, 0.68), vec3(1.08, 0.94, 0.62), smoothstep(0.42, 0.85, macro));
    vec3 lushTint   = mix(vec3(0.56, 1.08, 0.38), vec3(0.68, 1.16, 0.46), smoothstep(0.30, 0.78, macro));
    gr.albedo *= mix(safariTint, lushTint, lush);
    // Micro-grain herbe lointain (80..450 m) pour fondre la bordure de l'anneau d'herbe 3D
    float grTurfFade = smoothstep(80.0, 220.0, distMeters) * (1.0 - smoothstep(380.0, 520.0, distMeters));
    if (grTurfFade > 0.01) {
        float gGrain = PbrValueNoise(absXZ * 0.45) * 0.6 + PbrValueNoise(absXZ * 1.20) * 0.4;
        gr.albedo *= mix(1.0, mix(0.86, 1.12, gGrain), grTurfFade * 0.52);
    }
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

    vec2  originShift = vec2(uEnv.originChunk.xy) * CHUNK_SIZE_METERS;
    vec3  absPos      = worldPos + vec3(originShift.x, 0.0, originShift.y);
    float macro       = TerrainMacroFbm(absPos.xz * 0.35);

    float slope       = 1.0 - N.y;
    float cliffMask   = smoothstep(0.24, 0.45, slope);
    ivec2 bhSize      = textureSize(biomeHydro, 0);
    int   centerBiome = BiomeAt(biomeHydro, ivec2(clamp(uv, 0.0, 0.9999) * vec2(bhSize)));

    float ridgeMask  = 0.0;
    float hollowMask = 0.0;
    PbrSample ground;

    if (cliffMask >= 0.995) {
        // Voie rapide falaise pure : évite sol de biome, courbure, warp et sol rocheux recouverts à 100 %
        ground = SampleTriplanarPbr(texArr, MAT_ROCK_CLIFF, absPos, dPosX, dPosY, N, tileSize * 1.35, distMeters, normalStrength);
        ground.albedo *= mix(vec3(0.84, 0.85, 0.88), vec3(1.12, 1.05, 0.96), macro);
    } else {
        // 1. Courbure locale du terrain (±3 m, désactivée au-delà de 130 m) -> creux sombres & arêtes pierreuses
        float curvFade = 1.0 - smoothstep(80.0, 130.0, distMeters);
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
        vec4 g  = textureGather(biomeHydro, uv, 0);
        int  b0 = clamp(int(floor(g.w + 0.5)), 0, 7);
        int  b1 = clamp(int(floor(g.z + 0.5)), 0, 7);
        int  b2 = clamp(int(floor(g.x + 0.5)), 0, 7);
        int  b3 = clamp(int(floor(g.y + 0.5)), 0, 7);

        float lush = TerrainLushFactor(absPos.xz, min(riverSdf, marshSdf));
        ground = SampleBiomeGroundPbr(texArr, b0, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize, distMeters, normalStrength, macro, lush);
        if (b1 != b0 || b2 != b0 || b3 != b0) {
            vec2  f        = fract(uv * vec2(bhSize) - 0.5);
            int   secBiome = b0;
            float secW     = 0.0;
            float w1       = f.x * (1.0 - f.y);
            float w2       = (1.0 - f.x) * f.y;
            float w3       = f.x * f.y;
            if (b1 != b0 && w1 > secW) { secBiome = b1; secW = w1; }
            if (b2 != b0 && w2 > secW) { secBiome = b2; secW = w2; }
            if (b3 != b0 && w3 > secW) { secBiome = b3; secW = w3; }
            if (secW > 0.02) {
                PbrSample alt = SampleBiomeGroundPbr(texArr, secBiome, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize, distMeters, normalStrength, macro, lush);
                ground = BlendPbrHeight(ground, alt, secW, heightBlendDepth);
            }
        }

        // Lissage organique ±9 m sur les frontières de biomes (coupé au-delà de 320 m)
        float warpFade = 1.0 - smoothstep(220.0, 320.0, distMeters);
        if (warpFade > 0.01) {
            float macroJitter  = TerrainMacroFbm(absPos.xz * 0.35 + vec2(31.7, -19.4));
            vec2  warpBiomeOff = vec2(macro - 0.5, macroJitter - 0.5) * (18.0 / CHUNK_SIZE_METERS);
            vec2  biomeUvWarp  = clamp(uv + warpBiomeOff, vec2(0.002), vec2(0.998));
            int   warpBiome    = BiomeAt(biomeHydro, ivec2(biomeUvWarp * vec2(bhSize)));
            if (warpBiome >= 0 && warpBiome != b0 && warpBiome != b1 && warpBiome != b2 && warpBiome != b3) {
                PbrSample warpAlt = SampleBiomeGroundPbr(texArr, warpBiome, absPos.xz, dPosX.xz, dPosY.xz,
                                                         N, tileSize, distMeters, normalStrength, macro, lush);
                ground = BlendPbrHeight(ground, warpAlt, 0.45 * warpFade, heightBlendDepth);
            }
        }

        ground.albedo *= mix(1.06, 0.84, moisture);

        // Variation macro monde (220 m + 66 m) et micro-ondulations de normale sur les collines lointaines
        float macroBig   = PbrValueNoise(absPos.xz * 0.0045 + vec2(5.1, -11.7));
        float macroMid   = PbrValueNoise(absPos.xz * 0.015  + vec2(-17.3, 23.9));
        float macroMix   = macroBig * 0.62 + macroMid * 0.38;
        float macroBoost = 0.85;
        vec3  macroTint  = mix(vec3(0.84, 0.88, 0.86), vec3(1.14, 1.10, 0.96), macroMix);
        ground.albedo   *= mix(vec3(1.0), macroTint, macroBoost);
        if (distMeters > 80.0 && N.y > 0.72) {
            float mgx = PbrValueNoise(absPos.xz * 0.025 + vec2(0.5, 0.0)) - PbrValueNoise(absPos.xz * 0.025 - vec2(0.5, 0.0));
            float mgz = PbrValueNoise(absPos.xz * 0.025 + vec2(0.0, 0.5)) - PbrValueNoise(absPos.xz * 0.025 - vec2(0.0, 0.5));
            float hillW = smoothstep(80.0, 260.0, distMeters) * smoothstep(0.72, 0.95, N.y) * normalStrength;
            ground.worldNormal = normalize(ground.worldNormal - vec3(mgx, 0.0, mgz) * (0.45 * hillW));
        }

        // 3. Pentes intermédiaires & arêtes -> vraie texture PBR MAT_ROCKY_SOIL à toutes distances
        float soilMask = clamp(smoothstep(0.14, 0.30, slope) + 0.25 * ridgeMask, 0.0, 1.0);
        if (soilMask > 0.02 && centerBiome != BIOME_HIGH_MOUNTAIN && cliffMask < 0.96) {
            PbrSample rSoil = SamplePlanarPbr(texArr, MAT_ROCKY_SOIL, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize * 1.15, distMeters, normalStrength);
            ground = BlendPbrHeight(ground, rSoil, soilMask, heightBlendDepth);
        }

        // 4. Falaises & fortes pentes -> projection triplanaire sur rock_ground
        if (cliffMask > 0.02) {
            PbrSample cliff = SampleTriplanarPbr(texArr, MAT_ROCK_CLIFF, absPos, dPosX, dPosY, N, tileSize * 1.35, distMeters, normalStrength);
            cliff.albedo *= mix(vec3(0.84, 0.85, 0.88), vec3(1.12, 1.05, 0.96), macro);
            ground = BlendPbrHeight(ground, cliff, cliffMask, heightBlendDepth);
        }
    }

    // 5. Hydrologie : lit boueux / caillouteux & berges humides (vraie texture PBR à toutes distances)
    float waterSdf = min(riverSdf, marshSdf);
    float bedMask  = 1.0 - smoothstep(-0.5, 1.1, waterSdf);
    if (bedMask > 0.02) {
        int       bedMat = (centerBiome == BIOME_HIGH_MOUNTAIN || slope > 0.18) ? MAT_ROCK_SCREE : MAT_MUD;
        PbrSample bedPbr = SamplePlanarPbr(texArr, bedMat, absPos.xz, dPosX.xz, dPosY.xz, N, tileSize * 0.85, distMeters, normalStrength);
        ground = BlendPbrHeight(ground, bedPbr, bedMask, heightBlendDepth * 0.8);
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

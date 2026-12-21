// shaders/world/world_noise.glsl                                       [DEV 1]
// Primitives de bruit (Perlin, dérivées analytiques, fBm rotatif, crêtes alpines, domain warp).
#ifndef ENV_WORLD_NOISE_GLSL
#define ENV_WORLD_NOISE_GLSL

vec2 hash22(vec2 p) {
    p = p + float(uSeed) * 0.1337;
    vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy) * 2.0 - 1.0;
}

float perlin(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(dot(hash22(i + vec2(0.0, 0.0)), f - vec2(0.0, 0.0)),
            dot(hash22(i + vec2(1.0, 0.0)), f - vec2(1.0, 0.0)), u.x),
        mix(dot(hash22(i + vec2(0.0, 1.0)), f - vec2(0.0, 1.0)),
            dot(hash22(i + vec2(1.0, 1.0)), f - vec2(1.0, 1.0)), u.x),
        u.y
    );
}

// Perlin C2 avec dérivées analytiques : vec3(valeur, d/dx, d/dy)
vec3 perlinGrad(vec2 p) {
    vec2 i  = floor(p);
    vec2 f  = fract(p);
    vec2 u  = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);

    vec2 g00 = hash22(i + vec2(0.0, 0.0));
    vec2 g10 = hash22(i + vec2(1.0, 0.0));
    vec2 g01 = hash22(i + vec2(0.0, 1.0));
    vec2 g11 = hash22(i + vec2(1.0, 1.0));

    float a = dot(g00, f - vec2(0.0, 0.0));
    float b = dot(g10, f - vec2(1.0, 0.0));
    float c = dot(g01, f - vec2(0.0, 1.0));
    float d = dot(g11, f - vec2(1.0, 1.0));

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    vec2 grad = g00 + (g10 - g00) * u.x + (g01 - g00) * u.y
              + (g00 - g10 - g01 + g11) * (u.x * u.y)
              + vec2(k1 + k3 * u.y, k2 + k3 * u.x) * du;
    return vec3(val, grad);
}

// fBm rotatif (37° par octave pour casser toute symétrie de grille)
float fbmSmooth(vec2 p, int octs) {
    float sum  = 0.0;
    float amp  = 0.5;
    float norm = 0.0;
    const mat2 rot = mat2(0.7986, -0.6018, 0.6018, 0.7986);
    for (int i = 0; i < octs; ++i) {
        sum  += perlin(p) * amp;
        norm += amp;
        p     = (rot * p) * uLacunarity;
        amp  *= uGain;
    }
    return sum / max(norm, 1e-4);
}

// Band-limiting : atténue une octave dont la longueur d'onde (m) approche la taille d'un texel.
// Plein effet dès 3 texels (LOD 0 : 3 m -> aucune différence visible), nul sous 1.5 texel.
float octaveBandFade(float wavelengthMeters) {
    float ts = chunkTexelSize();
    return smoothstep(ts * 1.5, ts * 3.0, wavelengthMeters);
}

// fBm rotatif band-limité : `wavelength` = longueur d'onde (m) de la 1re octave. Les octaves plus fines que
// la grille du chunk (LOD 1 / 2) sont coupées sans changer la normalisation -> le relief basse fréquence
// reste identique d'un LOD à l'autre. Identique à fbmSmooth au LOD 0 pour les longueurs d'onde > 3 m.
float fbmScaled(vec2 p, int octs, float wavelength) {
    float sum  = 0.0;
    float amp  = 0.5;
    float norm = 0.0;
    const mat2 rot = mat2(0.7986, -0.6018, 0.6018, 0.7986);
    for (int i = 0; i < octs; ++i) {
        float fade = octaveBandFade(wavelength);
        if (fade > 0.001) sum += perlin(p) * amp * fade;
        norm       += amp;
        p           = (rot * p) * uLacunarity;
        amp        *= uGain;
        wavelength /= uLacunarity;
    }
    return sum / max(norm, 1e-4);
}

// Hybride : grandes crêtes Ridged nettes sur les premières octaves -> FBM doux sur les hautes octaves.
float ridgedMultifractal(vec2 p, int octs, float ridgeGain, float baseWavelength, out vec2 gradAcc) {
    const mat2  rotStep   = mat2(0.7986, -0.6018, 0.6018, 0.7986);
    const float texelSize = chunkTexelSize();

    float sharp    = clamp((uRidgeSharpness - 0.3) / 1.7, 0.0, 1.0);
    float epsS     = mix(0.022, 0.0025, sharp);
    float expR     = mix(1.20, 1.75, sharp);

    mat2  rotAcc     = mat2(1.0);
    float sum        = 0.0;
    float norm       = 0.0;
    float amp        = 1.0;
    float weight     = 1.0;
    float wavelength = baseWavelength;
    gradAcc          = vec2(0.0);

    for (int i = 0; i < octs; ++i) {
        // Anti-aliasing : évite le bruit plus fin que la grille sans déplacer la moyenne d'altitude
        float aaFade = (i == 0) ? 1.0 : smoothstep(texelSize * 1.6, texelSize * 3.5, wavelength);
        if (i < 3) {
            if (aaFade <= 0.001) break;
        } else if (aaFade <= 0.001) {
            float ridgeMixPre  = 1.0 - smoothstep(2.0, 4.2, float(i));
            float slopeDampPre = 1.0 / (1.0 + 0.08 * dot(gradAcc, gradAcc));
            float effWeightPre = mix(1.0, weight, ridgeMixPre);
            sum        += (0.5 * effWeightPre * slopeDampPre) * amp;
            norm       += amp;
            amp        *= (ridgeGain * 0.72);
            wavelength /= uLacunarity;
            continue;
        }

        vec3  pg = perlinGrad(p);
        float v  = pg.x;

        // Crêtes actives sur les 3–4 premières octaves (arêtes secondaires nettes) avant passage au FBM
        float ridgeMix = 1.0 - smoothstep(2.0, 4.2, float(i));

        // 1. Composante Ridged paramétrable (epsS petit = crête acérée, expR = flancs concaves)
        float s         = sqrt(v * v + epsS);
        float r         = clamp(1.0 - s * 1.12, 0.0, 1.0);
        float ridgeVal  = pow(r, expR);
        float dRidge    = (r > 1e-4) ? (-1.12 * expR * pow(r, max(expR - 1.0, 0.01)) * (v / s)) : 0.0;

        // 2. Composante FBM douce (micro-aspérités continues sans pics artificiels)
        float smoothVal = clamp(v * 0.65 + 0.5, 0.0, 1.0);
        float dSmooth   = 0.65;

        float n  = mix(smoothVal, ridgeVal, ridgeMix);
        float dn = mix(dSmooth, dRidge, ridgeMix);

        gradAcc += transpose(rotAcc) * (dn * pg.yz) * aaFade;
        float slopeDamp = 1.0 / (1.0 + 0.08 * dot(gradAcc, gradAcc));

        float effWeight = mix(1.0, weight, ridgeMix);
        float signal    = n * effWeight * slopeDamp;

        weight = clamp(ridgeVal * 1.50, 0.25, 1.0);

        if (i < 3) {
            sum  += signal * aaFade * amp;
            norm += amp * aaFade;
        } else {
            float expectedSig = 0.5 * effWeight * slopeDamp;
            sum  += mix(expectedSig, signal, aaFade) * amp;
            norm += amp;
        }
        p           = (rotStep * p) * uLacunarity;
        rotAcc      = rotStep * rotAcc;
        amp        *= (i < 3) ? ridgeGain : (ridgeGain * 0.72);
        wavelength /= uLacunarity;
    }
    return sum / max(norm, 1e-4);
}

// Érosion hydraulique analytique par ondelettes cellulaires orientées (dendritique + ravines en V).
// slopeGrad : vecteur vers le haut de la pente ; outRidgeMask : 1 sur arêtes d'interfluve, 0 dans les ravines.
float analyticalErosion(vec2 worldPos, vec2 slopeGrad, float baseWavelength, int octs, out float outRidgeMask) {
    float total      = 0.0;
    float totalNorm  = 0.0;
    float amp        = 1.0;
    float wl         = max(baseWavelength, 8.0);
    vec2  erosionGrad = vec2(0.0);

    for (int o = 0; o < octs; ++o) {
        float fade = octaveBandFade(wl);
        if (fade <= 0.001) break;

        // Chaque octave fine suit à la fois la grande pente et le gradient des ravines parentes (arborescence)
        vec2  effSlope = slopeGrad + erosionGrad * 0.45;
        float gLen     = length(effSlope);
        vec2  flowDir  = (gLen > 1e-5) ? (effSlope / gLen) : vec2(1.0, 0.0);
        vec2  across   = vec2(-flowDir.y, flowDir.x);

        vec2 q  = worldPos / wl + vec2(3.7 * float(o), 9.1 * float(o));
        vec2 ip = floor(q);
        vec2 fp = fract(q);

        float octVal  = 0.0;
        vec2  octGrad = vec2(0.0);

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec2 cell = ip + vec2(float(dx), float(dy));
                vec2 jit  = hash22(cell + vec2(17.3, 41.9)) * 0.30;
                vec2 d    = (vec2(float(dx), float(dy)) + 0.5 + jit) - fp;
                float r2  = dot(d, d);
                if (r2 < 1.0) {
                    float t  = 1.0 - r2;
                    float w  = t * t;
                    vec2  dw = 4.0 * t * d;  // d(w)/dq

                    vec2  h     = hash22(cell + vec2(53.1, 11.7));
                    vec2  dirO  = normalize(across + flowDir * (0.22 * h.x));
                    float kFreq = 4.2 + 1.4 * abs(h.y);
                    float ph    = dot(d, dirO) * kFreq + h.y * 1.6;
                    float cph   = cos(ph);
                    float sph   = sin(ph);
                    // Profil asymétrique : ravine en V étroite (-1.25), interfluve convexe (+0.75)
                    float prof      = cph - 0.25 * (2.0 * cph * cph - 1.0);
                    float dprof_dph = sph * (cph - 1.0);

                    octVal  += w * prof;
                    octGrad += (dw * prof + w * dprof_dph * (-kFreq * dirO)) / wl;
                }
            }
        }

        total       += octVal * 0.65 * amp * fade;
        totalNorm   += amp;
        erosionGrad += octGrad * 0.65 * amp * fade * wl * 0.35;
        wl          *= 0.52;
        amp         *= 0.48;
    }

    float normVal = total / max(totalNorm, 1e-4);
    outRidgeMask  = clamp(normVal * 0.5 + 0.5, 0.0, 1.0);
    return normVal;
}

// Rebord rocheux / strates géologiques fracturées (asymétriques, warpées).
float fracturedStrata(float h, vec2 worldPos, float scaleMeters) {
    float s = max(scaleMeters, 4.0);
    float warp = perlin(worldPos / 420.0) * 1.35 + fbmScaled(worldPos / 95.0, 2, 95.0) * 0.45;
    float phase = h / s + warp;
    float frac  = fract(phase);
    float ledge = smoothstep(0.18, 0.42, frac) - 0.5 * smoothstep(0.65, 0.96, frac);
    return ledge - 0.25;
}

// À appeler UNE seule fois par texel (terrain_fbm.comp) puis à passer aux fonctions de relief.
vec2 warpCoords(vec2 worldPos) {
    if (uDomainWarp <= 0.001) return worldPos;
    float safeWarp = min(uDomainWarp, uMountainScale * 0.22);
    vec2 q = worldPos / uMountainScale;
    vec2 offset = vec2(fbmScaled(q + vec2(5.2, 1.3), 3, uMountainScale), fbmScaled(q + vec2(1.7, 9.2), 3, uMountainScale));
    return worldPos + offset * safeWarp;
}

float smoothTerrace(float x, float sharpness) {
    float f = floor(x);
    float r = fract(x);
    return f + smoothstep(0.5 - sharpness, 0.5 + sharpness, r);
}

// Smooth maximum (polynomial C1) : évite les cassures d'arête (C0) et tables plates dues à max().
float smoothMax(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / max(k, 1e-5);
    return max(a, b) + h * h * k * 0.25;
}

// Compression douce dans (0, 1) centrée en 0.5 (dérivée 0.5 en x=0) : remplace clamp(n * s + 0.5, 0, 1)
// sans écrêter les sommets/creux en plateaux plats artificiels.
float softUnit(float x) {
    return 0.5 + 0.5 * (x / sqrt(1.0 + x * x));
}

#endif  // ENV_WORLD_NOISE_GLSL

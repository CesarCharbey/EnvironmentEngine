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

// Hybride : grandes crêtes Ridged sur les premières octaves -> FBM doux continu sur les hautes octaves.
float ridgedMultifractal(vec2 p, int octs, float ridgeGain, float baseWavelength, out vec2 gradAcc) {
    const mat2  rotStep   = mat2(0.7986, -0.6018, 0.6018, 0.7986);
    const float texelSize = chunkTexelSize();

    mat2  rotAcc     = mat2(1.0);
    float sum        = 0.0;
    float norm       = 0.0;
    float amp        = 1.0;
    float weight     = 1.0;
    float wavelength = baseWavelength;
    gradAcc          = vec2(0.0);

    for (int i = 0; i < octs; ++i) {
        // Anti-aliasing : évite le bruit plus fin que la grille du chunk
        float aaFade = (i == 0) ? 1.0 : smoothstep(texelSize * 3.0, texelSize * 12.0, wavelength);
        if (aaFade <= 0.001) break;

        vec3  pg = perlinGrad(p);
        float v  = pg.x;

        // Transition progressive : 1.0 = Ridged (octaves 0..1), 0.0 = FBM doux (octaves 4..10)
        float ridgeMix = 1.0 - smoothstep(1.5, 3.5, float(i));

        // 1. Composante Ridged (exposant doux 1.35 comme ta capture de référence)
        float s         = sqrt(v * v + 0.015);
        float r         = clamp(1.0 - s * 1.10, 0.0, 1.0);
        float ridgeVal  = pow(r, 1.35);
        float dRidge    = (r > 1e-4) ? (-1.485 * pow(r, 0.35) * (v / s)) : 0.0;

        // 2. Composante FBM douce (détails continus sans pics pointus)
        float smoothVal = clamp(v * 0.65 + 0.5, 0.0, 1.0);
        float dSmooth   = 0.65;

        float n  = mix(smoothVal, ridgeVal, ridgeMix);
        float dn = mix(dSmooth, dRidge, ridgeMix);

        gradAcc += transpose(rotAcc) * (dn * pg.yz) * aaFade;
        float slopeDamp = 1.0 / (1.0 + 0.10 * dot(gradAcc, gradAcc));

        // Le weight ne concentre que les grandes crêtes, jamais les hautes octaves
        float effWeight = mix(1.0, weight, ridgeMix);
        float signal    = n * effWeight * slopeDamp;

        weight = clamp(ridgeVal * 1.45, 0.25, 1.0);

        sum        += signal * aaFade * amp;
        norm       += amp;
        p           = (rotStep * p) * uLacunarity;
        rotAcc      = rotStep * rotAcc;
        amp        *= (i < 2) ? ridgeGain : (ridgeGain * 0.62);
        wavelength /= uLacunarity;
    }
    return sum / max(norm, 1e-4);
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

#endif  // ENV_WORLD_NOISE_GLSL

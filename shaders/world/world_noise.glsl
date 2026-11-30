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

// Grandes crêtes alpines (style 5cc2857 avec dérivées analytiques pour l'érosion des flancs).
// Retourne une valeur normalisée dans [0, 1] et accumule le gradient dans gradAcc.
float ridgedMultifractal(vec2 p, int octs, float ridgeGain, out vec2 gradAcc) {
    const mat2 rotStep = mat2(0.7986, -0.6018, 0.6018, 0.7986);
    mat2  rotAcc = mat2(1.0);
    float sum    = 0.0;
    float norm   = 0.0;
    float amp    = 1.0;
    float weight = 1.0;
    gradAcc      = vec2(0.0);

    for (int i = 0; i < octs; ++i) {
        vec3  pg  = perlinGrad(p);
        float v   = pg.x;
        // Pli marqué mais sans singularité C0 (sqrt(v^2 + 0.004)) mis au carré comme 5cc2857
        float s   = sqrt(v * v + 0.004);
        float r   = clamp(1.0 - s * 1.08, 0.0, 1.0);
        float n   = r * r;
        float dn  = (r > 0.0) ? (-2.16 * r * (v / s)) : 0.0;

        gradAcc += transpose(rotAcc) * (dn * pg.yz);
        float slopeDamp = 1.0 / (1.0 + 0.08 * dot(gradAcc, gradAcc));

        float signal = n * weight * slopeDamp;
        weight = clamp(signal * 1.6 + 0.2, 0.25, 1.0);

        sum    += signal * amp;
        norm   += amp;
        p       = (rotStep * p) * uLacunarity;
        rotAcc  = rotStep * rotAcc;
        amp    *= ridgeGain;
    }
    return sum / max(norm, 1e-4);
}

vec2 warpCoords(vec2 worldPos) {
    if (uDomainWarp <= 0.001) return worldPos;
    vec2 q = worldPos / uMountainScale;
    vec2 offset = vec2(fbmSmooth(q + vec2(5.2, 1.3), 3), fbmSmooth(q + vec2(1.7, 9.2), 3));
    return worldPos + offset * uDomainWarp;
}

float smoothTerrace(float x, float sharpness) {
    float f = floor(x);
    float r = fract(x);
    return f + smoothstep(0.5 - sharpness, 0.5 + sharpness, r);
}

#endif  // ENV_WORLD_NOISE_GLSL

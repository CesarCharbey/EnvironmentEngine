#version 460 core
//  shaders/render/cave_water.frag                                      [DEV 2]
//  Shading de l'eau à l'intérieur des tunnels 3D : réfraction, Beer-Lambert, vaguelettes advectées,
//  réflexion SSR + ambiante souterraine assombrie selon skyVis, et fondu progressif au portail.
#include "common/global_ubo.glsl"
#include "render/atmo_common.glsl"
#include "render/sky_lighting.glsl"
#include "render/voxel_common.glsl"
#include "render/surface_lighting.glsl"
#include "render/ocean_common.glsl"

in VS_OUT {
    vec3  worldPos;
    vec2  x0;
    vec2  flow;
    float skyVis;
    float portal;
} fsIn;

layout(location = 0) out vec4 oColor;

layout(binding = TEX_OceanDisplacement) uniform sampler2DArray uOceanMaps;
layout(binding = TEX_SceneColor)        uniform sampler2D      uSceneCopy;

const float kWaterF0 = 0.02;

vec4 OceanSlopes(vec2 xz, vec2 dx0, vec2 dy0, int c0, int c1) {
    vec4 s = vec4(0.0);
    for (int c = c0; c <= c1; ++c) {
        float invL = 1.0 / uWater.cascadeSize[c];
        s += textureGrad(uOceanMaps, OceanUv(xz, c, OCEAN_CASCADES), dx0 * invL, dy0 * invL);
    }
    return s;
}

vec3 SlopesToNormal(vec4 s, float strength) {
    vec2 g = s.xy * strength / max(vec2(1.0) + s.zw * strength, vec2(0.2));
    return normalize(vec3(-g.x, 1.0, -g.y));
}

float OceanFilteredSlopeVariance(float footprint, int c0, int c1) {
    float v = 0.0;
    for (int c = c0; c <= c1; ++c) {
        float L     = uWater.cascadeSize[c];
        float texel = L / float(uOceanN);
        v += uWater.slopeVariance[c] * smoothstep(texel, 0.25 * L, footprint);
    }
    return v;
}

vec4 TraceScreenReflection(vec3 P, vec3 R, float distToCam) {
    int   steps   = int(mix(12.0, 8.0, clamp(distToCam / 450.0, 0.0, 1.0)));
    float maxDist = clamp(2.0 * distToCam + 80.0, 60.0, 500.0);
    vec4  c0 = uEnv.viewProj * vec4(P, 1.0);
    vec4  c1 = uEnv.viewProj * vec4(P + R * maxDist, 1.0);
    if (c1.w < 0.05) c1 = mix(c0, c1, (c0.w - 0.05) / max(c0.w - c1.w, 1e-6));

    float fPrev = 0.0;
    for (int i = 0; i < steps; ++i) {
        float f  = pow((float(i) + 1.0) / float(steps), 1.6);
        vec4  c  = mix(c0, c1, f);
        vec2  uv = c.xy / c.w * 0.5 + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
        float d = textureLod(uGDepth, uv, 0.0).r;
        if (!envIsSky(d)) {
            float behind    = c.w - envLinearDepth(d);
            float thickness = max(0.5, 0.025 * c.w);
            if (behind > 0.0 && behind < thickness) {
                float lo = fPrev, hi = f;
                for (int r = 0; r < 2; ++r) {
                    float m  = 0.5 * (lo + hi);
                    vec4  cm = mix(c0, c1, m);
                    vec2  um = cm.xy / cm.w * 0.5 + 0.5;
                    float dm = textureLod(uGDepth, um, 0.0).r;
                    if (!envIsSky(dm) && cm.w > envLinearDepth(dm)) hi = m; else lo = m;
                }
                vec4 ch = mix(c0, c1, hi);
                uv = ch.xy / ch.w * 0.5 + 0.5;
                vec2  edge = min(uv, 1.0 - uv);
                float conf = smoothstep(0.0, 0.08, min(edge.x, edge.y)) * (1.0 - smoothstep(0.6, 1.0, hi))
                           * (1.0 - smoothstep(0.5, 1.0, behind / thickness));
                return vec4(textureLod(uSceneCopy, uv, 0.0).rgb, conf);
            }
        }
        fPrev = f;
    }
    return vec4(0.0);
}

void main() {
    vec3  P         = fsIn.worldPos;
    vec2  screenUv  = gl_FragCoord.xy * uEnv.viewportSize.zw;
    vec2  dx0       = dFdx(fsIn.x0);
    vec2  dy0       = dFdy(fsIn.x0);
    float footprint = length(abs(dx0) + abs(dy0));
    float footMax   = max(length(dx0), length(dy0));
    float t         = envTime();

    float skyVis    = clamp(fsIn.skyVis, 0.0, 1.0);
    float caveShade = 1.0 - skyVis;
    float portalAlpha = smoothstep(0.09, 0.18, fsIn.portal);
    if (portalAlpha <= 0.002) discard;

    // Vaguelettes advectées le long du courant (deux phases)
    const float kPeriod = 2.0;
    vec2  flow  = fsIn.flow * uWater.riverParams.x;
    float ph0   = fract(t / kPeriod), ph1 = fract(t / kPeriod + 0.5);
    float blend = abs(2.0 * ph0 - 1.0);
    vec4  s0    = OceanSlopes(fsIn.x0 - flow * ph0 * kPeriod, dx0, dy0, 1, 2);
    vec4  s1    = OceanSlopes(fsIn.x0 - flow * ph1 * kPeriod + vec2(3.7, 1.9), dx0, dy0, 1, 2);
    float speed    = length(flow);
    float strength = uWater.riverParams.y * mix(0.35, 1.0, smoothstep(0.1, 1.5, speed));
    vec3  N        = SlopesToNormal(mix(s0, s1, blend), strength);

    vec3  cam    = envCameraPosition();
    vec3  toCam  = cam - P;
    float dist   = length(toCam);
    vec3  V      = toCam / max(dist, 1e-4);
    vec3  rayDir = -V;
    if (dot(N, V) < 0.02) N = normalize(N + V * (0.02 - dot(N, V)));
    float NoV = max(dot(N, V), 1e-4);

    float roughness = mix(0.025, 0.06, smoothstep(0.015, 0.05, footprint));
    float lostVar   = OceanFilteredSlopeVariance(footMax, 1, 2) * uWater.riverParams.y * uWater.riverParams.y;
    float alpha     = sqrt(clamp(roughness * roughness * roughness * roughness + 2.0 * lostVar, 0.0, 1.0));
    roughness       = sqrt(alpha);

    Surface s;
    s.albedo = vec3(0.0); s.diffuseColor = vec3(0.0); s.f0 = vec3(kWaterF0);
    s.roughness = roughness; s.alpha = alpha; s.metal = 0.0; s.ao = 1.0; s.N = N;

    vec3  sunDir  = normalize(envSunDirection());
    vec3  moonDir = normalize(envMoonDirection());
    float noise   = InterleavedGradientNoise(gl_FragCoord.xy);
    vec3  up      = vec3(0.0, 1.0, 0.0);
    float caveDirectVis = 1.0 - smoothstep(0.05, 0.50, caveShade);

    float sunShadow = 0.0, moonShadow = 0.0;
    if (sunDir.y > -0.01 && caveDirectVis > 0.001) {
        if (uCsmAvailable && dot(sunDir, uCsmLightDir) > 0.99 && dist <= uLight.csmSplits.z * 1.1) {
            sunShadow = CascadedShadow(P, up, sunDir, dist, noise);
        } else {
            sunShadow = HeightfieldShadow(P + up * 0.15, sunDir, noise);
        }
        if (sunShadow > 0.0) sunShadow = min(sunShadow, TerrainMacroShadow(P + up * 0.5, sunDir, 1.0));
        sunShadow *= caveDirectVis;
    }
    if (moonDir.y > -0.01 && sunDir.y < 0.05 && caveDirectVis > 0.001) {
        if (uCsmAvailable && dot(moonDir, uCsmLightDir) > 0.99 && dist <= uLight.csmSplits.z * 1.1) {
            moonShadow = CascadedShadow(P, up, moonDir, dist, noise);
        } else {
            moonShadow = HeightfieldShadow(P + up * 0.15, moonDir, noise);
        }
        if (moonShadow > 0.0) moonShadow = min(moonShadow, TerrainMacroShadow(P + up * 0.5, moonDir, 1.0));
        moonShadow *= caveDirectVis;
    }
    vec3 sunE  = SunIlluminanceTOA()  * LightTransmittance(P.y, sunDir, SunAngularRadius())  * CloudShadow(P, sunDir)  * uSunScale;
    vec3 moonE = MoonIlluminanceTOA() * LightTransmittance(P.y, moonDir, MoonAngularRadius()) * CloudShadow(P, moonDir) * uMoonScale;
    vec3 specDirect = DirectLight(s, V, sunDir, sunE * sunShadow) + DirectLight(s, V, moonDir, moonE * moonShadow);

    // Réflexion de l'environnement (voûte sombre à l'intérieur, ciel uniquement près du portail)
    vec3 R = reflect(rayDir, N);
    R.y    = abs(R.y) + 1e-3;
    R      = normalize(R);
    vec3 skyEnv = uIblAvailable
                ? textureLod(uIblPrefiltered, R, roughness * float(textureQueryLevels(uIblPrefiltered) - 1)).rgb
                : SkyLuminanceAbove(R);
    vec3 caveVaultEnv = SkyAverage() * vec3(0.12, 0.15, 0.21);
    vec3 env          = mix(skyEnv, caveVaultEnv, smoothstep(0.10, 0.70, caveShade));

    if (uWater.riverParams.w > 0.5 && uGBufferAvailable && dist < 450.0 && roughness <= 0.35) {
        vec3 Rs = normalize(reflect(rayDir, normalize(mix(N, up, 0.6))));
        if (Rs.y > 0.0 && Rs.y < 0.6) {
            vec4 ssr = TraceScreenReflection(P, Rs, dist);
            env = mix(env, ssr.rgb, ssr.a * 0.85);
        }
    }
    env *= uIblScale;
    vec2 brdf     = uIblAvailable ? texture(uIblBrdfLut, vec2(NoV, roughness)).rg : EnvBrdfApprox(NoV, roughness);
    vec3 specEnvW = vec3(kWaterF0) * brdf.x + brdf.y;

    // Transmission / réfraction du lit rocheux souterrain
    float gd      = uGBufferAvailable ? textureLod(uGDepth, screenUv, 0.0).r : 0.0;
    vec3  bottomP = envIsSky(gd) ? cam + rayDir * 1.0e5 : envWorldPosFromDepth(screenUv, gd);
    float thick   = max(length(bottomP - cam) - dist, 0.0);

    vec2  offset  = N.xz * uWater.absorption.w * 0.05 * clamp(thick * 0.5, 0.0, 1.0) / max(1.0, dist * 0.02);
    vec2  uvR     = screenUv + offset;
    float gdR     = uGBufferAvailable ? textureLod(uGDepth, uvR, 0.0).r : 0.0;
    vec3  bottomR = envIsSky(gdR) ? cam + rayDir * 1.0e5 : envWorldPosFromDepth(uvR, gdR);
    if (length(bottomR - cam) < dist) { uvR = screenUv; bottomR = bottomP; }
    float thickR  = max(length(bottomR - cam) - dist, 0.0);
    vec3  bottom  = textureLod(uSceneCopy, uvR, 0.0).rgb;

    vec3  sigmaA  = uWater.absorption.rgb;
    vec3  sigmaS  = uWater.scattering.rgb * 1.5;
    vec3  sigmaT  = sigmaA + sigmaS;
    float depthV  = max(P.y - bottomR.y, 0.0);
    vec3  Tview   = exp(-sigmaT * min(thickR, 1.0e3));
    vec3  Tdown   = exp(-sigmaT * min(depthV, 1.0e3));
    vec3  skyIrr  = (uIblAvailable ? texture(uIblIrradiance, up).rgb * PI : PI * SkyAverage()) * uIblScale
                  * mix(1.0, 0.22, caveShade);
    vec3  inLight = (sunE * sunShadow * max(sunDir.y, 0.0) + moonE * moonShadow * max(moonDir.y, 0.0))
                  * (1.0 - kWaterF0) + skyIrr;
    vec3  scatter = sigmaS / max(sigmaT, vec3(1e-4)) * inLight / (4.0 * PI) * 0.5 * (1.0 - Tview);
    vec3  under   = bottom * Tview * Tdown + scatter;

    float shore = smoothstep(0.0, 0.45, thickR);
    vec3  color = under * (1.0 - specEnvW * shore) + (env * specEnvW + specDirect) * shore;

    vec3  fogged    = ApplyHeightFog(color, P, rayDir, dist, sunShadow, moonShadow, noise);
    float caveNoFog = smoothstep(0.08, 0.45, caveShade) * CameraUndergroundFactor();
    color           = mix(fogged, color, caveNoFog);

    oColor = vec4(min(color, vec3(kHalfMax)), portalAlpha);
}

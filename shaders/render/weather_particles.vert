#version 460 core
//  shaders/render/weather_particles.vert                               [DEV 2]
//  Vertex pulling depuis SSBO_Dev2Scratch : billboards étirés selon la vitesse relative
//  (pluie, grains de sable), billboards caméra rotatifs (neige, volutes de sable) et
//  micro-splashes au sol, éclairés physiquement en HDR (soleil, lune, nuages, IBL).
#include "common/global_ubo.glsl"
#include "render/atmo_common.glsl"
#include "render/sky_lighting.glsl"
#include "render/voxel_common.glsl"
#include "render/surface_lighting.glsl"
#include "render/material_params.glsl"

struct WeatherParticle {
    vec4 posAge;
    vec4 velSeed;
};

layout(std430, binding = SSBO_Dev2Scratch) readonly buffer WeatherParticleBuffer {
    WeatherParticle particles[];
};

layout(binding = TEX_CloudWeatherMap) uniform sampler2D uCloudWeatherMap;

uniform vec3  uCamVel;
uniform vec3  uBoxNear;
uniform vec3  uBoxFar;
uniform float uRainStreakScale;
uniform float uParticleScale;
uniform float uOpacity;
uniform bool  uAltitudeSnow;
uniform vec4  uWeatherMapBounds;  // xy = weatherOriginRel, z = weatherExtent, w = valid ? 1 : 0

out VS_OUT {
    vec2       uv;
    vec3       color;
    float      alpha;
    float      linearDepth;
    float      softRange;
    float      splashProgress;
    float      seed;
    flat int   kind;  // 0 = pluie, 1 = neige, 2 = grain sable, 3 = voile sable, 4 = splash
} vsOut;

const vec2 kQuad[6] = vec2[6](
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
);

int PickParticleType(uint id) {
    float r = envRain();
    float s = envSnow();
    float d = envSandstorm();
    float sumW = r + s + d;
    if (sumW <= 1e-4) return 0;
    float u = fract(float(id) * 0.61803398875);
    float pRain = r / sumW;
    float pSnow = (r + s) / sumW;
    if (u < pRain) return 0;
    if (u < pSnow) return 1;
    return 2;
}

float WeatherRainFactor(vec3 P) {
    if (uWeatherMapBounds.w < 0.5) return 1.0;
    vec2 uv = (P.xz - uWeatherMapBounds.xy) / max(uWeatherMapBounds.z, 1.0) + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
    float wRain = textureLod(uCloudWeatherMap, uv, 0.0).g;
    return mix(0.65, 1.35, clamp(wRain, 0.0, 1.0));
}

// Rideaux d'averse advectés par le vent : casse l'uniformité en nappes irrégulières.
float RainSheetMask(vec3 P, vec2 wDir, float wSpd, float t) {
    vec2 q = (P.xz - wDir * wSpd * 0.5 * t) * 0.075;
    float n = 0.5 + 0.28 * sin(q.x * 1.7 + cos(q.y * 1.3)) + 0.22 * cos(q.y * 2.1 - sin(q.x * 1.9));
    return mix(0.35, 1.15, smoothstep(0.15, 0.85, n));
}

void main() {
    uint id = uint(gl_InstanceID);
    WeatherParticle wp = particles[id];
    vec3  P           = wp.posAge.xyz;
    float splashTimer = wp.posAge.w;
    vec3  vel         = wp.velSeed.xyz;
    float seed        = wp.velSeed.w;

    // Culling rapide par particule avant calcul d'éclairage.
    vec4 clipCenter = uEnv.viewProj * vec4(P, 1.0);
    if (clipCenter.w <= 0.2) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }
    vec2 ndc = clipCenter.xy / clipCenter.w;
    if (abs(ndc.x) > 1.45 || abs(ndc.y) > 1.45) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec3  cam     = envCameraPosition();
    bool  isFar   = (id % 10u) >= 7u;
    vec3  box     = isFar ? uBoxFar : uBoxNear;
    vec3  halfBox = 0.5 * box;
    int   pType   = PickParticleType(id);
    if (uAltitudeSnow && pType == 0 && envSnow() > 0.01) {
        float sAlt   = clamp(envSnow(), 0.0, 1.0);
        float snowAt = mix(uMaterial.snowLine.x, uMaterial.snowLine.y, sAlt);
        if (P.y > snowAt && uMaterial.snowLine.x > -400.0) {
            pType = 1;
        }
    }

    int kind = 0;
    if (splashTimer > 0.0)       kind = 4;
    else if (pType == 0)         kind = 0;
    else if (pType == 1)         kind = 1;
    else                         kind = (isFar && ((id / 10u) % 6u == 0u)) ? 3 : 2;

    vec3  toP     = P - cam;
    float dist    = max(length(toP), 0.1);
    vec3  viewDir = toP / dist;
    vec3  camRight = vec3(uEnv.invView[0].xyz);
    vec3  camUp    = vec3(uEnv.invView[1].xyz);

    // Taille d'un pixel dans le plan monde à distance `dist` (anti-crénelage géométrique).
    float pixelWorld = 2.0 * uEnv.cameraParams.z * dist * uEnv.viewportSize.w;

    vec3  boxRel   = abs(toP) / halfBox;
    float edgeFade = smoothstep(1.0, 0.72, max(boxRel.x, max(boxRel.y, boxRel.z)));
    float nearStart = (kind == 3) ? 7.0 : (kind == 0 ? 1.1 : (kind == 2 ? 0.9 : 0.4));
    float nearEnd   = (kind == 3) ? 18.0 : (kind == 0 ? 3.0 : (kind == 2 ? 2.6 : 1.5));
    float nearFade  = smoothstep(nearStart, nearEnd, dist);
    float fade      = edgeFade * nearFade * uOpacity;
    if (fade <= 1e-4) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    vec3  rightVec;
    vec3  upVec;
    float alpha          = fade;
    float softRange      = 0.04;
    float splashProgress = 0.0;
    vec2  wDir           = envWindDirection();
    float wSpd           = envWindSpeed();

    if (kind == 0) {
        vec3  vRel    = vel - uCamVel * 0.18;
        float speed   = min(max(length(vRel), 0.1), 22.0);
        vec3  axis    = normalize(vRel);
        vec3  side    = cross(axis, viewDir);
        float sideLen = length(side);
        side          = sideLen > 1e-3 ? side / sideLen : camRight;
        float len     = clamp(speed * uRainStreakScale, 0.07, 0.42) * uParticleScale;
        float baseW   = mix(0.0018, 0.0038, seed) * uParticleScale;
        float w       = max(baseW, 0.95 * pixelWorld);
        float aaFade  = clamp(baseW / w, 0.06, 1.0);
        float sheet   = RainSheetMask(P, wDir, wSpd, envTime());
        rightVec      = side * w;
        upVec         = axis * (0.5 * len);
        alpha        *= 0.26 * aaFade * mix(0.45, 1.0, seed) * sheet * WeatherRainFactor(P)
                      * clamp(envRain() * 1.15, 0.15, 1.0);
        softRange     = 0.03;
    } else if (kind == 1) {
        float ang   = seed * 6.283185 + envTime() * (0.8 + 2.2 * seed);
        float c     = cos(ang), s = sin(ang);
        float baseR = (isFar ? mix(0.034, 0.062, seed) : mix(0.018, 0.036, seed)) * uParticleScale;
        float r     = max(baseR, 1.25 * pixelWorld);
        float aaFade = clamp((baseR * baseR) / (r * r), 0.25, 1.0);
        rightVec    = (camRight * c - camUp * s) * r;
        upVec       = (camRight * s + camUp * c) * r;
        alpha      *= 0.82 * aaFade * clamp(envSnow() * 1.15, 0.2, 1.0);
        softRange   = 0.18;
    } else if (kind == 2) {
        vec3  vRel    = vel - uCamVel * 0.18;
        float speed   = min(max(length(vRel), 0.1), 26.0);
        vec3  axis    = normalize(vRel);
        vec3  side    = cross(axis, viewDir);
        float sideLen = length(side);
        side          = sideLen > 1e-3 ? side / sideLen : camRight;
        float len     = clamp(speed * 0.008, 0.03, 0.11) * uParticleScale;
        float baseW   = mix(0.0028, 0.0065, seed) * uParticleScale;
        float w       = max(baseW, 1.15 * pixelWorld);
        float aaFade  = clamp(baseW / w, 0.12, 1.0);
        rightVec      = side * w;
        upVec         = axis * (0.5 * len);
        alpha        *= 0.34 * aaFade * clamp(envSandstorm() * 1.15, 0.2, 1.0);
        softRange     = 0.08;
    } else if (kind == 3) {
        // Voile de poussière étiré horizontalement dans le sens du vent (pas de boule de fumée ronde).
        vec3 wind3D    = vec3(wDir.x, 0.0, wDir.y);
        vec3 windProj  = wind3D - viewDir * dot(wind3D, viewDir);
        vec3 windRight = length(windProj) > 1e-3 ? normalize(windProj) : camRight;
        vec3 upCross   = cross(viewDir, windRight);
        vec3 upAxis    = length(upCross) > 1e-3 ? normalize(upCross) : camUp;
        if (upAxis.y < 0.0) upAxis = -upAxis;
        float halfL    = mix(3.4, 6.8, seed) * uParticleScale;
        float halfH    = mix(0.60, 1.35, seed) * uParticleScale;
        rightVec       = windRight * halfL;
        upVec          = upAxis * halfH;
        alpha         *= 0.042 * clamp(envSandstorm(), 0.0, 1.0);
        softRange      = 2.5;
    } else {
        splashProgress = clamp(1.0 - splashTimer / 0.23, 0.0, 1.0);
        float r        = mix(0.05, 0.28, splashProgress) * uParticleScale;
        rightVec       = camRight * r;
        upVec          = vec3(0.0, 1.0, 0.0) * (r * 0.75);
        P.y           += r * 0.35;
        float fadeOut  = (1.0 - splashProgress);
        alpha         *= 0.58 * fadeOut * fadeOut * clamp(envRain(), 0.2, 1.0);
        softRange      = 0.04;
    }

    // --- Éclairage physique HDR (cd/m²) par sommet ---
    vec3  sunDir  = normalize(envSunDirection());
    vec3  moonDir = normalize(envMoonDirection());
    vec3  sunE    = sunDir.y > -0.02
                  ? SunIlluminanceTOA() * LightTransmittance(P.y, sunDir, SunAngularRadius())
                    * CloudShadowSample(P, sunDir, false) * uSunScale
                  : vec3(0.0);
    vec3  moonE   = moonDir.y > -0.02
                  ? MoonIlluminanceTOA() * LightTransmittance(P.y, moonDir, MoonAngularRadius())
                    * CloudShadowSample(P, moonDir, false) * uMoonScale
                  : vec3(0.0);
    vec3  skyIrr  = (uIblAvailable ? textureLod(uIblIrradiance, vec3(0.0, 1.0, 0.0), 0.0).rgb * PI : PI * SkyAverage())
                  * uIblScale;

    vec3  albedo;
    float hgG;
    float diffuseWeight;
    float forwardBoost;
    float skyBoost;
    if (kind == 0 || kind == 4) {
        albedo        = vec3(0.90, 0.94, 1.00);
        hgG           = 0.68;
        diffuseWeight = 0.18 / PI;
        forwardBoost  = 3.8;
        skyBoost      = 1.45;
    } else if (kind == 1) {
        albedo        = kSnowAlbedo;
        hgG           = 0.35;
        diffuseWeight = 0.75 / PI;  // diffusion omnidirectionnelle du cristal : évite les flocons gris à 90° du soleil
        forwardBoost  = 1.3;
        skyBoost      = 1.25;
    } else {
        albedo        = vec3(0.72, 0.59, 0.43);
        hgG           = 0.45;
        diffuseWeight = 0.60 / PI;
        forwardBoost  = 1.2;
        skyBoost      = 1.15;
    }

    float pSun  = diffuseWeight * max(sunDir.y, 0.05) + forwardBoost * PhaseHenyeyGreenstein(dot(viewDir, sunDir), hgG);
    float pMoon = diffuseWeight * max(moonDir.y, 0.05) + forwardBoost * PhaseHenyeyGreenstein(dot(viewDir, moonDir), hgG);
    vec3  lit   = albedo * (skyIrr / PI * skyBoost + sunE * pSun + moonE * pMoon);

    vec2 corner = kQuad[gl_VertexID];
    vec3 worldV = P + rightVec * corner.x + upVec * corner.y;
    vec4 clipV  = uEnv.viewProj * vec4(worldV, 1.0);

    vsOut.uv             = corner;
    vsOut.color          = min(lit, vec3(kHalfMax));
    vsOut.alpha          = alpha;
    vsOut.linearDepth    = max(clipV.w, 0.01);
    vsOut.softRange      = softRange;
    vsOut.splashProgress = splashProgress;
    vsOut.seed           = seed;
    vsOut.kind           = kind;
    gl_Position          = clipV;
}

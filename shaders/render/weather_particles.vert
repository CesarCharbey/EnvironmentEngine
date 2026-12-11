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
    flat int   kind;  // 0 = pluie, 1 = neige, 2 = grain sable, 3 = voile sable, 4 = splash, 5 = rideau trombe de pluie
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

// Bandes de trombes de pluie cohérentes advectées par le vent (+wDir).
float RainSquallFactor(vec3 P, vec2 wDir, float wSpd, float t) {
    vec2  wPerp  = vec2(-wDir.y, wDir.x);
    float advSpd = max(wSpd, 8.0) * 1.15;
    float along  = dot(P.xz, wDir) - t * advSpd;
    float across = dot(P.xz, wPerp);
    float wave1  = 0.5 + 0.5 * sin(along * 0.085 + 1.35 * sin(across * 0.055 + t * 0.15));
    float wave2  = 0.5 + 0.5 * sin(along * 0.045 - across * 0.065 + 2.1);
    float burst  = 0.62 + 0.38 * sin(t * 0.52 + across * 0.025);
    float raw    = (0.62 * wave1 + 0.38 * wave2) * burst;
    return smoothstep(0.28, 0.78, raw);
}

void main() {
    uint id = uint(gl_InstanceID);
    WeatherParticle wp = particles[id];
    vec3  P           = wp.posAge.xyz;
    float splashTimer = wp.posAge.w;
    vec3  vel         = wp.velSeed.xyz;
    float seed        = wp.velSeed.w;

    // Culling rapide par particule avant calcul d'éclairage (profondeur optique viewZ = clipCenter.w).
    vec4 clipCenter = uEnv.viewProj * vec4(P, 1.0);
    float viewZ     = clipCenter.w;
    if (viewZ <= 0.5) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }
    vec2 ndc = clipCenter.xy / viewZ;
    if (abs(ndc.x) > 1.50 || abs(ndc.y) > 1.50) {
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

    uint rainSlot = id % 20u;
    int kind = 0;
    if (splashTimer > 0.0)       kind = 4;
    else if (pType == 0)         kind = (isFar && rainSlot == 19u) ? 5 : 0;
    else if (pType == 1)         kind = 1;
    else                         kind = (isFar && ((id / 10u) % 6u == 0u)) ? 3 : 2;

    float camUnder = CameraUndergroundFactor();
    if (uFocusAvailable && splashTimer <= 0.0) {
        vec2 pUv     = (P.xz - uFocusChunkOrigin.xz) / CHUNK_SIZE_METERS;
        bool inFocus = all(greaterThanEqual(pUv, vec2(0.0))) && all(lessThanEqual(pUv, vec2(1.0)));
        if (inFocus || camUnder > 0.5) {
            float roofY  = textureLod(uFocusHeight, clamp(pUv, vec2(0.002), vec2(0.998)), 0.0).r;
            float margin = (camUnder > 0.5 && (kind == 3 || kind == 5)) ? 3.0 : -0.10;
            if (P.y < roofY + margin) {
                gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
                return;
            }
        }
    }

    vec3  toP        = P - cam;
    float dist       = max(length(toP), 0.1);
    vec3  viewDir    = toP / dist;
    vec3  camRight   = vec3(uEnv.invView[0].xyz);
    vec3  camUp      = vec3(uEnv.invView[1].xyz);
    vec3  camForward = -vec3(uEnv.invView[2].xyz);

    // Taille d'un pixel dans le plan monde à profondeur optique `viewZ` (anti-crénelage géométrique).
    float pixelWorld = 2.0 * uEnv.cameraParams.z * max(viewZ, 0.5) * uEnv.viewportSize.w;

    vec3  boxRel   = abs(toP) / halfBox;
    float edgeFade = smoothstep(1.0, 0.72, max(boxRel.x, max(boxRel.y, boxRel.z)));
    float nearStart = (kind == 3) ? 12.0 : (kind == 5 ? 14.0 : (kind == 0 ? 1.2 : (kind == 2 ? 1.1 : (kind == 1 ? 0.9 : 0.8))));
    float nearEnd   = (kind == 3) ? 26.0 : (kind == 5 ? 28.0 : (kind == 0 ? 3.2 : (kind == 2 ? 3.0 : (kind == 1 ? 2.2 : 2.0))));
    float nearFade  = smoothstep(nearStart, nearEnd, viewZ);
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
        vec3  vRel         = vel - uCamVel * 0.18;
        float speed        = min(max(length(vRel), 0.1), 22.0);
        vec3  axis         = normalize(vRel);
        vec3  side         = cross(axis, viewDir);
        float sideLen      = length(side);
        side               = sideLen > 1e-3 ? side / sideLen : camRight;
        float heavy        = smoothstep(0.35, 1.0, envRain());
        float squall       = RainSquallFactor(P, wDir, wSpd, envTime());
        bool  isSquallDrop = (rainSlot >= 12u);
        float len          = clamp(speed * uRainStreakScale * mix(1.10, 1.45, heavy), 0.11, 0.62) * uParticleScale;
        float baseW        = mix(0.0028, 0.0056, seed) * mix(1.0, 1.60, heavy) * uParticleScale;
        float sheetMod;
        if (isSquallDrop) {
            baseW   *= 1.35;
            len      = min(len * 1.18, 0.13 * viewZ);
            sheetMod = 0.05 + 1.80 * squall * squall;
        } else {
            len      = min(len, 0.11 * viewZ);
            sheetMod = mix(0.65, 1.25, squall);
        }
        float w       = max(baseW, 1.05 * pixelWorld);
        float aaFade  = clamp(sqrt(baseW / w), 0.24, 1.0);
        rightVec      = side * w;
        upVec         = axis * (0.5 * len);
        alpha        *= 0.44 * aaFade * mix(0.55, 1.0, seed) * sheetMod * WeatherRainFactor(P)
                      * clamp(envRain() * 1.25, 0.20, 1.0) * mix(1.0, 1.40, heavy);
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
        float len     = min(clamp(speed * 0.008, 0.03, 0.11) * uParticleScale, 0.06 * viewZ);
        float baseW   = mix(0.0028, 0.0065, seed) * uParticleScale;
        float w       = max(baseW, 1.15 * pixelWorld);
        float aaFade  = clamp(baseW / w, 0.12, 1.0);
        rightVec      = side * w;
        upVec         = axis * (0.5 * len);
        alpha        *= 0.34 * aaFade * clamp(envSandstorm() * 1.15, 0.2, 1.0);
        softRange     = 0.08;
    } else if (kind == 3) {
        // Voile de poussière strictement dans le plan caméra (aucune convergence en éventail ni clipping near).
        vec3  wind3D     = vec3(wDir.x, 0.0, wDir.y);
        vec2  wScreen    = vec2(dot(wind3D, camRight), dot(wind3D, camUp));
        float sideFactor = clamp(length(wScreen), 0.0, 1.0);
        vec2  wDir2      = sideFactor > 0.05 ? (wScreen / sideFactor) : vec2(1.0, 0.0);
        vec3  sRight     = camRight * wDir2.x + camUp * wDir2.y;
        vec3  sUp        = -camRight * wDir2.y + camUp * wDir2.x;
        float halfL      = mix(1.6, 3.0, seed) * mix(1.0, 1.45, sideFactor) * uParticleScale;
        float halfH      = mix(0.75, 1.35, seed) * uParticleScale;
        rightVec         = sRight * halfL;
        upVec            = sUp * halfH;
        alpha           *= 0.020 * clamp(envSandstorm(), 0.0, 1.0);
        softRange        = 3.0;
    } else if (kind == 5) {
        // Rideau lointain de trombe de pluie dans le plan caméra, aligné sur chute + vent.
        vec3  fall3D  = normalize(vec3(wDir.x * wSpd * 0.55, -10.5, wDir.y * wSpd * 0.55));
        vec2  fScreen = vec2(dot(fall3D, camRight), dot(fall3D, camUp));
        vec2  fUp2    = length(fScreen) > 0.05 ? normalize(-fScreen) : vec2(0.0, 1.0);
        vec2  fRight2 = vec2(fUp2.y, -fUp2.x);
        vec3  cRight  = camRight * fRight2.x + camUp * fRight2.y;
        vec3  cUp     = camRight * fUp2.x    + camUp * fUp2.y;
        float halfW   = mix(3.0, 5.5, seed) * uParticleScale;
        float halfH   = mix(4.5, 8.0, seed) * uParticleScale;
        float heavy   = smoothstep(0.35, 1.0, envRain());
        float squall  = RainSquallFactor(P, wDir, wSpd, envTime());
        rightVec      = cRight * halfW;
        upVec         = cUp * halfH;
        alpha        *= 0.026 * squall * clamp(envRain(), 0.0, 1.0) * mix(0.65, 1.30, heavy) * WeatherRainFactor(P);
        softRange     = 3.0;
    } else {
        splashProgress = clamp(1.0 - splashTimer / 0.23, 0.0, 1.0);
        float r        = mix(0.03, 0.16, splashProgress) * uParticleScale;
        rightVec       = camRight * r;
        upVec          = vec3(0.0, 1.0, 0.0) * (r * 0.75);
        P.y           += r * 0.35;
        float fadeOut  = (1.0 - splashProgress);
        alpha         *= 0.26 * fadeOut * fadeOut * clamp(envRain(), 0.2, 1.0);
        softRange      = 0.04;
    }

    // Garde anti-clipping exacte : garantit qu'aucun sommet du quad ne s'approche du plan near.
    float maxDepthHalf = abs(dot(rightVec, camForward)) + abs(dot(upVec, camForward));
    float minNearZ     = (kind == 3 || kind == 5) ? 4.5 : 0.75;
    if (viewZ - maxDepthHalf <= minNearZ || alpha <= 1e-4) {
        gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
        return;
    }

    // --- Éclairage physique HDR (cd/m²) par sommet ---
    vec3  sunDir  = normalize(envSunDirection());
    vec3  moonDir = normalize(envMoonDirection());
    float weatherSunAtten;
    WeatherFogAmbient(vec3(1.0), weatherSunAtten);
    float overcastAtten = 1.0 - 0.88 * smoothstep(0.55, 0.95, uEnv.weatherExtra.x);
    float directAtten   = weatherSunAtten * overcastAtten;
    vec3  sunE    = sunDir.y > -0.02
                  ? SunIlluminanceTOA() * LightTransmittance(P.y, sunDir, SunAngularRadius())
                    * CloudShadowSample(P, sunDir, false) * uSunScale * directAtten
                  : vec3(0.0);
    vec3  moonE   = moonDir.y > -0.02
                  ? MoonIlluminanceTOA() * LightTransmittance(P.y, moonDir, MoonAngularRadius())
                    * CloudShadowSample(P, moonDir, false) * uMoonScale * directAtten
                  : vec3(0.0);
    vec3  skyIrr  = (uIblAvailable ? textureLod(uIblIrradiance, vec3(0.0, 1.0, 0.0), 0.0).rgb * PI : PI * SkyAverage())
                  * uIblScale;

    vec3  albedo;
    float hgG;
    float diffuseWeight;
    float forwardBoost;
    float skyBoost;
    if (kind == 0 || kind == 4) {
        float rainFrac = clamp(envRain(), 0.0, 1.0);
        albedo        = vec3(0.93, 0.95, 0.98);
        hgG           = 0.68;
        diffuseWeight = 0.26 / PI;
        forwardBoost  = mix(3.2, 0.8, smoothstep(0.25, 0.85, rainFrac));
        skyBoost      = mix(1.45, 0.92, smoothstep(0.20, 0.80, rainFrac));
    } else if (kind == 5) {
        float rainFrac = clamp(envRain(), 0.0, 1.0);
        albedo        = vec3(0.88, 0.90, 0.93);
        hgG           = 0.45;
        diffuseWeight = 0.35 / PI;
        forwardBoost  = mix(1.4, 0.4, smoothstep(0.25, 0.85, rainFrac));
        skyBoost      = mix(1.05, 0.80, smoothstep(0.20, 0.80, rainFrac));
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
    if (uSurfLightningIntensity > 0.001) {
        vec3  lightL;
        vec3  lightE = LightningIlluminanceAt(P, lightL);
        float pLight = diffuseWeight + forwardBoost * 0.6 * PhaseHenyeyGreenstein(dot(viewDir, lightL), hgG);
        lit += albedo * lightE * pLight;
    }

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

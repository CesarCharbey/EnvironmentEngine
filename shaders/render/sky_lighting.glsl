//  shaders/render/sky_lighting.glsl                                    [DEV 2]
//  Éclairage par le ciel, le soleil et la lune, partagé par la résolution différée
//  (deferred_lighting.frag) et la voxélisation VXGI (voxel_inject.comp) : les deux passes
//  évaluent la même physique (Hillaire 2020) et produisent des luminances dans les mêmes unités.
//
//  Le shader qui inclut ce fichier doit avoir inclus "common/global_ubo.glsl" et
//  "render/atmo_common.glsl", et le C++ doit renseigner l'uniform uAtmoAvailable.
#ifndef ENV_SKY_LIGHTING_GLSL
#define ENV_SKY_LIGHTING_GLSL

#include "render/color_utils.glsl"

layout(binding = TEX_AtmoTransmittance) uniform sampler2D uTransmittanceLUT;
layout(binding = TEX_AtmoSkyView)       uniform sampler2D uSkyViewLUT;

uniform bool uAtmoAvailable;  // atmo.* publiées par CelestialAtmosphereSystem

bool AtmoValid() {
    // L'UBO AtmosphereParams est lié par CelestialAtmosphereSystem : on vérifie qu'il est cohérent.
    return uAtmoAvailable && uAtmo.uRadiiAndScaleHeights.x > 0.0
        && uAtmo.uRadiiAndScaleHeights.y > uAtmo.uRadiiAndScaleHeights.x;
}

// Luminance du ciel (cd/m², sans les disques) dans la direction dir.
vec3 SkyLuminance(vec3 dir) {
    if (!AtmoValid()) return vec3(0.0);
    return textureLod(uSkyViewLUT, SkyViewDirToUV(dir, AtmoViewRadiusKm(), uAtmo.uRadiiAndScaleHeights.x), 0.0).rgb;
}

// Idem, direction remontée au-dessus de l'horizon : sous l'horizon la LUT ne contient que l'air
// entre la caméra et le sol, pas le sol lui-même. Utilisé pour l'ambiant et le brouillard.
vec3 SkyLuminanceAbove(vec3 dir) {
    dir.y = max(dir.y, 0.03);
    return SkyLuminance(normalize(dir));
}

// Ciel moyen (cd/m²) : zénith + 4 directions à 15° d'élévation (cos 0.966, sin 0.259).
vec3 SkyAverage() {
    if (!AtmoValid()) return vec3(0.0);
    float Rb = uAtmo.uRadiiAndScaleHeights.x;
    float beta, zenithHorizonAngle;
    SkyViewHorizon(AtmoViewRadiusKm(), Rb, beta, zenithHorizonAngle);
    float vZenith = 0.5 / SKYVIEW_LUT_RES.y;
    float c       = 1.30879504 / zenithHorizonAngle;  // acos(0.259)
    float vRing   = UnitToSubUV(0.5 * (1.0 - sqrt(max(0.0, 1.0 - c))), SKYVIEW_LUT_RES.y);
    vec3  ring    = textureLod(uSkyViewLUT, vec2(0.125, vRing), 0.0).rgb
                  + textureLod(uSkyViewLUT, vec2(0.375, vRing), 0.0).rgb
                  + textureLod(uSkyViewLUT, vec2(0.625, vRing), 0.0).rgb
                  + textureLod(uSkyViewLUT, vec2(0.875, vRing), 0.0).rgb;
    return 0.5 * textureLod(uSkyViewLUT, vec2(0.0, vZenith), 0.0).rgb + 0.125 * ring;
}

// Transmittance atmosphère × ombre de la planète, d'un point d'altitude altM (m) vers un astre de
// rayon angulaire angR (rad). Repère local planète : +Y = zénith, donc mu = lightDir.y.
// Calculs par altitude (et non par rayon r ≈ 6360 km) : stables au mètre près.
vec3 LightTransmittance(float altM, vec3 lightDir, float angR) {
    if (!AtmoValid()) return vec3(smoothstep(-0.02, 0.02, lightDir.y));
    float Rb  = uAtmo.uRadiiAndScaleHeights.x;
    float Rt  = uAtmo.uRadiiAndScaleHeights.y;
    float hKm = clamp(altM * 0.001, 0.0, Rt - Rb);
    return textureLod(uTransmittanceLUT, TransmittanceParamsToUVAlt(hKm, lightDir.y, Rb, Rt), 0.0).rgb
         * PlanetShadowAlt(hKm, lightDir.y, Rb, angR);
}

float SunAngularRadius()  { return uEnv.sunColorAngular.a; }
float MoonAngularRadius() { return uEnv.moonParams.y; }

// Éclairements au sommet de l'atmosphère (lux). Clair de lune : teinte bleu-argenté (luminance conservée).
vec3 SunIlluminanceTOA()  { return uEnv.sunColorAngular.rgb * uEnv.sunDirIlluminance.w; }
vec3 MoonIlluminanceTOA() { return MOONLIGHT_TINT * uEnv.moonParams.x; }

float PhaseHenyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1e-4, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
}

// Extinction volumétrique de précipitation / tempête (1/m), présente jusqu'au plafond nuageux (~1250 m).
float WeatherFogSigma() {
    float r = clamp(envRain(),      0.0, 1.0);
    float s = clamp(envSnow(),      0.0, 1.0);
    float d = clamp(envSandstorm(), 0.0, 1.0);
    return mix(r, r * r, 0.40) * 0.0052
         + mix(s, s * s, 0.45) * 0.0042
         + mix(d, d * d, 0.45) * 0.0056;
}

// Épaisseur optique d'une couche σ0 exp(-k y) entre camY et la distance t selon dirY.
float ExpFogOpticalDepth(float sigma0, float k, float camY, float t, float dirY) {
    if (sigma0 <= 0.0 || t <= 0.0) return 0.0;
    float y0    = max(camY, 0.0);
    float kd    = k * dirY * t;
    float shape = abs(kd) > 1e-4 ? (1.0 - exp(-kd)) / kd : 1.0;
    return sigma0 * exp(clamp(-k * y0, -80.0, 80.0)) * t * shape;
}

float WeatherFogOpticalDepth(float t, float dirY) {
    return ExpFogOpticalDepth(WeatherFogSigma(), 0.0008, max(envCameraPosition().y, 0.0), t, dirY);
}

// Teinte ambiante de la brume météo et atténuation du lobe solaire direct (partagé sol / eau / ciel).
vec3 WeatherFogAmbient(vec3 amb, out float sunAtten) {
    sunAtten = 1.0;
    float lum = Luminance(amb);
    float rainFog = clamp(envRain(), 0.0, 1.0);
    if (rainFog > 0.001) {
        vec3 rainTint = vec3(lum) * vec3(0.92, 0.95, 1.02);
        amb       = mix(amb, rainTint, rainFog * 0.90);
        sunAtten *= (1.0 - 0.96 * rainFog);
    }
    float snowFog = clamp(envSnow(), 0.0, 1.0);
    if (snowFog > 0.001) {
        vec3 snowTint = vec3(lum) * vec3(0.99, 1.00, 1.02);
        amb       = mix(amb, snowTint, snowFog * 0.88);
        sunAtten *= (1.0 - 0.92 * snowFog);
    }
    float sandFog = clamp(envSandstorm(), 0.0, 1.0);
    if (sandFog > 0.001) {
        vec3 sandTint = vec3(lum) * vec3(1.24, 0.92, 0.56);
        amb       = mix(amb, sandTint, sandFog * 0.88);
        sunAtten *= (1.0 - 0.82 * sandFog);
    }
    return amb;
}

vec3 WeatherFogSunTint() {
    float sandFog = clamp(envSandstorm(), 0.0, 1.0);
    return mix(vec3(1.0), vec3(1.14, 0.90, 0.62), sandFog * 0.70);
}

// Distance effective de traversée de la brume météo pour un rayon de ciel (plafond relevé sous orage pour fondre les crêtes).
float WeatherFogSkyDistance(vec3 dir) {
    float storm   = max(max(clamp(envRain(), 0.0, 1.0), clamp(envSnow(), 0.0, 1.0)), clamp(envSandstorm(), 0.0, 1.0));
    float ceiling = mix(550.0, 1750.0, smoothstep(0.08, 0.75, storm));
    return min(ceiling / max(dir.y, 0.04), 6000.0);
}

// Fond de ciel atténué sous forte couverture ou précipitations (partagé entre deferred_lighting et tonemap
// pour que le dé-prémultipliage des particules météo s'annule exactement sans fuite de ciel).
vec3 DampedStormSky(vec3 dir, out float outStormOcc, out float outOverCover) {
    float sigmaW = WeatherFogSigma();
    outStormOcc  = sigmaW > 1e-8 ? exp(-sigmaW * 1600.0 / max(dir.y, 0.08)) : 1.0;
    outOverCover = smoothstep(0.50, 0.92, uEnv.weatherExtra.x);
    float damp   = clamp(max(outOverCover, 1.0 - outStormOcc), 0.0, 1.0);
    float unusedSunAtten;
    vec3  stormBase = WeatherFogAmbient(SkyAverage(), unusedSunAtten);
    return mix(SkyLuminance(dir), stormBase, damp * 0.92);
}

#endif  // ENV_SKY_LIGHTING_GLSL

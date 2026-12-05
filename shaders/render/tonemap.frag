#version 460 core
//  shaders/render/tonemap.frag                                         [DEV 2]
//  Exposition + tonemapping : scene.color (HDR linéaire, cd/m²) -> scene.display (RGBA8, sRGB encodé
//  à la main : le Viewport affiche la texture telle quelle).
//  Exposition (tonemap.vert) automatique PROVISOIRE (exposure.glsl : éclairement physique de la scène,
//  sans lecture de l'image) en attendant l'histogramme de luminance, ou manuelle (EV100).
#include "common/global_ubo.glsl"
#include "render/atmo_common.glsl"
#include "render/sky_lighting.glsl"

uniform float uSunScale;   // mêmes multiplicateurs que l'éclairage (HorizontalIlluminance)
uniform float uMoonScale;
#include "render/exposure.glsl"

in vec2 vUv;
flat in float vExposure;  // calculée par tonemap.vert
layout(location = 0) out vec4 oColor;

layout(binding = TEX_SceneColor)    uniform sampler2D uSceneColor;
layout(binding = TEX_SceneDepth)    uniform sampler2D uSceneDepth;  // opaque + eau (WaterOceanRiverSystem)
// Nuages (volumetric_clouds.comp, résolution réduite) : rgb = luminance, a = transmittance.
// Liée sur TEX_CloudWeatherMap (inutilisée par le tonemap) pour bénéficier du filtrage bilinéaire matériel.
layout(binding = TEX_CloudWeatherMap) uniform sampler2D uCloudsTex;

uniform bool  uCloudsAvailable;
uniform bool  uGodRaysAvailable;
// God rays (volumetric_godrays.comp, demi-résolution) : rgb luminance diffusée par le brouillard (géométrie),
// a facteur des rayons crépusculaires appliqué à la sky-view (ciel seulement ; 1 sur la géométrie).
layout(binding = TEX_GodRays) uniform sampler2D uGodRays;
uniform float uCloudBottom;  // m : base de la couche (rejet du relief situé devant les nuages)
// Cible et bloom de l'arc d'éclair (liés sur des slots inutilisés par le tonemap).
layout(binding = TEX_CloudShadow) uniform sampler2D uLightningTex;
layout(binding = TEX_BlueNoise)   uniform sampler2D uLightningBloom;
layout(binding = TEX_GBufferAlbedo) uniform sampler2D uRainShafts;
uniform bool  uRainShaftsAvailable;
uniform bool  uLightningBoltAvailable;
uniform vec3  uLightningPos;
uniform float uLightningIntensity;
uniform bool  uLightningHasBolt;

uniform bool  uDataView;      // vue de debug « données brutes » : ni exposition ni tonemap
uniform int   uTonemapper;    // 0 ACES, 1 AgX, 2 Reinhard étendu, 3 Khronos PBR Neutral
uniform float uWhitePoint;    // Reinhard étendu : valeur qui devient blanche

// AgX (Sobotka 2023), approximation polynomiale de la courbe (Wrensch 2023), look neutre.
vec3 AgX(vec3 c) {
    const mat3 kIn  = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                           0.0784335999999992, 0.878468636469772, 0.0784336,
                           0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    const mat3 kOut = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                           -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                           -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    const float kMinEv = -12.47393, kMaxEv = 4.026069;
    c = kIn * max(c, vec3(1e-10));
    c = clamp((log2(c) - kMinEv) / (kMaxEv - kMinEv), 0.0, 1.0);
    vec3 x2 = c * c, x4 = x2 * x2;
    c = 15.5 * x4 * x2 - 40.14 * x4 * c + 31.96 * x4 - 6.868 * x2 * c + 0.4298 * x2 + 0.1191 * c - 0.00232;
    return clamp(kOut * c, 0.0, 1.0);  // déjà proche de l'affichage : on le traite comme linéaire sRGB
}

vec3 ReinhardExtended(vec3 c, float white) {
    float L  = Luminance(c);
    float Ld = L * (1.0 + L / (white * white)) / (1.0 + L);
    return clamp(c * (Ld / max(L, 1e-6)), 0.0, 1.0);
}

// Khronos PBR Neutral (2024) : conserve les teintes et les couleurs de base jusqu'à ~0,8.
vec3 PbrNeutral(vec3 c) {
    const float kStart = 0.8 - 0.04, kDesat = 0.15;
    float x = min(c.r, min(c.g, c.b));
    float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    c -= offset;
    float peak = max(c.r, max(c.g, c.b));
    if (peak < kStart) return c;
    float d = 1.0 - kStart;
    float newPeak = 1.0 - d * d / (peak + d - kStart);
    c *= newPeak / peak;
    float g = 1.0 - 1.0 / (kDesat * (peak - newPeak) + 1.0);
    return mix(c, vec3(newPeak), g);
}

// Le relief (ou l'eau) situé devant la base des nuages les cache, au pixel près.
bool GeometryInFrontOfClouds(vec2 uv, float d) {
    if (envIsSky(d)) return false;
    vec3  cam  = envCameraPosition();
    if (cam.y >= uCloudBottom) return false;  // caméra dans / au-dessus de la couche : la marche a borné
    vec3  dir  = envViewRayWorld(uv);
    float Rm   = (AtmoValid() ? uAtmo.uRadiiAndScaleHeights.x : 6360.0) * 1000.0;
    vec3  pc   = vec3(0.0, cam.y + Rm, 0.0);
    float R    = Rm + uCloudBottom;
    float b    = dot(pc, dir), c = dot(pc, pc) - R * R;
    float tIn  = -b + sqrt(max(b * b - c, 0.0));  // sortie de la sphère de base (caméra dedans)
    return length(envWorldPosFromDepth(uv, d) - cam) < tIn;
}

float LinearSceneDepth(vec2 uv) {
    float d = textureLod(uSceneDepth, uv, 0.0).r;
    return envIsSky(d) ? 1.0e7 : envLinearDepth(d);
}

// Suréchantillonnage bilatéral 3 × 3 générique (god rays et rideaux de pluie demi-résolution) :
// poids spatial × ressemblance de profondeur relative (préserve netteté des silhouettes de montagnes).
vec4 BilateralHalfResAt(sampler2D halfTex, vec2 uv, float centerDepth) {
    ivec2 size = textureSize(halfTex, 0);
    vec2  st   = uv * vec2(size) - 0.5;
    ivec2 c    = ivec2(floor(st + 0.5));
    float z0   = envIsSky(centerDepth) ? 1.0e7 : envLinearDepth(centerDepth);
    vec4  acc  = vec4(0.0);
    float wsum = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
            ivec2 q  = clamp(c + ivec2(x, y), ivec2(0), size - 1);
            vec2  dq = vec2(q) - st;
            float zq = LinearSceneDepth((vec2(q) + 0.5) / vec2(size));
            float dz = abs(zq - z0) / max(z0, 1.0);
            float w  = exp(-dot(dq, dq) * 0.65 - min(dz, 2.0) * 6.0) + 1e-4;
            acc  += texelFetch(halfTex, q, 0) * w;
            wsum += w;
        }
    return acc / wsum;
}

// Échantillonnage des nuages : bilinéaire matériel en bas dans le ciel pur, bilatéral 3 × 3 près des
// sommets / dans la couche nuageuse pour préserver les silhouettes nettes des montagnes.
vec4 SampleClouds(vec2 uv, float sceneDepth, bool skyPixel) {
    if (skyPixel && envCameraPosition().y < uCloudBottom - 50.0) {
        return textureLod(uCloudsTex, uv, 0.0);
    }
    return BilateralHalfResAt(uCloudsTex, uv, sceneDepth);
}

void main() {
    vec4 sc = texture(uSceneColor, vUv);
    vec3 hdr = sc.rgb;
    if (uDataView) {
        oColor = vec4(LinearToSrgb(hdr), 1.0);
        return;
    }
    float Tpart      = clamp(sc.a, 0.0, 1.0);
    float sceneDepth = textureLod(uSceneDepth, vUv, 0.0).r;
    bool  skyPixel   = envIsSky(sceneDepth);
    vec4  gr         = uGodRaysAvailable ? BilateralHalfResAt(uGodRays, vUv, sceneDepth) : vec4(0.0, 0.0, 0.0, 1.0);
    float sigmaW     = WeatherFogSigma();
    bool  drawClouds = uCloudsAvailable && !GeometryInFrontOfClouds(vUv, sceneDepth);

    if (skyPixel && (drawClouds || sigmaW > 1e-8)) {
        vec3 dir  = envViewRayWorld(vUv);
        vec3 part = vec3(0.0);
        vec3 bg   = hdr;
        if (Tpart < 0.999) {
            float stormOcc, overCover;
            vec3  skyEst  = DampedStormSky(dir, stormOcc, overCover);
            float skyDamp = clamp(max(overCover, 1.0 - stormOcc), 0.0, 1.0);
            float pAlpha  = 1.0 - Tpart;
            vec3  sunDir  = normalize(envSunDirection());
            vec3  moonDir = normalize(envMoonDirection());
            float camY    = envCameraPosition().y;
            float pSunAtten;
            WeatherFogAmbient(vec3(1.0), pSunAtten);
            float directVis = pSunAtten * (1.0 - 0.85 * overCover);
            vec3  maxLit    = SkyAverage() * mix(6.0, 2.5, skyDamp)
                            + vec3(Luminance(SkyAverage()) * 8.0 * uLightningIntensity);
            if (sunDir.y  > -0.02) maxLit += SunIlluminanceTOA()  * LightTransmittance(camY, sunDir,  SunAngularRadius())  * uSunScale  * 0.35 * directVis;
            if (moonDir.y > -0.02) maxLit += MoonIlluminanceTOA() * LightTransmittance(camY, moonDir, MoonAngularRadius()) * uMoonScale * 0.35 * directVis;
            part = min(max(hdr - Tpart * skyEst, vec3(0.0)), pAlpha * maxLit);
            bg   = skyEst;
        }
        bg *= gr.a;  // rayons crépusculaires dans la brume (sky-view seule, avant les nuages)
        if (drawClouds) {
            vec4  cl        = SampleClouds(vUv, sceneDepth, skyPixel);
            vec3  sunDir    = normalize(envSunDirection());
            vec3  moonDir   = normalize(envMoonDirection());
            float diskCone  = smoothstep(0.985, 0.9985, max(dot(dir, sunDir), dot(dir, moonDir)));
            float bgLum     = Luminance(bg);
            float lumCap    = max(Luminance(SkyAverage()) * 6.0, 0.25);
            float diffFrac  = (diskCone > 0.001 && bgLum > lumCap) ? mix(1.0, lumCap / bgLum, diskCone) : 1.0;
            vec3  bgDiffuse = bg * diffFrac;
            vec3  bgPeak    = bg - bgDiffuse;
            float peakTrans = smoothstep(0.18, 0.88, cl.a);
            bg = bgDiffuse * cl.a + bgPeak * (cl.a * peakTrans * peakTrans) + cl.rgb;
        }
        if (sigmaW > 1e-8) {
            float sinElev = max(dir.y, 0.0);
            float distSky = WeatherFogSkyDistance(dir);
            float tauW    = WeatherFogOpticalDepth(distSky, sinElev);
            float fogSky  = 1.0 - exp(-max(tauW, 0.0));
            float sunAtten;
            vec3  fogAmb  = WeatherFogAmbient(SkyAverage(), sunAtten);
            // Diffusion de l'éclair dans la brume de pluie : évite que le brouillard d'averse
            // n'éteigne complètement les éclairs intra-nuageux et illumine localement la couche.
            if (uLightningIntensity > 0.001) {
                vec3  lDir       = normalize(uLightningPos - envCameraPosition());
                float cosL       = max(dot(dir, lDir), 0.0);
                float skyLum     = Luminance(SkyAverage());
                float sunRef     = max(normalize(envSunDirection()).y, 0.0) * uEnv.sunDirIlluminance.w * uSunScale / PI;
                float refLum     = max(skyLum, max(0.18 * sunRef, 0.02));
                float nightBoost = mix(2.2, 1.0, smoothstep(0.05, 5.0, skyLum));
                fogAmb += vec3(0.72, 0.84, 1.0) * uLightningIntensity * refLum * nightBoost
                        * (0.20 + 2.4 * pow(cosL, 6.0)) * (uLightningHasBolt ? 1.35 : 1.0);
                fogSky *= 1.0 - 0.35 * clamp(uLightningIntensity, 0.0, 1.0) * pow(cosL, 4.0);
            }
            bg = mix(bg, fogAmb, fogSky);
        }
        hdr = part + Tpart * bg;
    } else {
        if (skyPixel) hdr *= gr.a;
        if (drawClouds) {
            vec4 cl = SampleClouds(vUv, sceneDepth, skyPixel);
            hdr = hdr * cl.a + cl.rgb;
        }
    }
    if (uRainShaftsAvailable) {
        vec4 rs = BilateralHalfResAt(uRainShafts, vUv, sceneDepth);
        if (skyPixel && rs.a < 0.95) {
            vec3  dir       = envViewRayWorld(vUv);
            vec3  sunDir    = normalize(envSunDirection());
            vec3  moonDir   = normalize(envMoonDirection());
            float diskCone  = smoothstep(0.985, 0.9985, max(dot(dir, sunDir), dot(dir, moonDir)));
            float hdrLum    = Luminance(hdr);
            float lumCap    = max(Luminance(SkyAverage()) * 6.0, 0.25);
            float diffFrac  = (diskCone > 0.001 && hdrLum > lumCap) ? mix(1.0, lumCap / hdrLum, diskCone) : 1.0;
            vec3  hdrDiff   = hdr * diffFrac;
            vec3  hdrPeak   = hdr - hdrDiff;
            float peakTrans = smoothstep(0.25, 0.92, rs.a);
            hdr = hdrDiff * mix(1.0, rs.a, Tpart)
                + hdrPeak * mix(1.0, rs.a * peakTrans * peakTrans, Tpart)
                + Tpart * rs.rgb;
        } else {
            hdr = hdr * mix(1.0, rs.a, Tpart) + Tpart * rs.rgb;
        }
    }
    hdr += gr.rgb;  // soleil diffusé par le brouillard, ombré par les nuages et le relief (géométrie)
    if (uLightningBoltAvailable) {
        hdr += textureLod(uLightningTex, vUv, 0.0).rgb
             + textureLod(uLightningBloom, vUv, 0.0).rgb * 0.75;
    }
    if (uMoonlightShift) hdr = MoonlightShift(hdr);
    vec3 c = hdr * vExposure;
    if      (uTonemapper == 1) c = AgX(c);
    else if (uTonemapper == 2) c = ReinhardExtended(c, uWhitePoint);
    else if (uTonemapper == 3) c = PbrNeutral(c);
    else                       c = AcesFilmic(c);
    oColor = vec4(LinearToSrgb(c), 1.0);
}

#pragma once
// =============================================================================
//  src/render_engine/WeatherField.hpp                                 [DEV 2]
//
//  Port CPU exact du champ de fronts de shaders/render/cloud_weather_map.comp :
//    * Permet d'échantillonner couverture locale, précipitations et densité en
//      tout point (XZ absolu) en < 1 µs, sans aucun readback GPU.
//    * Pilote uEnv.weather / weatherExtra / humidité au sol en mode autonome, et
//      place les éclairs dans les vraies cellules orageuses de la carte météo.
//
//  Interne au territoire Dev 2 : aucune dépendance vers src/world_engine/.
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>

#include <glm/glm.hpp>

namespace env::render {

inline constexpr int kFrontPeriodCells = 128;  ///< période des fronts = 128 cellules de base

/// x mod period dans [0, period), en double (coordonnées absolues d'un monde infini).
inline double WrapPositive(double x, double period) noexcept {
    return x - std::floor(x / period) * period;
}

struct WeatherSample {
    float frontSpread      = 0.5f;   ///< front synoptique [0, 1]
    float convSpread       = 0.5f;   ///< activité convective locale [0, 1]
    float regionalCoverage = 0.35f;  ///< couverture nuageuse régionale [0, 1]
    float precip           = 0.0f;   ///< précipitations locales [0, 1] (>0.45 éclair nuage, >=0.80 orage/arc)
    float density          = 0.5f;   ///< densité / humidité nuageuse locale [0, 1]
};

struct WeatherFieldState {
    bool          autonomous       = false;     ///< true = fronts autonomes pilotent carte + météo locale caméra
    float         autonomousBias   = 0.0f;      ///< biais climatique global [-0.35, +0.35] en mode autonome
    float         baseDensity      = 0.55f;     ///< densité nuageuse de base utilisée en mode autonome
    float         frontScale       = 15000.0f;  ///< taille d'une cellule de front (m)
    float         windInfluence    = 1.0f;      ///< multiplicateur du vent au sol pour l'advection
    bool          localVariation   = true;      ///< fronts localisés actifs (mode manuel)
    glm::dvec2    windOffset{0.0, 0.0};         ///< dérive accumulée par le vent (m, double précision)
    glm::dvec2    phaseOffset{0.0, 0.0};        ///< décalage de phase des fronts (m, ex. « Amener un orage »)
    glm::vec2     windDirXZ{1.0f, 0.0f};        ///< dernière direction horizontale du vent
    glm::vec2     windDeltaXZ{0.0f, 0.0f};      ///< déplacement du vent sur la frame courante (m)
    std::uint64_t windUpdatedFrame = ~std::uint64_t{0};  ///< évite le double avancement / gère le fallback
    std::uint32_t generation       = 0u;        ///< incrémenté lors d'un saut de phase ou bascule autonome
    WeatherSample cameraSample{};               ///< dernier échantillon évalué à la position caméra
};

inline double WeatherFrontPeriod(const WeatherFieldState& wf) noexcept {
    return static_cast<double>(std::max(wf.frontScale, 100.0f)) * static_cast<double>(kFrontPeriodCells);
}

namespace detail {

inline glm::uvec3 Pcg3dCpu(glm::uvec3 v) noexcept {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

inline float WeatherHash(glm::ivec2 c, std::uint32_t seed) noexcept {
    const glm::uvec3 uc(static_cast<std::uint32_t>(c.x), static_cast<std::uint32_t>(c.y), seed);
    return static_cast<float>(Pcg3dCpu(uc).x >> 8u) * (1.0f / 16777216.0f);
}

inline int WrapCell(int i, int cells) noexcept {
    const int r = i % cells;
    return r < 0 ? r + cells : r;
}

inline float WeatherValueNoise(glm::vec2 p, int cells, std::uint32_t seed) noexcept {
    const glm::vec2 fl = glm::floor(p);
    const glm::vec2 f  = p - fl;
    const glm::ivec2 i(static_cast<int>(fl.x), static_cast<int>(fl.y));
    const glm::vec2  u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    const glm::ivec2 i0(WrapCell(i.x, cells), WrapCell(i.y, cells));
    const glm::ivec2 i1(WrapCell(i.x + 1, cells), WrapCell(i.y + 1, cells));
    const float a = WeatherHash(i0, seed);
    const float b = WeatherHash(glm::ivec2(i1.x, i0.y), seed);
    const float c = WeatherHash(glm::ivec2(i0.x, i1.y), seed);
    const float d = WeatherHash(i1, seed);
    return glm::mix(glm::mix(a, b, u.x), glm::mix(c, d, u.x), u.y);
}

inline float FrontsFbmCpu(glm::vec2 world, float frontScale, float period, std::uint32_t seed) noexcept {
    int         cells = std::max(1, static_cast<int>(period / frontScale + 0.5f));
    glm::vec2   p     = world / frontScale;
    float       s = 0.0f, a = 0.5f, n = 0.0f;
    for (int o = 0; o < 4; ++o) {
        s += a * WeatherValueNoise(p, cells, seed + static_cast<std::uint32_t>(o));
        n += a;
        p *= 2.0f;
        cells *= 2;
        a *= 0.5f;
    }
    return s / n;
}

}  // namespace detail

inline glm::vec2 WeatherMapCoord(glm::dvec2 worldAbsXZ, const WeatherFieldState& wf) noexcept {
    const double period = WeatherFrontPeriod(wf);
    return glm::vec2(static_cast<float>(WrapPositive(worldAbsXZ.x - wf.windOffset.x + wf.phaseOffset.x, period)),
                     static_cast<float>(WrapPositive(worldAbsXZ.y - wf.windOffset.y + wf.phaseOffset.y, period)));
}

inline WeatherSample SampleWeatherFieldAtMapCoord(glm::vec2 mapCoord, float frontScale, float period, bool autonomous,
                                                  float autonomousBias, float baseDensity, bool localVariation,
                                                  float manualCover, float manualDens, float manualRain) noexcept {
    const bool  evalFronts = autonomous || localVariation;
    const float front      = evalFronts ? detail::FrontsFbmCpu(mapCoord, frontScale, period, 3u) : 0.5f;
    const glm::vec2 convCoord(static_cast<float>(WrapPositive(static_cast<double>(mapCoord.x) * 2.0, period)),
                              static_cast<float>(WrapPositive(static_cast<double>(mapCoord.y) * 2.0, period)));
    const float conv = evalFronts ? detail::FrontsFbmCpu(convCoord, frontScale, period, 17u) : 0.5f;

    const float frontSpread = std::clamp((front - 0.28f) / 0.44f, 0.0f, 1.0f);
    const float convSpread  = std::clamp((conv - 0.28f) / 0.44f, 0.0f, 1.0f);

    WeatherSample out;
    out.frontSpread = frontSpread;
    out.convSpread  = convSpread;

    if (autonomous) {
        const float fShift  = std::clamp(frontSpread + autonomousBias, 0.0f, 1.0f);
        const float cellMod = glm::mix(0.75f, 1.25f, convSpread);
        out.regionalCoverage = glm::smoothstep(0.12f, 0.78f, fShift);
        out.precip           = glm::smoothstep(0.54f, 0.88f, fShift * cellMod);
        out.density          = std::clamp(baseDensity * 0.90f + out.precip * 0.55f + (fShift - 0.5f) * 0.40f,
                                          0.05f, 1.0f);
    } else {
        out.regionalCoverage = std::clamp(manualCover + (frontSpread - 0.5f) * (localVariation ? 0.9f : 0.0f),
                                          0.0f, 1.0f);
        out.precip           = manualRain * std::clamp(0.35f + (frontSpread - 0.45f) * 3.0f, 0.0f, 1.0f)
                             * glm::smoothstep(0.4f, 0.8f, out.regionalCoverage);
        out.density          = std::clamp(manualDens * 0.90f + out.precip * 0.55f + (frontSpread - 0.5f) * 0.40f,
                                          0.05f, 1.0f);
    }
    return out;
}

inline WeatherSample SampleWeatherAt(glm::dvec2 worldAbsXZ, const WeatherFieldState& wf, float manualCover = 0.35f,
                                     float manualDens = 0.5f, float manualRain = 0.0f) noexcept {
    const double    period   = WeatherFrontPeriod(wf);
    const glm::vec2 mapCoord = WeatherMapCoord(worldAbsXZ, wf);
    return SampleWeatherFieldAtMapCoord(mapCoord, wf.frontScale, static_cast<float>(period), wf.autonomous,
                                        wf.autonomousBias, wf.baseDensity, wf.localVariation, manualCover, manualDens,
                                        manualRain);
}

inline void AdvanceWeatherWind(WeatherFieldState& wf, glm::vec2 windDirXZ, float windSpeed, float dt,
                               std::uint64_t frameIndex) noexcept {
    if (wf.windUpdatedFrame == frameIndex) return;
    wf.windUpdatedFrame = frameIndex;
    wf.windDeltaXZ      = glm::vec2(0.0f);
    const float len     = glm::length(windDirXZ);
    if (len <= 1e-4f) return;

    const glm::vec2 d     = windDirXZ / len;
    const double    speed = static_cast<double>(windSpeed) * static_cast<double>(wf.windInfluence);
    const double    dx    = static_cast<double>(d.x) * speed * static_cast<double>(dt);
    const double    dz    = static_cast<double>(d.y) * speed * static_cast<double>(dt);
    wf.windDirXZ          = d;
    wf.windDeltaXZ        = glm::vec2(static_cast<float>(dx), static_cast<float>(dz));
    wf.windOffset.x += dx;
    wf.windOffset.y += dz;
}

struct NearestStormInfo {
    bool      found      = false;
    float     distMeters = 0.0f;
    float     precip     = 0.0f;
    glm::vec2 dirXZ{0.0f, -1.0f};
};

inline NearestStormInfo FindNearestStorm(glm::dvec2 camAbsXZ, const WeatherFieldState& wf,
                                         float maxRadiusMeters = 16000.0f, float minPrecip = 0.55f) noexcept {
    NearestStormInfo best;
    const double     period = WeatherFrontPeriod(wf);
    constexpr int    kAngles = 16;
    for (float r = 500.0f; r <= maxRadiusMeters; r += 750.0f) {
        bool  ringHit   = false;
        float bestPrec  = -1.0f;
        glm::vec2 bestDir(0.0f, -1.0f);
        for (int a = 0; a < kAngles; ++a) {
            const float ang = static_cast<float>(a) * (6.2831853f / static_cast<float>(kAngles));
            const glm::vec2 dir(std::cos(ang), std::sin(ang));
            const glm::dvec2 pt = camAbsXZ + glm::dvec2(dir) * static_cast<double>(r);
            const WeatherSample s = SampleWeatherFieldAtMapCoord(
                WeatherMapCoord(pt, wf), wf.frontScale, static_cast<float>(period), wf.autonomous,
                wf.autonomousBias, wf.baseDensity, wf.localVariation, 0.35f, 0.5f, 0.0f);
            if (s.precip >= minPrecip && s.precip > bestPrec) {
                ringHit  = true;
                bestPrec = s.precip;
                bestDir  = dir;
            }
        }
        if (ringHit) {
            best.found      = true;
            best.distMeters = r;
            best.precip     = bestPrec;
            best.dirXZ      = bestDir;
            break;
        }
    }
    return best;
}

inline bool AlignStormAheadOfCamera(glm::dvec2 camAbsXZ, glm::vec2 camForwardXZ, WeatherFieldState& wf,
                                      float aheadDistMeters = 2800.0f) noexcept {
    const float fwdLen = glm::length(camForwardXZ);
    const glm::vec2 fwd = fwdLen > 1e-4f ? (camForwardXZ / fwdLen) : glm::vec2(0.0f, -1.0f);
    const double    period = WeatherFrontPeriod(wf);
    const float     periodF = static_cast<float>(period);
    const float     scanMax = std::min(periodF, std::max(wf.frontScale, 1000.0f) * 4.0f);
    const float     step    = std::max(scanMax / 40.0f, 300.0f);

    bool      foundPeak  = false;
    float     bestScore  = -1.0f;
    glm::vec2 bestCoord(0.0f);

    for (float z = 0.0f; z < scanMax; z += step) {
        for (float x = 0.0f; x < scanMax; x += step) {
            const glm::vec2 pt(x, z);
            const WeatherSample sPeak = SampleWeatherFieldAtMapCoord(
                pt, wf.frontScale, periodF, true, wf.autonomousBias, wf.baseDensity, true, 0.35f, 0.5f, 0.0f);
            if (sPeak.precip < 0.70f) continue;

            const glm::vec2 dryPt(
                static_cast<float>(WrapPositive(static_cast<double>(pt.x) - static_cast<double>(fwd.x) * aheadDistMeters, period)),
                static_cast<float>(WrapPositive(static_cast<double>(pt.y) - static_cast<double>(fwd.y) * aheadDistMeters, period)));
            const WeatherSample sDry = SampleWeatherFieldAtMapCoord(
                dryPt, wf.frontScale, periodF, true, wf.autonomousBias, wf.baseDensity, true, 0.35f, 0.5f, 0.0f);

            const float score = sPeak.precip - 0.85f * sDry.precip;
            if (!foundPeak || score > bestScore) {
                foundPeak = true;
                bestScore = score;
                bestCoord = pt;
            }
        }
    }

    if (!foundPeak) return false;

    const glm::dvec2 targetAbs = camAbsXZ + glm::dvec2(fwd) * static_cast<double>(aheadDistMeters);
    wf.phaseOffset.x = WrapPositive(static_cast<double>(bestCoord.x) - targetAbs.x + wf.windOffset.x, period);
    wf.phaseOffset.y = WrapPositive(static_cast<double>(bestCoord.y) - targetAbs.y + wf.windOffset.y, period);
    ++wf.generation;
    return true;
}

}  // namespace env::render

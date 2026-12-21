// =============================================================================
//  src/world_engine/WorldTerrainCpu.cpp                                 [DEV 1]
// =============================================================================
#include "world_engine/WorldTerrainCpu.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "contracts/WorldContracts.hpp"

namespace env::world {
namespace {

constexpr float kOceanEarlyOut = 0.25f;

float SmoothTerrace(float x, float sharpness) {
    const float f = std::floor(x);
    return f + glm::smoothstep(0.5f - sharpness, 0.5f + sharpness, x - f);
}

float SmoothMaxCpu(float a, float b, float k) {
    const float h = std::max(k - std::abs(a - b), 0.0f) / std::max(k, 1e-5f);
    return std::max(a, b) + h * h * k * 0.25f;
}

float SoftUnitCpu(float x) {
    return 0.5f + 0.5f * (x / std::sqrt(1.0f + x * x));
}

glm::vec3 PerlinGradCpu(glm::vec2 p, int seed) {
    const glm::vec2 i  = glm::floor(p);
    const glm::vec2 f  = glm::fract(p);
    const glm::vec2 u  = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    const glm::vec2 du = 30.0f * f * f * (f * (f - 2.0f) + 1.0f);

    const glm::vec2 g00 = Hash22Cpu(i + glm::vec2(0.0f, 0.0f), seed);
    const glm::vec2 g10 = Hash22Cpu(i + glm::vec2(1.0f, 0.0f), seed);
    const glm::vec2 g01 = Hash22Cpu(i + glm::vec2(0.0f, 1.0f), seed);
    const glm::vec2 g11 = Hash22Cpu(i + glm::vec2(1.0f, 1.0f), seed);

    const float a  = glm::dot(g00, f - glm::vec2(0.0f, 0.0f));
    const float b  = glm::dot(g10, f - glm::vec2(1.0f, 0.0f));
    const float c  = glm::dot(g01, f - glm::vec2(0.0f, 1.0f));
    const float d  = glm::dot(g11, f - glm::vec2(1.0f, 1.0f));
    const float k1 = b - a, k2 = c - a, k3 = a - b - c + d;

    const float     val  = a + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    const glm::vec2 grad = g00 + (g10 - g00) * u.x + (g01 - g00) * u.y +
                           (g00 - g10 - g01 + g11) * (u.x * u.y) +
                           glm::vec2(k1 + k3 * u.y, k2 + k3 * u.x) * du;
    return {val, grad.x, grad.y};
}

float FbmSmoothCpu(glm::vec2 p, int octs, const WorldGenParams& wp) {
    float           sum = 0.0f, amp = 0.5f, norm = 0.0f;
    const glm::mat2 rot(0.7986f, -0.6018f, 0.6018f, 0.7986f);
    for (int i = 0; i < octs; ++i) {
        sum  += PerlinCpu(p, wp.seed) * amp;
        norm += amp;
        p     = (rot * p) * wp.lacunarity;
        amp  *= wp.gain;
    }
    return sum / std::max(norm, 1e-4f);
}

float RidgedMultifractalCpu(glm::vec2 p, int octs, float ridgeGain, const WorldGenParams& wp,
                            glm::vec2& outGradAcc) {
    const glm::mat2 rotStep(0.7986f, -0.6018f, 0.6018f, 0.7986f);
    glm::mat2       rotAcc(1.0f);
    float           sum = 0.0f, norm = 0.0f, amp = 1.0f, weight = 1.0f;
    outGradAcc = glm::vec2(0.0f);

    const float sharp = glm::clamp((wp.ridgeSharpness - 0.3f) / 1.7f, 0.0f, 1.0f);
    const float epsS  = glm::mix(0.022f, 0.0025f, sharp);
    const float expR  = glm::mix(1.20f, 1.75f, sharp);

    for (int i = 0; i < octs; ++i) {
        const glm::vec3 pg       = PerlinGradCpu(p, wp.seed);
        const float     v        = pg.x;
        const float     ridgeMix = 1.0f - glm::smoothstep(2.0f, 4.2f, static_cast<float>(i));

        const float s        = std::sqrt(v * v + epsS);
        const float r        = glm::clamp(1.0f - s * 1.12f, 0.0f, 1.0f);
        const float ridgeVal = std::pow(r, expR);
        const float dRidge   = (r > 1e-4f) ? (-1.12f * expR * std::pow(r, std::max(expR - 1.0f, 0.01f)) * (v / s)) : 0.0f;

        const float smoothVal = glm::clamp(v * 0.65f + 0.5f, 0.0f, 1.0f);
        const float n         = glm::mix(smoothVal, ridgeVal, ridgeMix);
        const float dn        = glm::mix(0.65f, dRidge, ridgeMix);

        outGradAcc     += glm::transpose(rotAcc) * (dn * glm::vec2(pg.y, pg.z));
        const float dmp = 1.0f / (1.0f + 0.08f * glm::dot(outGradAcc, outGradAcc));
        const float sig = n * glm::mix(1.0f, weight, ridgeMix) * dmp;

        weight = glm::clamp(ridgeVal * 1.50f, 0.25f, 1.0f);

        sum    += sig * amp;
        norm   += amp;
        p       = (rotStep * p) * wp.lacunarity;
        rotAcc  = rotStep * rotAcc;
        amp    *= (i < 3) ? ridgeGain : (ridgeGain * 0.72f);
    }
    return sum / std::max(norm, 1e-4f);
}

float AnalyticalErosionCpu(glm::vec2 worldPos, glm::vec2 slopeGrad, float baseWavelength, int octs,
                           const WorldGenParams& wp) {
    float     total = 0.0f, totalNorm = 0.0f, amp = 1.0f;
    float     wl = std::max(baseWavelength, 8.0f);
    glm::vec2 erosionGrad(0.0f);

    for (int o = 0; o < octs; ++o) {
        const glm::vec2 effSlope = slopeGrad + erosionGrad * 0.45f;
        const float     gLen     = glm::length(effSlope);
        const glm::vec2 flowDir  = (gLen > 1e-5f) ? (effSlope / gLen) : glm::vec2(1.0f, 0.0f);
        const glm::vec2 across(-flowDir.y, flowDir.x);

        const glm::vec2 q  = worldPos / wl + glm::vec2(3.7f * static_cast<float>(o), 9.1f * static_cast<float>(o));
        const glm::vec2 ip = glm::floor(q);
        const glm::vec2 fp = glm::fract(q);

        float     octVal = 0.0f;
        glm::vec2 octGrad(0.0f);

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const glm::vec2 cell = ip + glm::vec2(static_cast<float>(dx), static_cast<float>(dy));
                const glm::vec2 jit  = Hash22Cpu(cell + glm::vec2(17.3f, 41.9f), wp.seed) * 0.30f;
                const glm::vec2 d    = (glm::vec2(static_cast<float>(dx), static_cast<float>(dy)) + 0.5f + jit) - fp;
                const float     r2   = glm::dot(d, d);
                if (r2 < 1.0f) {
                    const float     t  = 1.0f - r2;
                    const float     w  = t * t;
                    const glm::vec2 dw = 4.0f * t * d;

                    const glm::vec2 h     = Hash22Cpu(cell + glm::vec2(53.1f, 11.7f), wp.seed);
                    const glm::vec2 dirO  = glm::normalize(across + flowDir * (0.22f * h.x));
                    const float     kFreq = 4.2f + 1.4f * std::abs(h.y);
                    const float     ph    = glm::dot(d, dirO) * kFreq + h.y * 1.6f;
                    const float     cph   = std::cos(ph);
                    const float     sph   = std::sin(ph);
                    const float     prof  = cph - 0.25f * (2.0f * cph * cph - 1.0f);
                    const float     dprof = sph * (cph - 1.0f);

                    octVal  += w * prof;
                    octGrad += (dw * prof + w * dprof * (-kFreq * dirO)) / wl;
                }
            }
        }

        total       += octVal * 0.65f * amp;
        totalNorm   += amp;
        erosionGrad += octGrad * 0.65f * amp * wl * 0.35f;
        wl          *= 0.52f;
        amp         *= 0.48f;
    }
    return total / std::max(totalNorm, 1e-4f);
}

float FracturedStrataCpu(float h, glm::vec2 worldPos, float scaleMeters, const WorldGenParams& wp) {
    const float s     = std::max(scaleMeters, 4.0f);
    const float warp  = PerlinCpu(worldPos / 420.0f, wp.seed) * 1.35f
                      + FbmSmoothCpu(worldPos / 95.0f, 2, wp) * 0.45f;
    const float phase = h / s + warp;
    const float frac  = phase - std::floor(phase);
    const float ledge = glm::smoothstep(0.18f, 0.42f, frac) - 0.5f * glm::smoothstep(0.65f, 0.96f, frac);
    return ledge - 0.25f;
}

glm::vec2 WarpCoordsCpu(glm::vec2 worldPos, const WorldGenParams& p) {
    if (p.domainWarp <= 0.001f) return worldPos;
    const float     safeWarp = std::min(p.domainWarp, p.mountainScale * 0.22f);
    const glm::vec2 q = worldPos / p.mountainScale;
    const glm::vec2 offset(FbmSmoothCpu(q + glm::vec2(5.2f, 1.3f), 3, p),
                           FbmSmoothCpu(q + glm::vec2(1.7f, 9.2f), 3, p));
    return worldPos + offset * safeWarp;
}

}  // namespace

glm::vec2 Hash22Cpu(glm::vec2 p, int seed) {
    p += static_cast<float>(seed) * 0.1337f;
    glm::vec3 p3 = glm::fract(glm::vec3(p.x, p.y, p.x) * glm::vec3(0.1031f, 0.1030f, 0.0973f));
    p3 += glm::dot(p3, glm::vec3(p3.y, p3.z, p3.x) + 33.33f);
    return glm::fract(glm::vec2(p3.x + p3.y, p3.x + p3.z) * glm::vec2(p3.z, p3.y)) * 2.0f - 1.0f;
}

float PerlinCpu(glm::vec2 p, int seed) {
    const glm::vec2 i = glm::floor(p);
    const glm::vec2 f = glm::fract(p);
    const glm::vec2 u = f * f * (3.0f - 2.0f * f);
    const float     a = glm::dot(Hash22Cpu(i + glm::vec2(0.0f, 0.0f), seed), f - glm::vec2(0.0f, 0.0f));
    const float     b = glm::dot(Hash22Cpu(i + glm::vec2(1.0f, 0.0f), seed), f - glm::vec2(1.0f, 0.0f));
    const float     c = glm::dot(Hash22Cpu(i + glm::vec2(0.0f, 1.0f), seed), f - glm::vec2(0.0f, 1.0f));
    const float     d = glm::dot(Hash22Cpu(i + glm::vec2(1.0f, 1.0f), seed), f - glm::vec2(1.0f, 1.0f));
    return glm::mix(glm::mix(a, b, u.x), glm::mix(c, d, u.x), u.y);
}

float PlateSizeMeters(const WorldGenParams& p) noexcept {
    return std::max(p.continentScale * 5.0f, 18000.0f);
}

glm::vec2 PlateSeedWorldPos(glm::ivec2 plateCell, const WorldGenParams& p) {
    const float     plateSize = PlateSizeMeters(p);
    const glm::vec2 cell(static_cast<float>(plateCell.x), static_cast<float>(plateCell.y));
    const glm::vec2 jit = Hash22Cpu(cell + glm::vec2(37.1f, 91.7f), p.seed) * 0.34f;
    return (cell + 0.5f + jit) * plateSize;
}

namespace {
glm::vec2 WarpClimatePosCpu(glm::vec2 worldPos, const WorldGenParams& p) {
    const float     plateSize = PlateSizeMeters(p);
    const glm::vec2 warpQ     = worldPos / (plateSize * 0.28f);
    return worldPos + glm::vec2(
        PerlinCpu(warpQ + glm::vec2(17.1f, 3.7f), p.seed),
        PerlinCpu(warpQ + glm::vec2(9.4f, 23.2f), p.seed)
    ) * (plateSize * 0.045f);
}
}  // namespace

glm::ivec2 WorldPosToPlateCell(glm::vec2 worldPos, const WorldGenParams& p) {
    // Utilise le même warp climatique que evalClimate -> la frontière de plaque CPU
    // coïncide exactement avec les côtes océaniques du shader (aucune rivière coupée en l'air).
    const glm::vec2  warped    = WarpClimatePosCpu(worldPos, p);
    const float      plateSize = PlateSizeMeters(p);
    const glm::vec2  q         = warped / plateSize;
    const glm::ivec2 ip(static_cast<int>(std::floor(q.x)), static_cast<int>(std::floor(q.y)));
    glm::ivec2       bestCell = ip;
    float            bestD2   = std::numeric_limits<float>::max();
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            const glm::ivec2 c    = ip + glm::ivec2(dx, dz);
            const glm::vec2  seed = PlateSeedWorldPos(c, p);
            const glm::vec2  diff = warped - seed;
            const float      d2   = glm::dot(diff, diff);
            if (d2 < bestD2) {
                bestD2   = d2;
                bestCell = c;
            }
        }
    }
    return bestCell;
}

namespace {
glm::vec2 EvalPlateMetricsCpu(glm::vec2 pos, const WorldGenParams& p) {
    const float     plateSize = PlateSizeMeters(p);
    const glm::vec2 q         = pos / plateSize;
    const glm::vec2 ip        = glm::floor(q);
    float           d1        = 1e9f;
    float           d2        = 1e9f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
            const glm::vec2 cell = ip + glm::vec2(static_cast<float>(dx), static_cast<float>(dz));
            const glm::vec2 jit  = Hash22Cpu(cell + glm::vec2(37.1f, 91.7f), p.seed) * 0.34f;
            const glm::vec2 seed = cell + 0.5f + jit;
            const float     d    = glm::length(q - seed);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return {0.5f * (d2 - d1) * plateSize, d1 * plateSize};
}
}  // namespace

ClimateSample EvalClimateCpu(glm::vec2 worldPos, const WorldGenParams& p) {
    ClimateSample c;
    const float     plateSize  = PlateSizeMeters(p);
    const glm::vec2 warpQ      = worldPos / (plateSize * 0.28f);
    const glm::vec2 climatePos = worldPos + glm::vec2(
        PerlinCpu(warpQ + glm::vec2(17.1f, 3.7f), p.seed),
        PerlinCpu(warpQ + glm::vec2(9.4f, 23.2f), p.seed)
    ) * (plateSize * 0.045f);

    const glm::vec2 plateM        = EvalPlateMetricsCpu(climatePos, p);
    const float     edgeNorm      = plateM.x / plateSize;
    const float     coastDetail   = PerlinCpu(climatePos / (p.continentScale * 0.55f) + glm::vec2(13.7f, 4.1f), p.seed) * 0.028f;
    const float     plateLandMask = glm::smoothstep(0.025f, 0.13f, edgeNorm + coastDetail);

    const float contRaw   = PerlinCpu(climatePos / p.continentScale, p.seed) * 0.72f
                          + PerlinCpu(climatePos / (p.continentScale * 0.42f) + glm::vec2(13.7f, 4.1f), p.seed) * 0.28f;
    const float innerCont = glm::clamp(contRaw * 1.10f + 0.52f, 0.34f, 0.96f);
    c.continentalness     = glm::mix(0.08f, innerCont, plateLandMask);

    // Océan profond (miroir de OCEAN_EARLY_OUT du shader) : tous les masques terrestres valent 0.
    if (c.continentalness < kOceanEarlyOut) return c;

    // Domain warp organique multi-échelles dédié aux frontières climatiques / végétales
    const glm::vec2 vegWarp = glm::vec2(
        PerlinCpu(climatePos / 900.0f + glm::vec2(12.4f, 51.8f), p.seed) * 0.68f
        + PerlinCpu(climatePos / 260.0f + glm::vec2(43.1f, 7.9f), p.seed) * 0.32f,
        PerlinCpu(climatePos / 900.0f + glm::vec2(67.2f, 23.5f), p.seed) * 0.68f
        + PerlinCpu(climatePos / 260.0f + glm::vec2(19.8f, 84.3f), p.seed) * 0.32f
    ) * 620.0f;
    const glm::vec2 vegPos = climatePos + vegWarp;

    // Bassin désertique super-macro (miroir exact de world_climate.glsl)
    const float desertScale = std::max(p.moistureScale * 4.2f, 18500.0f);
    const float desertRaw   = PerlinCpu(vegPos / desertScale + glm::vec2(43.7f, 19.3f), p.seed) * 0.80f
                            + PerlinCpu(vegPos / (desertScale * 0.46f) + glm::vec2(88.1f, 12.6f), p.seed) * 0.20f;
    const float desertZone  = glm::clamp(desertRaw * 1.25f + 0.5f, 0.0f, 1.0f);
    const float desertHeat  = glm::smoothstep(0.52f, 0.72f, desertZone);

    const float moistRaw = PerlinCpu(vegPos / p.moistureScale, p.seed) * 0.70f
                         + PerlinCpu(vegPos / (p.moistureScale * 0.48f) + glm::vec2(31.4f, 17.2f), p.seed) * 0.30f;
    c.moisture = glm::clamp(moistRaw * 1.18f + 0.5f - 0.55f * desertHeat, 0.0f, 1.0f);

    const float tempRaw = PerlinCpu(vegPos / (p.moistureScale * 2.4f) + glm::vec2(71.3f, 29.8f), p.seed) * 0.78f
                        + PerlinCpu(vegPos / (p.moistureScale * 0.95f) + glm::vec2(15.2f, 63.4f), p.seed) * 0.22f;
    c.temp = glm::clamp(tempRaw * 1.15f + 0.5f + 0.22f * desertHeat, 0.0f, 1.0f);

    const float coastStyle = glm::clamp(
        PerlinCpu(worldPos / (p.continentScale * 0.25f) + glm::vec2(4.2f, 8.9f), p.seed) * 1.4f + 0.5f, 0.0f, 1.0f);
    c.beachAllow = glm::smoothstep(0.35f, 0.65f, coastStyle);

    const float tectRaw = PerlinCpu(climatePos / (p.continentScale * 0.50f) + glm::vec2(53.1f, 12.4f), p.seed) * 0.75f
                        + PerlinCpu(climatePos / (p.continentScale * 0.24f) + glm::vec2(19.3f, 81.2f), p.seed) * 0.25f;
    c.tectonic = glm::clamp(tectRaw * 1.35f + 0.5f, 0.0f, 1.0f);

    const float beltN    = PerlinCpu(climatePos / (p.continentScale * 0.62f) + glm::vec2(7.3f, 41.9f), p.seed);
    const float beltMask = glm::smoothstep(0.68f, 0.98f, 1.0f - glm::clamp(beltN * beltN * 3.0f, 0.0f, 1.0f));

    const float inlandMask = glm::smoothstep(0.35f, 0.65f, c.continentalness);
    c.plateauMask          = inlandMask * glm::smoothstep(0.42f, 0.14f, c.tectonic) * (1.0f - 0.65f * beltMask);
    const float alpineBlob = glm::smoothstep(0.58f, 0.92f, c.tectonic);
    c.alpineMask           = inlandMask * std::max(alpineBlob, beltMask * 0.75f);
    c.mountainStrength     = std::max(c.alpineMask, c.plateauMask * 0.9f);

    const float nearCoast  = 1.0f - glm::smoothstep(0.12f, 0.34f, edgeNorm);
    const float aboveSea   = glm::smoothstep(0.30f, 0.36f, c.continentalness);
    const float flatCoast  = 1.0f - glm::smoothstep(0.38f, 0.52f, innerCont);
    const float lowReg     = glm::clamp(
        PerlinCpu(climatePos / (p.continentScale * 0.42f) + glm::vec2(11.4f, 27.8f), p.seed) * 1.25f + 0.5f, 0.0f, 1.0f);
    const float lowRelief  = 1.0f - glm::smoothstep(0.35f, 0.58f, lowReg);
    const float noMtn      = 1.0f - glm::smoothstep(0.0f, 0.18f, std::max(c.plateauMask, c.alpineMask));
    c.swamp                = nearCoast * aboveSea * flatCoast * lowRelief * noMtn
                           * glm::smoothstep(0.50f, 0.76f, c.moisture);

    const float noSwamp    = 1.0f - glm::smoothstep(0.05f, 0.35f, c.swamp);
    const float desertMask = glm::smoothstep(0.60f, 0.72f, desertZone)
                           * glm::smoothstep(0.30f, 0.50f, c.temp)
                           * glm::smoothstep(0.60f, 0.30f, c.moisture)
                           * noSwamp;
    const float jungleMask = glm::smoothstep(0.58f, 0.80f, c.moisture) * glm::smoothstep(0.48f, 0.72f, c.temp) * (1.0f - desertMask);
    const float forestMask = glm::smoothstep(0.38f, 0.66f, c.moisture) * (1.0f - jungleMask) * (1.0f - desertMask);

    c.desert = desertMask;
    c.jungle = jungleMask;
    c.forest = forestMask;
    c.plains = std::max(0.0f, 1.0f - desertMask - jungleMask - forestMask);

    const float invVeg = 1.0f / std::max(c.desert + c.jungle + c.forest + c.plains, 1e-4f);
    c.desert *= invVeg;
    c.jungle *= invVeg;
    c.forest *= invVeg;
    c.plains *= invVeg;
    return c;
}

float EvalMacroBaseHeightCpu(glm::vec2 worldPos, const WorldGenParams& p, ClimateSample* outClimate) {
    const ClimateSample c = EvalClimateCpu(worldPos, p);
    if (outClimate) *outClimate = c;

    // Océan profond : fond marin seul (landMask == 0), on saute tout le relief terrestre.
    if (c.continentalness < kOceanEarlyOut) {
        return p.oceanLevel - glm::mix(90.0f, 4.0f, glm::smoothstep(0.05f, 0.30f, c.continentalness))
             + PerlinCpu(worldPos / 350.0f, p.seed) * 6.0f;
    }

    // 1. Socle continental (0..700 m)
    const float coastWidth = glm::mix(0.025f, 0.085f, c.beachAllow);
    const float landMask   = glm::smoothstep(0.30f - coastWidth * 0.5f, 0.30f + coastWidth * 0.5f, c.continentalness);
    const float oceanDepth = glm::mix(90.0f, 4.0f, glm::smoothstep(0.05f, 0.30f, c.continentalness));
    const float hOcean     = p.oceanLevel - oceanDepth + PerlinCpu(worldPos / 350.0f, p.seed) * 6.0f;

    const glm::vec2 regWarp = glm::vec2(
        PerlinCpu(worldPos / (p.continentScale * 0.22f) + glm::vec2(4.3f, 18.7f), p.seed),
        PerlinCpu(worldPos / (p.continentScale * 0.22f) + glm::vec2(27.1f, 6.2f), p.seed)
    ) * (p.continentScale * 0.05f);
    const glm::vec2 regPos = worldPos + regWarp;

    const float inlandRise   = glm::smoothstep(0.30f, 0.72f, c.continentalness);
    const float regionRaw    = PerlinCpu(regPos / (p.continentScale * 0.42f) + glm::vec2(11.4f, 27.8f), p.seed) * 0.70f
                             + PerlinCpu(regPos / (p.continentScale * 0.18f) + glm::vec2(61.2f, 13.5f), p.seed) * 0.30f;
    const float regionNorm   = SoftUnitCpu(regionRaw * 2.5f);
    const float terraced     = SmoothTerrace(regionNorm * inlandRise * 3.0f, 0.26f) / 3.0f;
    const float plateauShape = glm::mix(regionNorm * inlandRise, terraced, 0.62f);

    const float valleyRaw   = std::abs(PerlinCpu(regPos / (p.continentScale * 0.26f) + glm::vec2(39.1f, 82.4f), p.seed));
    const float valleyDepth = (1.0f - glm::smoothstep(0.0f, 0.18f, valleyRaw))
                            * glm::smoothstep(0.18f, 0.55f, plateauShape) * 150.0f;

    const float swampPlain = glm::smoothstep(0.02f, 0.45f, c.swamp);
    float hBaseLand = p.oceanLevel + 4.0f + plateauShape * 660.0f - valleyDepth
                    + (1.0f - c.beachAllow) * glm::smoothstep(0.30f, 0.36f, c.continentalness) * 35.0f * (1.0f - swampPlain);
    const float inlandFloor =
        p.oceanLevel + 2.0f + glm::smoothstep(0.34f, 0.55f, c.continentalness) * (p.beachMaxHeight + 18.0f);
    hBaseLand = SmoothMaxCpu(hBaseLand, inlandFloor, 18.0f);

    const float hMarshBase = std::max(p.swampLevel + 0.15f, p.oceanLevel + 0.8f);
    hBaseLand              = glm::mix(hBaseLand, hMarshBase, swampPlain);

    float h = glm::mix(hOcean, hBaseLand, landMask);

    // Base douce des massifs (piémonts + épaulements alpins + base basse fréquence des plateaux)
    const bool      needWarp  = (c.plateauMask > 0.001f || c.alpineMask > 0.001f);
    const glm::vec2 warpedPos = needWarp ? WarpCoordsCpu(worldPos, p) : worldPos;
    if (c.plateauMask > 0.001f) {
        float       pBlend    = glm::smoothstep(0.0f, 0.90f, c.plateauMask);
        pBlend                = glm::mix(pBlend, pBlend * pBlend, 0.75f);
        const float baseShape = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 1.50f), 4, p) * 2.7f);
        const float platAmp   = std::min(p.heightAmplitude * 0.30f, 780.0f);
        h += (0.22f * baseShape * platAmp) * pBlend;
    }
    if (c.alpineMask > 0.001f) {
        const float safeAmp     = std::min(p.heightAmplitude, p.mountainScale * 0.88f);
        const float env         = glm::smoothstep(0.0f, 1.0f, c.alpineMask);
        const float foothill    = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 1.40f), 4, p) * 2.5f);
        const float tier1       = (0.04f + 0.14f * foothill) * safeAmp * glm::smoothstep(0.0f, 0.55f, env);
        const float platNoise   = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.90f) + glm::vec2(14.2f, 8.7f), 4, p) * 2.5f);
        const float tier2Smooth = (0.03f + 0.09f * platNoise) * safeAmp * glm::smoothstep(0.18f, 0.72f, env);
        h += tier1 + tier2Smooth;
    }
    return h;
}

float EvalTerrainHeightFromMacroCpu(glm::vec2 worldPos, float hMacro, const ClimateSample& c,
                                    const WorldGenParams& p, bool applySwamp) {
    float h = hMacro;
    if (c.continentalness < kOceanEarlyOut) return h;

    // 2. Micro-relief de surface (dunes & ondulations synchronisées avec world_relief.glsl)
    const float landFactor = glm::smoothstep(0.31f, 0.38f, c.continentalness);
    if (landFactor > 0.001f) {
        float relief = 0.0f;
        if (c.plains > 0.01f) {
            const float n = SoftUnitCpu(FbmSmoothCpu(worldPos / (p.mountainScale * 0.60f), 4, p) * 2.7f);
            relief += c.plains * (n * 44.0f);
        }
        if (c.desert > 0.01f) {
            const glm::vec2 windDir = glm::normalize(glm::vec2(0.85f, 0.52f));
            const glm::vec2 perpDir(-windDir.y, windDir.x);
            const float     warp  = PerlinCpu(worldPos / 300.0f, p.seed) * 80.0f;
            const float     phase = (glm::dot(worldPos, windDir) + warp) / 65.0f;
            const float     dunes = std::pow(1.0f - std::abs(std::sin(phase)), 1.5f) * 22.0f;
            const float     roll  = SoftUnitCpu(
                PerlinCpu(glm::vec2(glm::dot(worldPos, windDir) / 500.0f, glm::dot(worldPos, perpDir) / 220.0f), p.seed)
                    * 2.6f) * 38.0f;
            relief += c.desert * (dunes + roll);
        }
        if (c.forest + c.jungle > 0.01f) {
            const float n = SoftUnitCpu(FbmSmoothCpu(worldPos / (p.mountainScale * 0.48f), 5, p) * 2.9f);
            relief += (c.forest + c.jungle) * (n * 95.0f);
        }
        const float swampDamp  = 1.0f - glm::smoothstep(0.0f, 0.48f, c.swamp);
        const float coastShelf = glm::smoothstep(0.30f, 0.36f, c.continentalness)
                               * (1.0f - glm::smoothstep(0.45f, 0.65f, c.continentalness));
        const float calmPlain  = glm::mix(1.0f, 0.28f,
                                          coastShelf * glm::smoothstep(0.42f, 0.72f, c.moisture)
                                              * (1.0f - std::max(c.plateauMask, c.alpineMask)));
        const float detailMask = landFactor * glm::mix(0.25f, 1.0f, glm::smoothstep(0.32f, 0.42f, c.continentalness))
                               * swampDamp * calmPlain;
        const glm::vec2 dPos = worldPos
                             + glm::vec2(FbmSmoothCpu(worldPos / 420.0f, 2, p),
                                         FbmSmoothCpu(worldPos / 420.0f + glm::vec2(9.1f, 4.3f), 2, p)) * 35.0f;
        const float meso = FbmSmoothCpu(dPos / 360.0f + glm::vec2(12.7f, 3.1f), 2, p)
                         * glm::mix(14.0f, 24.0f, std::max(c.forest + c.jungle, c.plateauMask));
        const float microHills  = FbmSmoothCpu(worldPos / 48.0f + glm::vec2(17.4f, 5.2f), 3, p) * 3.4f * p.microReliefStrength;
        const float microGround = FbmSmoothCpu(worldPos / 18.0f + glm::vec2(2.8f, 31.6f), 2, p) * 1.1f * p.microReliefStrength;
        h += (relief * swampDamp * calmPlain + (meso + microHills + microGround) * detailMask) * landFactor;
    }

    const bool      needWarp  = c.plateauMask > 0.001f || c.alpineMask > 0.001f || c.continentalness > 0.38f;
    const glm::vec2 warpedPos = needWarp ? WarpCoordsCpu(worldPos, p) : worldPos;

    // 3. Monts isolés + érosion directionnelle
    const float hillInland = glm::smoothstep(0.38f, 0.50f, c.continentalness)
                           * (1.0f - std::max(c.plateauMask, c.alpineMask))
                           * (1.0f - glm::smoothstep(0.02f, 0.35f, c.swamp));
    if (hillInland > 0.001f) {
        const glm::vec3 spotPg   = PerlinGradCpu(warpedPos / (p.mountainScale * 1.05f) + glm::vec2(83.2f, 14.6f), p.seed);
        const float     hillMask = glm::smoothstep(0.22f, 0.78f, spotPg.x);
        if (hillMask > 0.001f) {
            const float     hillEnv  = hillMask * hillMask * (3.0f - 2.0f * hillMask);
            const glm::vec3 ridgePg = PerlinGradCpu(warpedPos / (p.mountainScale * 0.42f) + glm::vec2(3.1f, 7.7f), p.seed);
            const float     ridgeV  = ridgePg.x * 1.15f;
            const float     ridge   = glm::clamp(1.0f - std::abs(ridgeV), 0.0f, 1.0f);
            const float     ridgeExp = glm::mix(1.25f, 1.65f, glm::clamp(p.ridgeSharpness * 0.5f, 0.0f, 1.0f));
            const float     signR   = (ridgeV >= 0.0f) ? 1.0f : -1.0f;
            const glm::vec2 hillGrad = glm::vec2(spotPg.y, spotPg.z) + glm::vec2(ridgePg.y, ridgePg.z) * (-signR * 0.75f);
            const float     erosion  = AnalyticalErosionCpu(warpedPos, hillGrad, p.mountainScale * 0.17f, 3, p);
            const float     flankW   = glm::clamp(glm::length(hillGrad) * 0.85f, 0.0f, 1.0f) * glm::smoothstep(0.05f, 0.55f, hillMask);
            const float     crinkles = FbmSmoothCpu(warpedPos / (p.mountainScale * 0.14f) + glm::vec2(19.3f, 6.1f), 4, p) * 38.0f
                                     + FbmSmoothCpu(warpedPos / 26.0f + glm::vec2(8.1f, 21.4f), 2, p) * 10.0f * p.microReliefStrength;
            const float     hillBody = SmoothMaxCpu(0.0f, 190.0f + std::pow(ridge, ridgeExp) * 410.0f + crinkles
                                                              + erosion * 34.0f * p.erosionStrength * flankW, 24.0f);
            h += hillEnv * hillBody * hillInland;
        }
    }

    // 4. Plateaux en 4 niveaux (sans Voronoi ; érosion + talus + strates)
    if (c.plateauMask > 0.001f) {
        float blend = glm::smoothstep(0.0f, 0.90f, c.plateauMask);
        blend       = glm::mix(blend, blend * blend, 0.75f);
        const glm::vec3 macroPg   = PerlinGradCpu(warpedPos / (p.mountainScale * 1.50f), p.seed);
        const float     baseShape = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 1.50f), 4, p) * 2.7f);
        const glm::vec3 edgePg    = PerlinGradCpu(warpedPos / (p.mountainScale * 0.34f) + glm::vec2(19.4f, 7.2f), p.seed);
        const float     edgeBreak = FbmSmoothCpu(warpedPos / (p.mountainScale * 0.34f) + glm::vec2(19.4f, 7.2f), 4, p) * 0.24f
                                  + PerlinCpu(warpedPos / (p.mountainScale * 0.13f) + glm::vec2(3.7f, 29.1f), p.seed) * 0.07f;
        const float tierInput = baseShape * 4.0f + edgeBreak;
        const float terraced  = SmoothTerrace(tierInput, 0.24f) / 4.0f;
        const float profile   = glm::mix(baseShape, terraced, 0.78f);
        const float r         = tierInput - std::floor(tierInput);
        const float cliffMask = glm::smoothstep(0.24f, 0.48f, r) * (1.0f - glm::smoothstep(0.52f, 0.76f, r));
        const float talusMask = glm::smoothstep(0.10f, 0.28f, r) * (1.0f - glm::smoothstep(0.30f, 0.48f, r));
        const float flatMask  = 1.0f - glm::clamp(cliffMask + talusMask * 0.5f, 0.0f, 1.0f);
        const glm::vec2 escGrad = glm::vec2(macroPg.y, macroPg.z) * 1.35f + glm::vec2(edgePg.y, edgePg.z) * 0.45f;
        const float gullies   = AnalyticalErosionCpu(warpedPos, escGrad, p.mountainScale * 0.14f, 3, p);
        const float platAmp   = std::min(p.heightAmplitude * 0.30f, 780.0f);
        const float talusNoise = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.07f), 3, p) * 2.7f);
        const float meadowFade = glm::smoothstep(0.0f, 0.15f, profile);
        const float meadowMacro = FbmSmoothCpu(warpedPos / (p.mountainScale * 0.36f), 4, p) * (p.heightAmplitude * 0.028f) * meadowFade;
        const float buttes      = std::pow(SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.22f) + glm::vec2(27.1f, 8.4f), 3, p) * 2.8f), 2.0f)
                                * (p.heightAmplitude * 0.024f) * flatMask;
        const float meadowMicro = FbmSmoothCpu(warpedPos / 36.0f + glm::vec2(31.2f, 4.8f), 3, p) * (p.heightAmplitude * 0.008f) * p.microReliefStrength * meadowFade;
        float plateauH = (profile - 0.22f * baseShape) * platAmp
                       + gullies * (p.heightAmplitude * 0.032f) * cliffMask * p.erosionStrength
                       + talusNoise * (p.heightAmplitude * 0.020f) * talusMask * (0.5f + 0.5f * p.erosionStrength)
                       + meadowMacro + buttes + meadowMicro;
        const float strataScale = std::max(platAmp * 0.045f, 12.0f);
        plateauH += FracturedStrataCpu(plateauH, warpedPos, strataScale, p) * (strataScale * 0.14f) * cliffMask * p.strataStrength;
        h += plateauH * blend;
    }

    // 5. Montagnes alpines : grandes crêtes, ravines dendritiques, cônes d'éboulis & strates fracturées
    if (c.alpineMask > 0.001f) {
        const float safeAmp    = std::min(p.heightAmplitude, p.mountainScale * 0.88f);
        const float env        = glm::smoothstep(0.0f, 1.0f, c.alpineMask);
        const float tier2Blend = glm::smoothstep(0.18f, 0.72f, env);

        const float platNoise   = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.90f) + glm::vec2(14.2f, 8.7f), 4, p) * 2.5f);
        const float edgeBreak   = FbmSmoothCpu(warpedPos / (p.mountainScale * 0.32f) + glm::vec2(3.1f, 19.4f), 3, p) * 0.14f;
        const float platPhase   = platNoise * 2.0f + edgeBreak;
        const float tier2       = (0.05f + 0.20f * glm::mix(platNoise, SmoothTerrace(platPhase, 0.34f) / 2.0f, 0.55f))
                                * safeAmp * tier2Blend;
        const float tier2Smooth = (0.03f + 0.09f * platNoise) * safeAmp * tier2Blend;
        const float tier2Detail = tier2 - tier2Smooth;

        const float pr            = platPhase - std::floor(platPhase);
        const float tierSlopeMask = glm::smoothstep(0.22f, 0.48f, pr) * (1.0f - glm::smoothstep(0.52f, 0.78f, pr));

        const float summitCluster = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.95f) + glm::vec2(41.3f, 27.9f), 3, p) * 2.6f);
        const float tier3Blend    = glm::smoothstep(0.32f, 0.88f, env) * glm::smoothstep(0.20f, 0.72f, summitCluster);

        const glm::mat2 rotTect(0.866f, -0.5f, 0.5f, 0.866f);
        const glm::vec2 tectonicPos = (rotTect * warpedPos) * glm::vec2(1.0f, 0.80f);
        glm::vec2       gradAcc(0.0f);
        const int       effOcts = std::max(std::min(std::max(p.octaves, 6), 9), 3);
        const float     ridges  = RidgedMultifractalCpu(tectonicPos / (p.mountainScale * 1.05f), effOcts,
                                                        std::min(p.gain * 0.96f, 0.50f), p, gradAcc);
        const float domeBase = SoftUnitCpu(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.78f) + glm::vec2(63.4f, 18.2f), 4, p) * 2.5f);
        const float tier3    = glm::mix(domeBase * 0.48f, ridges, 0.88f) * (safeAmp * 0.66f) * tier3Blend;

        const glm::vec2 worldGrad = glm::transpose(rotTect) * gradAcc;
        const float     flankMask = glm::clamp(glm::smoothstep(0.14f, 0.68f, glm::length(worldGrad)) * tier3Blend
                                               + tierSlopeMask * tier2Blend * 0.65f, 0.0f, 1.0f);
        const float gullies    = AnalyticalErosionCpu(warpedPos, worldGrad, p.mountainScale * 0.20f, 3, p);
        const float gullyCarve = gullies * (safeAmp * 0.068f) * flankMask * p.erosionStrength;
        const float talusZone  = glm::smoothstep(0.06f, 0.26f, tier3Blend)
                               * (1.0f - glm::smoothstep(0.32f, 0.62f, tier3Blend)) * flankMask;
        const float talusNoise = SoftUnitCpu(FbmSmoothCpu(warpedPos / 44.0f + glm::vec2(13.7f, 29.3f), 3, p) * 2.5f);
        const float talusDep   = talusNoise * (safeAmp * 0.024f) * talusZone * p.erosionStrength;
        const float cragDetail = FbmSmoothCpu(warpedPos / 34.0f + glm::vec2(7.3f, 19.8f), 3, p)
                               * (safeAmp * 0.015f) * flankMask * p.microReliefStrength;

        float alpineH = tier2Detail + tier3 + gullyCarve + talusDep + cragDetail;
        if (alpineH > 120.0f) {
            const float strataScale = std::max(safeAmp * 0.038f, 16.0f);
            const float strataMask  = glm::smoothstep(120.0f, 680.0f, alpineH) * flankMask;
            alpineH += FracturedStrataCpu(alpineH, warpedPos, strataScale, p) * (strataScale * 0.14f) * strataMask * p.strataStrength;
        }
        h += alpineH;
    }

    // 6. Mosaïque de bayou (îlots émergés & chenaux peu profonds)
    if (applySwamp && c.swamp > 0.001f) {
        const float     basinBlend = glm::smoothstep(0.18f, 0.58f, c.swamp);
        const float     waterBase  = std::max(p.swampLevel, p.oceanLevel + 0.5f);
        const glm::vec2 chWarp     = worldPos
                                   + glm::vec2(PerlinCpu(worldPos / 110.0f, p.seed),
                                               PerlinCpu(worldPos / 110.0f + glm::vec2(5.2f, 8.7f), p.seed)) * 26.0f;
        const float chN         = std::abs(PerlinCpu(chWarp / 85.0f + glm::vec2(3.4f, 11.2f), p.seed));
        const float channel     = 1.0f - glm::smoothstep(0.0f, 0.22f, chN);
        const float macroIsland = PerlinCpu(worldPos / 72.0f + glm::vec2(17.1f, 4.3f), p.seed) * 0.65f
                                + PerlinCpu(worldPos / 26.0f + glm::vec2(8.4f, 21.7f), p.seed) * 0.35f;
        const float microBump   = PerlinCpu(worldPos / 11.0f + glm::vec2(2.7f, 13.9f), p.seed) * 0.16f;
        const float islandH     = SmoothMaxCpu(waterBase + 0.38f + macroIsland * 1.15f + microBump - channel * 1.15f,
                                               p.oceanLevel + 0.25f, 0.35f);
        h = glm::mix(h, islandH, basinBlend);
    }
    return h;
}

float EvalTerrainHeightCpu(glm::vec2 worldPos, const WorldGenParams& p, ClimateSample* outClimate) {
    ClimateSample c;
    const float   hMacro = EvalMacroBaseHeightCpu(worldPos, p, &c);
    if (outClimate) *outClimate = c;
    return EvalTerrainHeightFromMacroCpu(worldPos, hMacro, c, p, true);
}

glm::vec2 EstimateChunkHeightRange(glm::ivec2 chunkCoord, const WorldGenParams& p) {
    float           minMacro    = std::numeric_limits<float>::max();
    float           maxMacro    = std::numeric_limits<float>::lowest();
    bool            anyLand     = false;
    float           maxAlpine   = 0.0f;
    float           maxPlateau  = 0.0f;
    float           maxHillMask = 0.0f;
    const glm::vec2 origin      = glm::vec2(chunkCoord) * kChunkSizeMeters;
    constexpr int   kGrid       = 3;
    for (int y = 0; y < kGrid; ++y) {
        for (int x = 0; x < kGrid; ++x) {
            const glm::vec2 pos = origin + glm::vec2(x, y) * (kChunkSizeMeters / float(kGrid - 1));
            ClimateSample   c{};
            const float     h   = EvalMacroBaseHeightCpu(pos, p, &c);
            minMacro = std::min(minMacro, h);
            maxMacro = std::max(maxMacro, h);

            if (c.continentalness >= kOceanEarlyOut) {
                anyLand    = true;
                maxAlpine  = std::max(maxAlpine, c.alpineMask);
                maxPlateau = std::max(maxPlateau, c.plateauMask);

                if (c.continentalness > 0.34f && std::max(c.plateauMask, c.alpineMask) < 0.95f) {
                    const float inlandFactor = glm::smoothstep(0.36f, 0.50f, c.continentalness)
                                             * (1.0f - std::max(c.plateauMask, c.alpineMask))
                                             * (1.0f - glm::smoothstep(0.02f, 0.35f, c.swamp));
                    const float effInland = std::max(inlandFactor, (c.continentalness > 0.34f && c.swamp < 0.35f) ? 0.15f : 0.0f);
                    if (effInland > 0.001f) {
                        const glm::vec2 warpedPos = WarpCoordsCpu(pos, p);
                        const float     spot      = PerlinCpu(warpedPos / (p.mountainScale * 1.05f) + glm::vec2(83.2f, 14.6f), p.seed);
                        const float     hm        = glm::smoothstep(0.10f, 0.72f, spot);
                        maxHillMask               = std::max(maxHillMask, hm * effInland);
                    }
                }
            }
        }
    }

    if (!anyLand) {
        return {minMacro - 20.0f, std::min(maxMacro + 12.0f, p.oceanLevel - 1.0f)};
    }

    const float safeAmp     = std::min(p.heightAmplitude, p.mountainScale * 0.88f);
    const float platAmp     = std::min(p.heightAmplitude * 0.30f, 780.0f);
    float       detailUpper = 65.0f;
    if (maxAlpine > 0.001f) {
        detailUpper += safeAmp * (0.88f * glm::smoothstep(0.0f, 1.0f, std::min(maxAlpine + 0.12f, 1.0f)) + 0.14f);
    }
    if (maxPlateau > 0.001f) {
        detailUpper += platAmp * 0.90f * glm::smoothstep(0.0f, 0.90f, std::min(maxPlateau + 0.12f, 1.0f))
                     + p.heightAmplitude * 0.09f;
    }
    if (maxHillMask > 0.001f) {
        detailUpper += 650.0f * maxHillMask;
    }

    const float slopeMargin = p.heightAmplitude * 0.08f + 40.0f;
    const float minBound    = std::min(minMacro - p.heightAmplitude * 0.12f - p.riverDepth - 140.0f, p.oceanLevel - 10.0f);
    return {minBound, maxMacro + detailUpper + slopeMargin};
}

}  // namespace env::world

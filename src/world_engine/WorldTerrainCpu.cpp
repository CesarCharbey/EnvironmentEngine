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

float SmoothTerrace(float x, float sharpness) {
    const float f = std::floor(x);
    return f + glm::smoothstep(0.5f - sharpness, 0.5f + sharpness, x - f);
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

float RidgedMultifractalCpu(glm::vec2 p, int octs, float ridgeGain, const WorldGenParams& wp) {
    const glm::mat2 rotStep(0.7986f, -0.6018f, 0.6018f, 0.7986f);
    glm::mat2       rotAcc(1.0f);
    float           sum = 0.0f, norm = 0.0f, amp = 1.0f, weight = 1.0f;
    glm::vec2       gradAcc(0.0f);

    for (int i = 0; i < octs; ++i) {
        const glm::vec3 pg  = PerlinGradCpu(p, wp.seed);
        const float     v   = pg.x;
        const float     s   = std::sqrt(v * v + 0.004f);
        const float     r   = glm::clamp(1.0f - s * 1.08f, 0.0f, 1.0f);
        const float     n   = r * r;
        const float     dn  = (r > 0.0f) ? (-2.16f * r * (v / s)) : 0.0f;

        gradAcc        += glm::transpose(rotAcc) * (dn * glm::vec2(pg.y, pg.z));
        const float dmp = 1.0f / (1.0f + 0.08f * glm::dot(gradAcc, gradAcc));
        const float sig = n * weight * dmp;
        weight          = glm::clamp(sig * 1.6f + 0.2f, 0.25f, 1.0f);

        sum    += sig * amp;
        norm   += amp;
        p       = (rotStep * p) * wp.lacunarity;
        rotAcc  = rotStep * rotAcc;
        amp    *= ridgeGain;
    }
    return sum / std::max(norm, 1e-4f);
}

glm::vec2 WarpCoordsCpu(glm::vec2 worldPos, const WorldGenParams& p) {
    if (p.domainWarp <= 0.001f) return worldPos;
    const glm::vec2 q = worldPos / p.mountainScale;
    const glm::vec2 offset(FbmSmoothCpu(q + glm::vec2(5.2f, 1.3f), 3, p),
                           FbmSmoothCpu(q + glm::vec2(1.7f, 9.2f), 3, p));
    return worldPos + offset * p.domainWarp;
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

ClimateSample EvalClimateCpu(glm::vec2 worldPos, const WorldGenParams& p) {
    ClimateSample c;
    const glm::vec2 warpQ = worldPos / (p.continentScale * 0.45f);
    const glm::vec2 climatePos = worldPos + glm::vec2(
        PerlinCpu(warpQ + glm::vec2(17.1f, 3.7f), p.seed),
        PerlinCpu(warpQ + glm::vec2(9.4f, 23.2f), p.seed)
    ) * (p.continentScale * 0.06f);

    const float contRaw = PerlinCpu(climatePos / p.continentScale, p.seed) * 0.72f
                        + PerlinCpu(climatePos / (p.continentScale * 0.42f) + glm::vec2(13.7f, 4.1f), p.seed) * 0.28f;
    c.continentalness = glm::clamp(contRaw * 1.15f + 0.48f, 0.0f, 1.0f);

    const float moistRaw = PerlinCpu(climatePos / p.moistureScale, p.seed) * 0.70f
                         + PerlinCpu(climatePos / (p.moistureScale * 0.48f) + glm::vec2(31.4f, 17.2f), p.seed) * 0.30f;
    c.moisture = glm::clamp(moistRaw * 1.18f + 0.5f, 0.0f, 1.0f);

    const float tempRaw = PerlinCpu(climatePos / (p.moistureScale * 1.3f) + glm::vec2(71.3f, 29.8f), p.seed);
    c.temp = glm::clamp(tempRaw * 1.15f + 0.5f, 0.0f, 1.0f);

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

    const float lowBasin = glm::smoothstep(0.30f, 0.35f, c.continentalness)
                         * (1.0f - glm::smoothstep(0.40f, 0.46f, c.continentalness));
    c.swamp = lowBasin * glm::smoothstep(0.64f, 0.80f, c.moisture) * (1.0f - std::max(c.plateauMask, c.alpineMask));

    c.desert = glm::smoothstep(0.42f, 0.24f, c.moisture) * glm::smoothstep(0.42f, 0.62f, c.temp);
    c.jungle = glm::smoothstep(0.62f, 0.78f, c.moisture) * glm::smoothstep(0.52f, 0.72f, c.temp);
    c.forest = glm::smoothstep(0.44f, 0.62f, c.moisture) * (1.0f - c.jungle);
    c.plains = std::max(0.0f, 1.0f - c.desert - c.jungle - c.forest);

    const float invVeg = 1.0f / std::max(c.desert + c.jungle + c.forest + c.plains, 1e-4f);
    c.desert *= invVeg;
    c.jungle *= invVeg;
    c.forest *= invVeg;
    c.plains *= invVeg;
    return c;
}

float EvalTerrainHeightCpu(glm::vec2 worldPos, const WorldGenParams& p, ClimateSample* outClimate) {
    const ClimateSample c = EvalClimateCpu(worldPos, p);
    if (outClimate) *outClimate = c;

    // 1. Socle continental (0..700 m)
    const float coastWidth = glm::mix(0.025f, 0.085f, c.beachAllow);
    const float landMask   = glm::smoothstep(0.30f - coastWidth * 0.5f, 0.30f + coastWidth * 0.5f, c.continentalness);
    const float oceanDepth = glm::mix(90.0f, 4.0f, glm::smoothstep(0.05f, 0.30f, c.continentalness));
    const float hOcean     = p.oceanLevel - oceanDepth;

    const glm::vec2 regWarp = glm::vec2(
        PerlinCpu(worldPos / (p.continentScale * 0.22f) + glm::vec2(4.3f, 18.7f), p.seed),
        PerlinCpu(worldPos / (p.continentScale * 0.22f) + glm::vec2(27.1f, 6.2f), p.seed)
    ) * (p.continentScale * 0.05f);
    const glm::vec2 regPos = worldPos + regWarp;

    const float inlandRise   = glm::smoothstep(0.30f, 0.72f, c.continentalness);
    const float regionRaw    = PerlinCpu(regPos / (p.continentScale * 0.42f) + glm::vec2(11.4f, 27.8f), p.seed) * 0.70f
                             + PerlinCpu(regPos / (p.continentScale * 0.18f) + glm::vec2(61.2f, 13.5f), p.seed) * 0.30f;
    const float regionNorm   = glm::clamp(regionRaw * 1.25f + 0.5f, 0.0f, 1.0f);
    const float terraced     = SmoothTerrace(regionNorm * inlandRise * 3.0f, 0.26f) / 3.0f;
    const float plateauShape = glm::mix(regionNorm * inlandRise, terraced, 0.62f);

    const float valleyRaw   = std::abs(PerlinCpu(regPos / (p.continentScale * 0.26f) + glm::vec2(39.1f, 82.4f), p.seed));
    const float valleyDepth = (1.0f - glm::smoothstep(0.0f, 0.18f, valleyRaw))
                            * glm::smoothstep(0.18f, 0.55f, plateauShape) * 150.0f;

    float hBaseLand = p.oceanLevel + 4.0f + plateauShape * 660.0f - valleyDepth
                    + (1.0f - c.beachAllow) * glm::smoothstep(0.30f, 0.36f, c.continentalness) * 35.0f;
    hBaseLand = std::max(hBaseLand, p.oceanLevel + 2.0f);

    float h = glm::mix(hOcean, hBaseLand, landMask);

    // 2. Micro-relief de surface
    const float landFactor = glm::smoothstep(0.31f, 0.38f, c.continentalness);
    if (landFactor > 0.001f) {
        float relief = 0.0f;
        if (c.plains > 0.01f) {
            const float n = glm::clamp(FbmSmoothCpu(worldPos / (p.mountainScale * 0.60f), 4, p) * 1.35f + 0.5f, 0.0f, 1.0f);
            relief += c.plains * (n * 44.0f);
        }
        if (c.desert > 0.01f) relief += c.desert * 36.0f;
        if (c.forest + c.jungle > 0.01f) {
            const float n = glm::clamp(FbmSmoothCpu(worldPos / (p.mountainScale * 0.48f), 4, p) * 1.45f + 0.5f, 0.0f, 1.0f);
            relief += (c.forest + c.jungle) * (n * 95.0f);
        }
        const float detailMask = landFactor * glm::mix(0.25f, 1.0f, glm::smoothstep(0.32f, 0.42f, c.continentalness))
                               * (1.0f - 0.85f * c.swamp);
        const float meso = FbmSmoothCpu(worldPos / 360.0f + glm::vec2(12.7f, 3.1f), 3, p)
                         * glm::mix(18.0f, 32.0f, std::max(c.forest + c.jungle, c.plateauMask));
        h += (relief + meso * detailMask) * landFactor;
    }

    const glm::vec2 warpedPos = landFactor > 0.001f ? WarpCoordsCpu(worldPos, p) : worldPos;

    // 3. Monts isolés
    const float hillInland = glm::smoothstep(0.38f, 0.50f, c.continentalness) * (1.0f - std::max(c.plateauMask, c.alpineMask));
    if (hillInland > 0.001f) {
        const float spotNoise = PerlinCpu(warpedPos / (p.mountainScale * 1.05f) + glm::vec2(83.2f, 14.6f), p.seed);
        const float hillMask  = glm::smoothstep(0.26f, 0.72f, spotNoise);
        if (hillMask > 0.001f) {
            const float ridge = glm::clamp(
                1.0f - std::abs(PerlinCpu(warpedPos / (p.mountainScale * 0.42f) + glm::vec2(3.1f, 7.7f), p.seed) * 1.15f),
                0.0f, 1.0f);
            h += (hillMask * hillMask) * (190.0f + std::pow(ridge, 1.35f) * 410.0f) * hillInland;
        }
    }

    // 4. Plateaux en 4 niveaux (sans Voronoi)
    if (c.plateauMask > 0.001f) {
        float blend     = glm::smoothstep(0.0f, 0.90f, c.plateauMask);
        blend           = glm::mix(blend, blend * blend, 0.75f);
        const float baseShape = glm::clamp(FbmSmoothCpu(warpedPos / (p.mountainScale * 1.50f), 4, p) * 1.35f + 0.5f, 0.0f, 1.0f);
        const float edgeBreak = FbmSmoothCpu(warpedPos / (p.mountainScale * 0.34f) + glm::vec2(19.4f, 7.2f), 3, p) * 0.24f;
        const float tierInput = baseShape * 4.0f + edgeBreak;
        const float terraced  = SmoothTerrace(tierInput, 0.24f) / 4.0f;
        const float profile   = glm::mix(baseShape, terraced, 0.78f);
        const float platAmp   = std::min(p.heightAmplitude * 0.30f, 780.0f);
        h += std::max(0.0f, profile * platAmp) * blend;
    }

    // 5. Montagnes alpines multi-niveaux + grandes crêtes
    if (c.alpineMask > 0.001f) {
        const float safeAmp = std::min(p.heightAmplitude, p.mountainScale * 0.88f);
        const float env     = glm::smoothstep(0.0f, 1.0f, c.alpineMask);

        const float foothill = glm::clamp(FbmSmoothCpu(warpedPos / (p.mountainScale * 1.40f), 4, p) * 1.25f + 0.5f, 0.0f, 1.0f);
        const float tier1    = (0.04f + 0.14f * foothill) * safeAmp * glm::smoothstep(0.0f, 0.55f, env);

        const float platNoise = glm::clamp(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.90f) + glm::vec2(14.2f, 8.7f), 3, p) * 1.25f + 0.5f, 0.0f, 1.0f);
        const float edgeBreak = FbmSmoothCpu(warpedPos / (p.mountainScale * 0.32f) + glm::vec2(3.1f, 19.4f), 2, p) * 0.14f;
        const float platPhase = platNoise * 2.0f + edgeBreak;
        const float tier2     = (0.05f + 0.20f * glm::mix(platNoise, SmoothTerrace(platPhase, 0.34f) / 2.0f, 0.55f))
                              * safeAmp * glm::smoothstep(0.18f, 0.72f, env);

        const float summitCluster = glm::clamp(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.95f) + glm::vec2(41.3f, 27.9f), 3, p) * 1.30f + 0.5f, 0.0f, 1.0f);
        const float tier3Blend    = glm::smoothstep(0.32f, 0.88f, env) * glm::smoothstep(0.20f, 0.72f, summitCluster);

        const glm::vec2 tectonicPos((0.866f * warpedPos.x + 0.5f * warpedPos.y) * 1.0f,
                                    (-0.5f * warpedPos.x + 0.866f * warpedPos.y) * 0.80f);
        const float ridges   = RidgedMultifractalCpu(tectonicPos / (p.mountainScale * 1.05f), std::min(p.octaves, 5),
                                                     std::min(p.gain * 0.96f, 0.48f), p);
        const float domeBase = glm::clamp(FbmSmoothCpu(warpedPos / (p.mountainScale * 0.78f) + glm::vec2(63.4f, 18.2f), 3, p) * 1.25f + 0.5f, 0.0f, 1.0f);
        const float tier3    = glm::mix(domeBase * 0.55f, ridges, 0.85f) * (safeAmp * 0.66f) * tier3Blend;

        h += std::max(0.0f, tier1 + tier2 + tier3);
    }

    // 6. Cuvette de marais
    if (c.swamp > 0.001f) {
        const float basinBlend = glm::smoothstep(0.25f, 0.60f, c.swamp);
        const float hSwamp     = std::max(p.swampLevel - 0.6f, p.oceanLevel + 0.3f);
        h = glm::mix(h, hSwamp, basinBlend);
    }
    return h;
}

glm::vec2 EstimateChunkHeightRange(glm::ivec2 chunkCoord, const WorldGenParams& p) {
    float           minH   = std::numeric_limits<float>::max();
    float           maxH   = std::numeric_limits<float>::lowest();
    const glm::vec2 origin = glm::vec2(chunkCoord) * kChunkSizeMeters;
    constexpr int   kGrid  = 5;
    for (int y = 0; y < kGrid; ++y) {
        for (int x = 0; x < kGrid; ++x) {
            const glm::vec2 pos = origin + glm::vec2(x, y) * (kChunkSizeMeters / float(kGrid - 1));
            const float     h   = EvalTerrainHeightCpu(pos, p);
            minH = std::min(minH, h);
            maxH = std::max(maxH, h);
        }
    }
    const float detailMargin = p.heightAmplitude * 0.12f + 40.0f;
    return {minH - detailMargin - p.riverDepth - 68.0f, maxH + detailMargin};
}

}  // namespace env::world

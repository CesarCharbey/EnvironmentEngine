// =============================================================================
//  src/world_engine/CaveSurfaceNets.cpp                                 [DEV 1]
// =============================================================================
#include "world_engine/CaveSurfaceNets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "contracts/WorldContracts.hpp"
#include "world_engine/WorldTerrainCpu.hpp"

namespace env::world {
namespace {

inline float SmoothStep(float e0, float e1, float x) noexcept {
    const float t = glm::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float SmoothMaxPoly(float a, float b, float k) noexcept {
    const float h = std::max(k - std::abs(a - b), 0.0f) / std::max(k, 1e-4f);
    return std::max(a, b) + h * h * k * 0.25f;
}

// -----------------------------------------------------------------------------
// Bruit 3D déterministe C2 pour parois / plafonds rocheux
// -----------------------------------------------------------------------------
inline float Hash13(int x, int y, int z, std::uint32_t seed) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393u
                    ^ static_cast<std::uint32_t>(y) * 668265263u
                    ^ static_cast<std::uint32_t>(z) * 2147483647u
                    ^ (seed * 1597334677u);
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return static_cast<float>(h & 0x00FFFFFFu) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

float ValueNoise3D(glm::vec3 p, int seed) noexcept {
    const float fx = std::floor(p.x), fy = std::floor(p.y), fz = std::floor(p.z);
    const int   ix = static_cast<int>(fx), iy = static_cast<int>(fy), iz = static_cast<int>(fz);
    const float tx = p.x - fx, ty = p.y - fy, tz = p.z - fz;
    const auto  quint = [](float t) noexcept { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); };
    const float ux = quint(tx), uy = quint(ty), uz = quint(tz);

    const std::uint32_t s   = static_cast<std::uint32_t>(seed);
    const float         c00 = glm::mix(Hash13(ix, iy, iz, s),     Hash13(ix + 1, iy, iz, s),     ux);
    const float         c10 = glm::mix(Hash13(ix, iy + 1, iz, s), Hash13(ix + 1, iy + 1, iz, s), ux);
    const float         c01 = glm::mix(Hash13(ix, iy, iz + 1, s), Hash13(ix + 1, iy, iz + 1, s), ux);
    const float         c11 = glm::mix(Hash13(ix, iy + 1, iz + 1, s), Hash13(ix + 1, iy + 1, iz + 1, s), ux);
    return glm::mix(glm::mix(c00, c10, uy), glm::mix(c01, c11, uy), uz);
}

float Fbm3D(glm::vec3 p, int seed) noexcept {
    float sum = 0.0f, amp = 0.55f, norm = 0.0f;
    for (int i = 0; i < 3; ++i) {
        sum  += ValueNoise3D(p, seed + i * 71) * amp;
        norm += amp;
        p    *= 2.07f;
        amp  *= 0.48f;
    }
    return sum / norm;
}

// -----------------------------------------------------------------------------
// Miroir CPU 2D de applyDrainageValleyAndRiver (shaders/world/world_hydrology.glsl)
// -----------------------------------------------------------------------------
glm::vec2 ApplyMeanderOffset(glm::vec2 wp, float mtnFactor, const WorldGenParams& p) {
    if (p.meanderStrength <= 0.01f) return wp;
    const glm::vec2 mq       = wp / 300.0f;
    const float     safeMean = std::min(p.meanderStrength, 32.0f)
                             * glm::mix(1.0f, 0.12f, SmoothStep(0.05f, 0.35f, mtnFactor));
    return wp + glm::vec2(PerlinCpu(mq + glm::vec2(3.1f, 7.4f), p.seed),
                          PerlinCpu(mq + glm::vec2(8.2f, 1.9f), p.seed)) * safeMean;
}

void EvalCarvedColumn(glm::vec2 wp, const std::vector<const MacroEdge*>& localEdges, const WorldGenParams& p,
                      float& outUncarved, float& outCarved, float& outMtnFactor) {
    ClimateSample c;
    const float   hMacro   = EvalMacroBaseHeightCpu(wp, p, &c);
    outMtnFactor           = std::max(c.alpineMask, c.plateauMask);

    if (c.continentalness < 0.25f || localEdges.empty()) {
        const float hFull = EvalTerrainHeightFromMacroCpu(wp, hMacro, c, p, true);
        outUncarved = hFull;
        outCarved   = hFull;
        return;
    }

    const float hNoSwamp = EvalTerrainHeightFromMacroCpu(wp, hMacro, c, p, false);
    const float hDetail  = hNoSwamp - hMacro;
    outUncarved          = hNoSwamp;

    const glm::vec2 meanderPos = ApplyMeanderOffset(wp, outMtnFactor, p);
    float           minSdf     = 500.0f;
    float           secSdf     = 500.0f;
    float           bestAlt    = 0.0f;
    float           secAlt     = 0.0f;
    float           bestWidth  = 0.0f;
    float           bestTunnel = 0.0f;
    float           secTunnel  = 0.0f;
    float           bestIsLake = 0.0f;
    float           altNum     = 0.0f;
    float           tunNum     = 0.0f;
    float           altDen     = 0.0f;

    for (const MacroEdge* e : localEdges) {
        const bool      isLakeEdge = (e->w1 < 0.0f);
        const glm::vec2 pa         = (isLakeEdge ? wp : meanderPos) - e->p0;
        const glm::vec2 ba         = e->p1 - e->p0;
        const float     ba2        = glm::dot(ba, ba);
        const float     t          = (ba2 > 1e-4f) ? glm::clamp(glm::dot(pa, ba) / ba2, 0.0f, 1.0f) : 0.0f;
        float           w, d, alt, tun;
        if (isLakeEdge) {
            const float shoreNoise = PerlinCpu(wp / 32.0f + glm::vec2(9.3f, 4.7f), p.seed) * 0.22f * e->w0
                                   + PerlinCpu(wp / 14.0f + glm::vec2(2.1f, 13.4f), p.seed) * 0.07f * e->w0;
            w   = std::max(e->w0 + shoreNoise, 4.0f);
            d   = glm::length(pa - ba * t) - w;
            alt = e->h0;
            tun = 0.0f;
        } else {
            w   = glm::mix(e->w0, e->w1, t);
            d   = glm::length(pa - ba * t) - w;
            alt = glm::mix(e->h0, e->h1, t);
            tun = glm::mix(e->tunnel0, e->tunnel1, t);
        }
        if (d < minSdf) {
            secSdf     = minSdf;
            secAlt     = bestAlt;
            secTunnel  = bestTunnel;
            minSdf     = d;
            bestAlt    = alt;
            bestWidth  = w;
            bestTunnel = tun;
            bestIsLake = isLakeEdge ? 1.0f : 0.0f;
        } else if (d < secSdf) {
            secSdf    = d;
            secAlt    = alt;
            secTunnel = tun;
        }
        const float distPos = std::max(d, 0.0f);
        if (distPos < 280.0f) {
            const float wt = std::exp(-distPos * 0.06f);
            altNum += alt * wt;
            tunNum += tun * wt;
            altDen += wt;
        }
    }

    if (minSdf < 6.0f && secSdf < 12.0f) {
        constexpr float kS       = 6.0f;
        const float     hS       = std::max(kS - (secSdf - minSdf), 0.0f) / kS;
        minSdf                  -= hS * hS * kS * 0.25f;
        const float     overlapW = 0.5f * (1.0f - SmoothStep(0.0f, 14.0f, secSdf - minSdf)) * SmoothStep(10.0f, 0.0f, minSdf);
        bestAlt                  = glm::mix(bestAlt, secAlt, overlapW);
        bestTunnel               = glm::mix(bestTunnel, secTunnel, overlapW);
    }

    const float smoothTun   = (altDen > 1e-6f) ? (tunNum / altDen) : bestTunnel;
    const float finalTunnel = glm::mix(bestTunnel, smoothTun, SmoothStep(10.0f, 34.0f, minSdf));

    const float smoothAlt      = (altDen > 1e-6f) ? (altNum / altDen) : bestAlt;
    const float riverAlt       = std::max(glm::mix(bestAlt, smoothAlt, SmoothStep(10.0f, 34.0f, minSdf)), p.oceanLevel - 2.5f);
    const float sourceFade     = (bestIsLake > 0.5f) ? 1.0f : SmoothStep(0.0f, 2.2f, bestWidth);
    const float headScale      = (bestIsLake > 0.5f) ? 1.0f : glm::mix(0.28f, 1.0f, SmoothStep(0.0f, 2.8f, bestWidth));
    const float intensity      = SmoothStep(p.oceanLevel - 6.0f, p.oceanLevel - 2.5f, hMacro) * sourceFade;
    const float swampCarveDamp = 1.0f - 0.55f * SmoothStep(0.30f, 0.65f, c.swamp);
    const float maxPush        = p.riverWidthMax * 0.5f + p.bankWidth + 20.0f;
    const float sdf            = glm::clamp(minSdf + (1.0f - intensity) * maxPush, -500.0f, 500.0f);

    const float widthNorm     = glm::clamp((bestWidth - 1.2f) / std::max(p.riverWidthMax * 0.5f - 1.2f, 1.0f), 0.0f, 1.0f);
    const float bankFlat      = (bestIsLake > 0.5f) ? std::max(p.bankWidth, 7.5f) : std::max(p.bankWidth, 5.5f + 0.18f * bestWidth);
    const float macroOver     = std::max(0.0f, hMacro - (riverAlt + 0.35f));
    const float wallJitter    = 1.0f + PerlinCpu(wp / 75.0f + glm::vec2(4.2f, 11.7f), p.seed) * 0.14f * outMtnFactor;
    const float detailValleyW = glm::clamp(
        glm::mix(glm::mix(44.0f, 92.0f, widthNorm), glm::mix(52.0f, 180.0f, widthNorm), outMtnFactor) * wallJitter,
        40.0f, 210.0f) * headScale;
    const float macroValleyW  = glm::clamp(std::max(detailValleyW, (44.0f + macroOver * 2.2f) * headScale), detailValleyW, 255.0f);

    const float dBank         = std::max(sdf - bankFlat, 0.0f);
    const float channelTunnel = glm::mix(bestTunnel, finalTunnel, SmoothStep(6.0f, 24.0f, dBank));
    const float carveKeep     = 1.0f - SmoothStep(0.18f, 0.65f, channelTunnel);
    const float carveInt      = intensity * carveKeep;
    const float outerDamp     = glm::mix(1.0f, swampCarveDamp, SmoothStep(0.0f, 12.0f, dBank));
    const float valleyInt     = intensity * carveKeep * outerDamp;
    float       dMask     = SmoothStep(0.0f, detailValleyW, dBank);
    dMask                 = glm::mix(dMask, dMask * dMask, 0.35f + 0.40f * widthNorm);
    const float mMask     = SmoothStep(0.0f, macroValleyW, dBank);
    const float effDMask  = glm::mix(1.0f, dMask, valleyInt);
    const float effMMask  = glm::mix(1.0f, mMask, valleyInt);

    float h = glm::mix(riverAlt + 0.35f, hMacro, effMMask) + hDetail * effDMask;
    const float lakeExtra      = (bestIsLake > 0.5f) ? glm::clamp(-sdf * 0.14f, 0.0f, 3.2f) : 0.0f;
    const float effectiveDepth = std::max(p.riverDepth * 0.85f, 2.4f) + lakeExtra;
    h -= effectiveDepth * (1.0f - SmoothStep(-1.5f, 0.5f, sdf)) * carveInt;
    if (c.swamp > 0.001f) {
        const float     basinBlend = SmoothStep(0.18f, 0.58f, c.swamp);
        const float     waterBase  = std::max(p.swampLevel, p.oceanLevel + 0.5f);
        const glm::vec2 chWarp     = wp
                                   + glm::vec2(PerlinCpu(wp / 110.0f, p.seed),
                                               PerlinCpu(wp / 110.0f + glm::vec2(5.2f, 8.7f), p.seed)) * 26.0f;
        const float chN           = std::abs(PerlinCpu(chWarp / 85.0f + glm::vec2(3.4f, 11.2f), p.seed));
        const float channel       = 1.0f - SmoothStep(0.0f, 0.22f, chN);
        const float macroIsland   = PerlinCpu(wp / 72.0f + glm::vec2(17.1f, 4.3f), p.seed) * 0.65f
                                  + PerlinCpu(wp / 26.0f + glm::vec2(8.4f, 21.7f), p.seed) * 0.35f;
        const float microBump     = PerlinCpu(wp / 11.0f + glm::vec2(2.7f, 13.9f), p.seed) * 0.16f;
        const float rawIslandH    = waterBase + 0.38f + macroIsland * 1.15f + microBump - channel * 1.15f;
        const float floorIsland   = p.oceanLevel + 0.25f;
        const float smH           = std::max(0.35f - std::abs(rawIslandH - floorIsland), 0.0f) / 0.35f;
        const float islandH       = std::max(rawIslandH, floorIsland) + smH * smH * 0.35f * 0.25f;
        const float riverBedKeep  = 1.0f - SmoothStep(-1.5f, 1.5f, sdf);
        const float riverBankKeep = 1.0f - SmoothStep(1.5f, 8.5f, sdf);
        const float bankH         = std::min(islandH, std::max(h, waterBase + 0.15f));
        const float swampH        = glm::mix(islandH, bankH, riverBankKeep);
        const float bayouTarget   = glm::mix(swampH, std::min(h, waterBase - 1.5f), riverBedKeep);
        h                         = glm::mix(h, bayouTarget, basinBlend);
    }
    outCarved = h;
}

// -----------------------------------------------------------------------------
// Données précalculées par colonne XZ + évaluation 3D de la SDF de tube intérieur
// -----------------------------------------------------------------------------
struct CaveColumn {
    bool  active     = false;
    float dAxis      = 1e6f;
    float riverY     = 0.0f;
    float riverW     = 4.0f;
    float innerW     = 10.0f;
    float vaultH     = 16.0f;
    float hTerrain   = 0.0f;
    float floorY     = 0.0f;
    float bottomY    = 0.0f;
    float topY       = 0.0f;
    float portal     = 0.0f;
    float portalDist = 0.0f;
};

float RawMinDistToCaves(glm::vec2 wp, const std::vector<const CaveSegment*>& localCaves) noexcept {
    float minD2 = 1e20f;
    for (const CaveSegment* s : localCaves) {
        const glm::vec2 pa = wp - s->p0;
        const glm::vec2 ba = s->p1 - s->p0;
        const float     t  = glm::clamp(glm::dot(pa, ba) / std::max(glm::dot(ba, ba), 1e-4f), 0.0f, 1.0f);
        const glm::vec2 d  = pa - ba * t;
        minD2              = std::min(minD2, glm::dot(d, d));
    }
    return std::sqrt(minD2);
}

CaveColumn EvalCaveColumnFromHeights(glm::vec2 wp, float /*hUncarved*/, float hCarved, float mtnFactor,
                                     const std::vector<const CaveSegment*>& localCaves, const WorldGenParams& p) {
    CaveColumn col;
    if (localCaves.empty()) return col;

    const glm::vec2 qPos    = ApplyMeanderOffset(wp, mtnFactor, p);
    float           minDist = 1e9f;
    float           wDen    = 0.0f;
    float           altAcc  = 0.0f, rwAcc = 0.0f, vhAcc = 0.0f, ptAcc = 0.0f, pdAcc = 0.0f;
    float           bestAlt = 0.0f, bestRw = 0.0f, bestVh = 16.0f, bestPt = 0.0f, bestPd = 0.0f;

    for (const CaveSegment* s : localCaves) {
        const glm::vec2 pa  = qPos - s->p0;
        const glm::vec2 ba  = s->p1 - s->p0;
        const float     t   = glm::clamp(glm::dot(pa, ba) / std::max(glm::dot(ba, ba), 1e-4f), 0.0f, 1.0f);
        const float     d   = glm::length(pa - ba * t);
        const float     alt = glm::mix(s->h0, s->h1, t);
        const float     rw  = glm::mix(s->w0, s->w1, t);
        const float     vh  = glm::mix(s->vaultH0, s->vaultH1, t);
        const float     pt  = glm::mix(s->portal0, s->portal1, t);
        const float     pd  = glm::mix(s->portalDist0, s->portalDist1, t);

        if (d < minDist) {
            minDist = d;
            bestAlt = alt;
            bestRw  = rw;
            bestVh  = vh;
            bestPt  = pt;
            bestPd  = pd;
        }
        if (d < 80.0f) {
            const float wt = std::exp(-d * 0.08f);
            altAcc += alt * wt;
            rwAcc  += rw * wt;
            vhAcc  += vh * wt;
            ptAcc  += pt * wt;
            pdAcc  += pd * wt;
            wDen   += wt;
        }
    }

    const float invW   = (wDen > 1e-6f) ? (1.0f / wDen) : 0.0f;
    const float sAlt   = (wDen > 1e-6f) ? altAcc * invW : bestAlt;
    const float sRw    = (wDen > 1e-6f) ? rwAcc * invW : bestRw;
    const float sVh    = (wDen > 1e-6f) ? vhAcc * invW : bestVh;
    const float sPt    = (wDen > 1e-6f) ? ptAcc * invW : bestPt;
    const float sPd    = (wDen > 1e-6f) ? pdAcc * invW : bestPd;
    const float blend  = SmoothStep(2.0f, 18.0f, minDist);

    const float riverY     = glm::mix(bestAlt, sAlt, blend);
    const float riverW     = glm::mix(bestRw, sRw, blend);
    const float vaultH     = glm::mix(bestVh, sVh, blend);
    const float portal     = glm::mix(bestPt, sPt, blend);
    const float portalDist = glm::mix(bestPd, sPd, blend);
    const float innerW     = std::max(riverW + 6.0f, 10.0f);

    if (portal < 0.02f || minDist > innerW + 8.5f) return col;

    const float sdfRiver       = minDist - riverW;
    const float effectiveDepth = std::max(p.riverDepth * 0.85f, 2.4f);
    const float bedBlend       = 1.0f - SmoothStep(-1.5f, 0.5f, sdfRiver);
    const float ledgeRise      = 1.6f * SmoothStep(riverW + 0.5f, innerW - 1.0f, minDist);
    const float entryDip       = -0.10f * (1.0f - SmoothStep(0.08f, 0.12f, portal));
    const float floorY         = riverY + 0.35f + ledgeRise - effectiveDepth * bedBlend + entryDip;

    col.active     = true;
    col.dAxis      = minDist;
    col.riverY     = riverY;
    col.riverW     = riverW;
    col.innerW     = innerW;
    col.vaultH     = vaultH;
    col.hTerrain   = hCarved;
    col.floorY     = floorY;
    col.bottomY    = floorY - 6.0f;
    col.topY       = riverY + 1.5f + vaultH + 7.0f;
    col.portal     = portal;
    col.portalDist = portalDist;
    return col;
}

CaveColumn EvalCaveColumn(glm::vec2 wp, const std::vector<const CaveSegment*>& localCaves,
                          const std::vector<const MacroEdge*>& localEdges, const WorldGenParams& p) {
    if (localCaves.empty() || RawMinDistToCaves(wp, localCaves) > 54.0f) return CaveColumn{};
    float hUncarved = 0.0f, hCarved = 0.0f, mtnFactor = 0.0f;
    EvalCarvedColumn(wp, localEdges, p, hUncarved, hCarved, mtnFactor);
    return EvalCaveColumnFromHeights(wp, hUncarved, hCarved, mtnFactor, localCaves, p);
}

inline float EvalCaveSdfFromColumn(glm::vec3 wp, const CaveColumn& col, int seed) noexcept {
    if (!col.active) return 100.0f;

    const float archBase = col.riverY + 1.5f;
    float       archD    = col.dAxis - col.innerW;
    if (wp.y > archBase) {
        const float u = col.dAxis / col.innerW;
        const float v = (wp.y - archBase) / col.vaultH;
        archD         = (std::sqrt(u * u + v * v + 1e-8f) - 1.0f) * std::min(col.innerW, col.vaultH);
    }

    const float fFloor      = col.floorY - wp.y;
    const float fCavBase    = std::max(archD, fFloor);
    constexpr float kWallThick = 4.6f;
    const float fLinerBase  = std::abs(fCavBase - 0.5f * kWallThick) - 0.5f * kWallThick;

    const float bedClipMask    = 1.0f - SmoothStep(col.innerW - 1.5f, col.innerW + 0.5f, col.dAxis);
    const float entryFade      = SmoothStep(0.055f, 0.095f, col.portal);
    const float rockCover      = std::max(0.0f, col.hTerrain - col.riverY);
    const float bankZone       = SmoothStep(col.riverW + 0.5f, col.riverW + 2.5f, col.dAxis);
    const float collarAllow    = SmoothStep(0.06f, 0.12f, col.portal) * SmoothStep(0.2f, 2.0f, rockCover);
    const float effectiveEntry = glm::mix(entryFade, entryFade * collarAllow, bankZone);
    const float bedLift        = 1.1f * bedClipMask * SmoothStep(0.16f, 0.32f, col.portal);
    const float portalRimLip   = 1.85f * SmoothStep(0.06f, 0.18f, col.portal) *
                                 (1.0f - SmoothStep(0.28f, 0.52f, col.portal));
    const float hClipRaw       = std::max(col.hTerrain - 0.35f + portalRimLip, col.floorY + bedLift);
    const float hClipY         = glm::mix(col.floorY - 4.0f, hClipRaw, effectiveEntry);
    const float fMountain      = wp.y - hClipY;

    const float approx = std::max(fMountain, fLinerBase);
    if (approx > 4.0f || approx < -4.0f) return approx;

    const float surfaceDamp = SmoothStep(0.0f, 3.0f, col.hTerrain - wp.y);
    const float rockDisp    = (Fbm3D(wp / 13.0f, seed + 409) * 2.2f + std::sin(wp.y * 0.60f) * 0.30f) * surfaceDamp;
    const float floorFade  = SmoothStep(col.floorY - 0.5f, col.floorY + 2.2f, wp.y);
    const float wallNoise  = rockDisp * (0.20f + 0.55f * floorFade);
    const float fCavity    = SmoothMaxPoly(archD + wallNoise, fFloor + rockDisp * 0.18f, 1.2f);
    const float fLiner     = std::abs(fCavity - 0.5f * kWallThick) - 0.5f * kWallThick;
    return SmoothMaxPoly(fMountain, fLiner, 1.0f);
}

std::uint64_t QuantKey(glm::vec2 p) noexcept {
    const std::int32_t qx = static_cast<std::int32_t>(std::lround(p.x * 4.0f));
    const std::int32_t qy = static_cast<std::int32_t>(std::lround(p.y * 4.0f));
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(qx)) << 32) | static_cast<std::uint32_t>(qy);
}

void FilterLocalPrimitives(glm::vec2 mn, glm::vec2 mx, const HydrologySnapshot& hydro,
                           std::vector<const MacroEdge*>& outEdges, std::vector<const CaveSegment*>& outCaves) {
    outEdges.clear();
    outCaves.clear();
    const float edgePad = 360.0f;
    for (const MacroEdge& e : hydro.edges) {
        const float     r   = (e.w1 < 0.0f ? e.w0 : std::max(e.w0, e.w1)) + edgePad;
        const glm::vec2 eMn = glm::min(e.p0, e.p1) - glm::vec2(r);
        const glm::vec2 eMx = glm::max(e.p0, e.p1) + glm::vec2(r);
        if (eMx.x < mn.x || eMn.x > mx.x || eMx.y < mn.y || eMn.y > mx.y) continue;
        outEdges.push_back(&e);
    }
    const float cavePad = 120.0f;
    for (const CaveSegment& s : hydro.caveSegments) {
        const glm::vec2 sMn = glm::min(s.p0, s.p1) - glm::vec2(cavePad);
        const glm::vec2 sMx = glm::max(s.p0, s.p1) + glm::vec2(cavePad);
        if (sMx.x < mn.x || sMn.x > mx.x || sMx.y < mn.y || sMn.y > mx.y) continue;
        outCaves.push_back(&s);
    }
}

void BuildTunnelWaterRibbon(glm::vec2 chunkOrigin, const std::vector<const CaveSegment*>& localCaves,
                            const std::vector<const MacroEdge*>& localEdges, const HydrologySnapshot& hydro,
                            CaveMeshData& outMesh) {
    const WorldGenParams& p          = hydro.params;
    constexpr int         kLanes     = 5;
    constexpr float       kLaneU[5]  = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f};
    constexpr float       kChunkPad  = 8.0f;
    const glm::vec2       winMn      = chunkOrigin - glm::vec2(kChunkPad);
    const glm::vec2       winMx      = chunkOrigin + glm::vec2(kChunkSizeMeters + kChunkPad);

    struct Station {
        glm::vec2 center{0.0f};
        glm::vec2 right{1.0f, 0.0f};
        glm::vec2 flowDir{0.0f, 1.0f};
        float     waterY = 0.0f;
        float     halfW  = 4.0f;
        float     portal = 0.0f;
        float     skyVis = 0.05f;
    };
    std::vector<Station> stations;

    for (const CaveSegment* seg : localCaves) {
        const float segLen = glm::length(seg->p1 - seg->p0);
        if (segLen < 1e-3f) continue;

        const glm::vec2 sMn = glm::min(seg->p0, seg->p1) - glm::vec2(48.0f);
        const glm::vec2 sMx = glm::max(seg->p0, seg->p1) + glm::vec2(48.0f);
        if (sMx.x < winMn.x || sMn.x > winMx.x || sMx.y < winMn.y || sMn.y > winMx.y) continue;

        const int steps = std::clamp(static_cast<int>(std::ceil(segLen / 4.0f)), 2, 64);
        stations.resize(static_cast<std::size_t>(steps) + 1);

        const glm::vec2 fallbackFwd = (seg->p1 - seg->p0) / segLen;
        for (int k = 0; k <= steps; ++k) {
            const float     t     = static_cast<float>(k) / static_cast<float>(steps);
            const glm::vec2 cMean = glm::mix(seg->p0, seg->p1, t);

            ClimateSample cl;
            EvalMacroBaseHeightCpu(cMean, p, &cl);
            const float mtnF = std::max(cl.alpineMask, cl.plateauMask);

            glm::vec2 wp = cMean;
            for (int it = 0; it < 2; ++it) {
                wp = cMean - (ApplyMeanderOffset(wp, mtnF, p) - wp);
            }

            const float riverY     = glm::mix(seg->h0, seg->h1, t);
            const float riverW     = glm::mix(seg->w0, seg->w1, t);
            const float portal     = glm::mix(seg->portal0, seg->portal1, t);
            const float portalDist = glm::mix(seg->portalDist0, seg->portalDist1, t);

            Station& st = stations[static_cast<std::size_t>(k)];
            st.center   = wp;
            st.waterY   = riverY;
            st.halfW    = std::max(riverW + glm::mix(0.4f, 2.5f, SmoothStep(0.10f, 0.25f, portal)), 3.5f);
            st.portal   = portal;

            float hUnc = 0.0f, hCar = 0.0f, unusedMtn = 0.0f;
            EvalCarvedColumn(wp, localEdges, p, hUnc, hCar, unusedMtn);
            const float rockAbove   = std::max(0.0f, hCar - st.waterY);
            const float depthMask   = SmoothStep(0.08f, 0.55f, portal) * SmoothStep(0.8f, 12.0f, rockAbove);
            const float portalLight = 0.36f * std::exp(-std::max(0.0f, portalDist - 12.0f) / 26.0f);
            st.skyVis               = glm::clamp(std::max(1.0f - depthMask * 0.96f, portalLight), 0.03f, 1.0f);
        }

        for (int k = 0; k <= steps; ++k) {
            const int       k0   = std::max(0, k - 1);
            const int       k1   = std::min(steps, k + 1);
            const glm::vec2 diff = stations[static_cast<std::size_t>(k1)].center
                                 - stations[static_cast<std::size_t>(k0)].center;
            const float     dLen = glm::length(diff);
            const glm::vec2 fwd  = (dLen > 1e-4f) ? (diff / dLen) : fallbackFwd;
            stations[static_cast<std::size_t>(k)].flowDir = fwd;
            stations[static_cast<std::size_t>(k)].right   = glm::vec2(-fwd.y, fwd.x);
        }

        std::vector<int> rowStart(static_cast<std::size_t>(steps) + 1, -1);
        auto             emitRow = [&](int k) -> int {
            int& base = rowStart[static_cast<std::size_t>(k)];
            if (base >= 0) return base;
            base              = static_cast<int>(outMesh.waterVertices.size());
            const Station& st = stations[static_cast<std::size_t>(k)];
            for (int lane = 0; lane < kLanes; ++lane) {
                const float     u     = kLaneU[lane];
                const glm::vec2 wp    = st.center + st.right * (u * st.halfW);
                const float     speed = 1.0f - 0.55f * std::abs(u);
                CaveVertex      v;
                v.positionSkyVis = glm::vec4(wp.x - chunkOrigin.x, st.waterY, wp.y - chunkOrigin.y, st.skyVis);
                v.normalWetness  = glm::vec4(st.flowDir.x, speed, st.flowDir.y, st.portal);
                outMesh.waterVertices.push_back(v);
            }
            return base;
        };

        for (int k = 0; k < steps; ++k) {
            const Station& a = stations[static_cast<std::size_t>(k)];
            const Station& b = stations[static_cast<std::size_t>(k + 1)];
            if (std::max(a.portal, b.portal) < 0.08f) continue;

            const float     pad  = std::max(a.halfW, b.halfW);
            const glm::vec2 qMn  = glm::min(a.center, b.center) - glm::vec2(pad);
            const glm::vec2 qMx  = glm::max(a.center, b.center) + glm::vec2(pad);
            if (qMx.x < winMn.x || qMn.x > winMx.x || qMx.y < winMn.y || qMn.y > winMx.y) continue;

            const int r0 = emitRow(k);
            const int r1 = emitRow(k + 1);
            for (int lane = 0; lane < kLanes - 1; ++lane) {
                const std::uint32_t v00 = static_cast<std::uint32_t>(r0 + lane);
                const std::uint32_t v10 = static_cast<std::uint32_t>(r0 + lane + 1);
                const std::uint32_t v11 = static_cast<std::uint32_t>(r1 + lane + 1);
                const std::uint32_t v01 = static_cast<std::uint32_t>(r1 + lane);
                outMesh.waterIndices.insert(outMesh.waterIndices.end(), {v00, v10, v11, v00, v11, v01});
            }
        }
    }
}

}  // namespace

// =============================================================================
// Sélection des segments de tunnels sous montagne (+ marquage MacroEdge & portails)
// =============================================================================
std::vector<CaveSegment> TagTunnelEdgesAndBuildCaves(std::vector<MacroEdge>& edges, const WorldGenParams& p) {
    std::vector<CaveSegment> result;
    if (edges.empty()) return result;

    std::vector<std::uint8_t> isKarstChamber(edges.size(), 0);
    for (std::size_t i = 0; i < edges.size(); ++i) {
        MacroEdge& e = edges[i];
        if (e.vaultH0 < -0.5f && e.w1 >= 0.0f) {
            isKarstChamber[i] = 1;
        } else {
            e.tunnel0 = 0.0f;
            e.tunnel1 = 0.0f;
            e.vaultH0 = 0.0f;
            e.vaultH1 = 0.0f;
        }
    }

    std::vector<std::uint8_t>              eligible(edges.size(), 0);
    std::unordered_map<std::uint64_t, int> degree;
    std::vector<std::uint64_t>             k0(edges.size(), 0), k1(edges.size(), 0);

    for (std::size_t i = 0; i < edges.size(); ++i) {
        const MacroEdge& e = edges[i];
        if (isKarstChamber[i] || e.w1 < 0.0f) continue;  // ignorer chambres karstiques & lobes de lac
        const glm::vec2 mid = 0.5f * (e.p0 + e.p1);
        const float     rH  = 0.5f * (e.h0 + e.h1);
        if (rH <= p.oceanLevel + 15.0f) continue;

        ClimateSample c;
        EvalMacroBaseHeightCpu(mid, p, &c);
        const float mtnF = std::max(c.alpineMask, c.plateauMask);
        if (mtnF <= 0.28f) continue;

        const float cover = EvalTerrainHeightCpu(mid, p) - rH;
        if (cover <= 38.0f) continue;

        const float caveRegion = PerlinCpu(mid / 650.0f + glm::vec2(17.3f, 51.9f), p.seed + 313);
        if (caveRegion <= 0.06f) continue;

        eligible[i] = 1;
        k0[i]       = QuantKey(e.p0);
        k1[i]       = QuantKey(e.p1);
        ++degree[k0[i]];
        ++degree[k1[i]];
    }

    // Garder uniquement les chaînes d'au moins 2 segments contigus
    std::vector<std::size_t> accepted;
    accepted.reserve(edges.size() / 8 + 16);
    std::unordered_map<std::uint64_t, float> nodeDist;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (!eligible[i]) continue;
        const int d0 = degree[k0[i]];
        const int d1 = degree[k1[i]];
        if (d0 <= 1 && d1 <= 1) continue;
        accepted.push_back(i);
        if (nodeDist.find(k0[i]) == nodeDist.end()) nodeDist[k0[i]] = (d0 <= 1) ? 0.0f : 1e9f;
        if (nodeDist.find(k1[i]) == nodeDist.end()) nodeDist[k1[i]] = (d1 <= 1) ? 0.0f : 1e9f;
    }

    // Propagation des distances géodésiques (m) depuis chaque bouche ouverte (degree <= 1)
    const int maxPasses = static_cast<int>(std::min<std::size_t>(accepted.size(), 64));
    for (int pass = 0; pass < maxPasses; ++pass) {
        bool changed = false;
        for (const std::size_t i : accepted) {
            const float len = glm::length(edges[i].p1 - edges[i].p0);
            float&      da  = nodeDist[k0[i]];
            float&      db  = nodeDist[k1[i]];
            if (da + len < db - 1e-3f) {
                db      = da + len;
                changed = true;
            }
            if (db + len < da - 1e-3f) {
                da      = db + len;
                changed = true;
            }
        }
        if (!changed) break;
    }

    result.reserve(accepted.size());
    for (const std::size_t i : accepted) {
        MacroEdge& e  = edges[i];
        const int  d0 = degree[k0[i]];
        const int  d1 = degree[k1[i]];
        const float vh0 = glm::clamp(13.0f + e.w0 * 0.70f, 14.0f, 26.0f);
        const float vh1 = glm::clamp(13.0f + e.w1 * 0.70f, 14.0f, 26.0f);
        const float pt0 = (d0 <= 1) ? 0.0f : 1.0f;
        const float pt1 = (d1 <= 1) ? 0.0f : 1.0f;

        e.tunnel0 = pt0;
        e.tunnel1 = pt1;
        e.vaultH0 = vh0;
        e.vaultH1 = vh1;

        CaveSegment s;
        s.p0          = e.p0;
        s.p1          = e.p1;
        s.h0          = e.h0;
        s.h1          = e.h1;
        s.w0          = e.w0;
        s.w1          = e.w1;
        s.vaultH0     = vh0;
        s.vaultH1     = vh1;
        s.portal0     = pt0;
        s.portal1     = pt1;
        s.portalDist0 = std::min(nodeDist[k0[i]], 1000.0f);
        s.portalDist1 = std::min(nodeDist[k1[i]], 1000.0f);
        result.push_back(s);
    }

    // Résurgences karstiques (culs-de-sac souterrains à un seul segment fermés côté massif)
    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (!isKarstChamber[i]) continue;
        MacroEdge&  e      = edges[i];
        const float segLen = glm::length(e.p1 - e.p0);
        const float vh0    = glm::clamp(10.0f + e.w0 * 0.65f, 11.0f, 18.0f);
        const float vh1    = glm::clamp(11.0f + e.w1 * 0.65f, 12.0f, 20.0f);

        e.tunnel0 = 1.0f;
        e.tunnel1 = 0.0f;
        e.vaultH0 = vh0;
        e.vaultH1 = vh1;

        CaveSegment s;
        s.p0          = e.p0;
        s.p1          = e.p1;
        s.h0          = e.h0;
        s.h1          = e.h1;
        s.w0          = e.w0;
        s.w1          = e.w1;
        s.vaultH0     = vh0;
        s.vaultH1     = vh1;
        s.portal0     = 1.0f;
        s.portal1     = 0.0f;
        s.portalDist0 = segLen;
        s.portalDist1 = 0.0f;
        result.push_back(s);
    }
    return result;
}

std::vector<CaveSegment> BuildCaveSegments(const std::vector<MacroEdge>& edges, const WorldGenParams& p) {
    std::vector<MacroEdge> copy = edges;
    return TagTunnelEdgesAndBuildCaves(copy, p);
}

bool ChunkMayHaveCaves(glm::ivec2 chunkCoord, const std::vector<CaveSegment>& segments) {
    if (segments.empty()) return false;
    const glm::vec2 mn = glm::vec2(chunkCoord) * kChunkSizeMeters - glm::vec2(96.0f);
    const glm::vec2 mx = glm::vec2(chunkCoord + glm::ivec2(1)) * kChunkSizeMeters + glm::vec2(96.0f);
    for (const CaveSegment& s : segments) {
        const glm::vec2 sMn = glm::min(s.p0, s.p1);
        const glm::vec2 sMx = glm::max(s.p0, s.p1);
        if (sMx.x >= mn.x && sMn.x <= mx.x && sMx.y >= mn.y && sMn.y <= mx.y) return true;
    }
    return false;
}

float EvalCaveSdfAt(glm::vec3 worldPos, const HydrologySnapshot& hydro) {
    std::vector<const MacroEdge*>   localEdges;
    std::vector<const CaveSegment*> localCaves;
    const glm::vec2                 pXZ(worldPos.x, worldPos.z);
    FilterLocalPrimitives(pXZ, pXZ, hydro, localEdges, localCaves);
    const CaveColumn col = EvalCaveColumn(pXZ, localCaves, localEdges, hydro.params);
    return EvalCaveSdfFromColumn(worldPos, col, hydro.params.seed);
}

// =============================================================================
// Extracteur Surface Nets 3D (avec brick culling 16³ et couture inter-chunks)
// =============================================================================
CaveMeshData ExtractChunkCaveMesh(glm::ivec2 chunkCoord, const HydrologySnapshot& hydro, float cellSize) {
    CaveMeshData mesh;
    if (hydro.caveSegments.empty()) return mesh;

    cellSize           = glm::clamp(cellSize, 1.0f, 8.0f);
    const int       nx = std::max(8, (static_cast<int>(std::lround(kChunkSizeMeters / cellSize)) + 1) & ~1);
    const int       nz = nx;
    const float     s  = kChunkSizeMeters / static_cast<float>(nx);
    const glm::vec2 chunkOrigin(static_cast<float>(chunkCoord.x) * kChunkSizeMeters,
                                static_cast<float>(chunkCoord.y) * kChunkSizeMeters);
    const glm::vec2 chunkMax = chunkOrigin + glm::vec2(kChunkSizeMeters + s);

    struct CoarseSample {
        float hUncarved = 0.0f;
        float hCarved   = 0.0f;
        float mtnFactor = 0.0f;
        bool  valid     = false;
    };
    struct CaveExtractScratch {
        std::vector<const MacroEdge*>   localEdges;
        std::vector<const CaveSegment*> localCaves;
        std::vector<CoarseSample>       coarseGrid;
        std::vector<CaveColumn>         cols;
        std::vector<float>              sdfGrid;
        std::vector<int>                colIyLo;
        std::vector<int>                colIyHi;
        std::vector<int>                cellVert;
    };
    thread_local CaveExtractScratch scratch;

    auto& localEdges = scratch.localEdges;
    auto& localCaves = scratch.localCaves;
    FilterLocalPrimitives(chunkOrigin, chunkMax, hydro, localEdges, localCaves);
    if (localCaves.empty()) return mesh;

    // Grille 2D grossière (pas 2*s) évaluée paresseusement uniquement pour les colonnes proches des tunnels
    const int sx = nx + 2;
    const int sz = nz + 2;
    const int gx = nx / 2 + 2;
    const int gz = nz / 2 + 2;
    auto& coarseGrid = scratch.coarseGrid;
    coarseGrid.assign(static_cast<std::size_t>(gx) * gz, CoarseSample{});
    auto getCoarse = [&](int cx2, int cz2) -> const CoarseSample& {
        CoarseSample& cs = coarseGrid[static_cast<std::size_t>(cz2) * gx + cx2];
        if (!cs.valid) {
            const glm::vec2 wp(chunkOrigin.x + static_cast<float>(cx2 * 2) * s,
                               chunkOrigin.y + static_cast<float>(cz2 * 2) * s);
            EvalCarvedColumn(wp, localEdges, hydro.params, cs.hUncarved, cs.hCarved, cs.mtnFactor);
            cs.valid = true;
        }
        return cs;
    };

    auto& cols = scratch.cols;
    cols.assign(static_cast<std::size_t>(sx) * sz, CaveColumn{});
    float                   minY      = 1e9f;
    float                   maxY      = -1e9f;
    bool                    anyActive = false;

    for (int iz = 0; iz < sz; ++iz) {
        const float wz = chunkOrigin.y + static_cast<float>(iz) * s;
        for (int ix = 0; ix < sx; ++ix) {
            const float     wx = chunkOrigin.x + static_cast<float>(ix) * s;
            const glm::vec2 wp(wx, wz);
            if (RawMinDistToCaves(wp, localCaves) > 54.0f) continue;

            const int           ix2  = ix >> 1;
            const int           iz2  = iz >> 1;
            const float         fx   = (ix & 1) ? 0.5f : 0.0f;
            const float         fz   = (iz & 1) ? 0.5f : 0.0f;
            const CoarseSample& c00  = getCoarse(ix2, iz2);
            const CoarseSample& c10  = (fx > 0.0f) ? getCoarse(ix2 + 1, iz2) : c00;
            const CoarseSample& c01  = (fz > 0.0f) ? getCoarse(ix2, iz2 + 1) : c00;
            const CoarseSample& c11  = (fx > 0.0f && fz > 0.0f) ? getCoarse(ix2 + 1, iz2 + 1) : (fx > 0.0f ? c10 : c01);
            const float         hUnc = glm::mix(glm::mix(c00.hUncarved, c10.hUncarved, fx),
                                                glm::mix(c01.hUncarved, c11.hUncarved, fx), fz);
            const float         hCar = glm::mix(glm::mix(c00.hCarved, c10.hCarved, fx),
                                                glm::mix(c01.hCarved, c11.hCarved, fx), fz);
            const float         mtnF = glm::mix(glm::mix(c00.mtnFactor, c10.mtnFactor, fx),
                                                glm::mix(c01.mtnFactor, c11.mtnFactor, fx), fz);

            CaveColumn col = EvalCaveColumnFromHeights(wp, hUnc, hCar, mtnF, localCaves, hydro.params);
            if (col.active) {
                anyActive = true;
                minY      = std::min(minY, col.bottomY);
                maxY      = std::max(maxY, col.topY);
            }
            cols[static_cast<std::size_t>(iz) * sx + ix] = col;
        }
    }
    if (!anyActive || maxY <= minY + s) {
        BuildTunnelWaterRibbon(chunkOrigin, localCaves, localEdges, hydro, mesh);
        return mesh;
    }

    const float yOrigin = std::floor(minY / s) * s;
    const int   ny      = std::max(4, static_cast<int>(std::ceil((maxY - yOrigin) / s)));
    const int   sy      = ny + 2;
    const int   cxCount = nx + 1;
    const int   cyCount = ny + 1;
    const int   czCount = nz + 1;

    // Échantillonnage SDF par briques 16x16x16 (100 = AIR à l'extérieur du manchon 4.6 m)
    auto& sdfGrid = scratch.sdfGrid;
    sdfGrid.assign(static_cast<std::size_t>(sx) * sy * sz, 100.0f);
    auto sampleIdx = [sx, sy](int ix, int iy, int iz) noexcept -> std::size_t {
        return (static_cast<std::size_t>(iz) * sy + iy) * sx + ix;
    };

    // Precalcul des bornes verticales [iyLo, iyHi) par colonne active (0 allocation par brique)
    auto& colIyLo = scratch.colIyLo;
    auto& colIyHi = scratch.colIyHi;
    colIyLo.assign(static_cast<std::size_t>(sx) * sz, 0);
    colIyHi.assign(static_cast<std::size_t>(sx) * sz, 0);
    const int        seed = hydro.params.seed;
    for (int iz = 0; iz < sz; ++iz) {
        const float wz = chunkOrigin.y + static_cast<float>(iz) * s;
        for (int ix = 0; ix < sx; ++ix) {
            const std::size_t idx = static_cast<std::size_t>(iz) * sx + ix;
            const CaveColumn& c   = cols[idx];
            if (!c.active) continue;
            const int   iyLo = std::max(0, static_cast<int>(std::floor((c.bottomY - yOrigin) / s)));
            const int   iyHi = std::min(sy, static_cast<int>(std::ceil((c.topY - yOrigin) / s)) + 1);
            colIyLo[idx]     = iyLo;
            colIyHi[idx]     = iyHi;
            const float wx   = chunkOrigin.x + static_cast<float>(ix) * s;
            for (int iy = iyLo; iy < iyHi; ++iy) {
                const float wy                 = yOrigin + static_cast<float>(iy) * s;
                sdfGrid[sampleIdx(ix, iy, iz)] = EvalCaveSdfFromColumn({wx, wy, wz}, c, seed);
            }
        }
    }

    // 1. Placement d'un sommet dual dans chaque cellule active (briques 16x16 sans chevauchement)
    static constexpr int kEdgeVerts[12][2] = {
        {0, 1}, {2, 3}, {4, 5}, {6, 7}, // X-arêtes
        {0, 2}, {1, 3}, {4, 6}, {5, 7}, // Y-arêtes
        {0, 4}, {1, 5}, {2, 6}, {3, 7}, // Z-arêtes
    };
    static constexpr glm::vec3 kCornerOff[8] = {
        {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
        {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1},
    };

    const std::size_t totalCells = static_cast<std::size_t>(cxCount) * cyCount * czCount;
    auto&             cellVert   = scratch.cellVert;
    cellVert.assign(totalCells, -1);
    auto              cellIdx = [cxCount, cyCount](int cx, int cy, int cz) noexcept -> std::size_t {
        return (static_cast<std::size_t>(cz) * cyCount + cy) * cxCount + cx;
    };

    mesh.minY = 1e9f;
    mesh.maxY = -1e9f;

    constexpr int kBrick = 16;
    for (int bz = 0; bz < czCount; bz += kBrick) {
        const int czEnd = std::min(bz + kBrick, czCount);
        for (int bx = 0; bx < cxCount; bx += kBrick) {
            const int cxEnd = std::min(bx + kBrick, cxCount);
            int       cyLo  = cyCount;
            int       cyHi  = 0;
            const int sxEnd = std::min(cxEnd + 1, sx);
            const int szEnd = std::min(czEnd + 1, sz);
            for (int iz = bz; iz < szEnd; ++iz) {
                for (int ix = bx; ix < sxEnd; ++ix) {
                    const std::size_t cIdx = static_cast<std::size_t>(iz) * sx + ix;
                    if (!cols[cIdx].active) continue;
                    cyLo = std::min(cyLo, colIyLo[cIdx] - 1);
                    cyHi = std::max(cyHi, colIyHi[cIdx]);
                }
            }
            cyLo = std::max(0, cyLo);
            cyHi = std::min(cyCount, cyHi);
            if (cyLo >= cyHi) continue;

            for (int cz = bz; cz < czEnd; ++cz) {
                for (int cy = cyLo; cy < cyHi; ++cy) {
                    for (int cx = bx; cx < cxEnd; ++cx) {
                        float vals[8];
                        int   negMask = 0;
                        for (int c = 0; c < 8; ++c) {
                            const int   dx = c & 1;
                            const int   dy = (c >> 1) & 1;
                            const int   dz = (c >> 2) & 1;
                            const float v  = sdfGrid[sampleIdx(cx + dx, cy + dy, cz + dz)];
                            vals[c]        = v;
                            if (v < 0.0f) negMask |= (1 << c);
                        }
                        if (negMask == 0 || negMask == 255) continue;

                        glm::vec3 posSum(0.0f);
                        int       crossings = 0;
                        for (int e = 0; e < 12; ++e) {
                            const int   i0 = kEdgeVerts[e][0], i1 = kEdgeVerts[e][1];
                            const float v0 = vals[i0], v1 = vals[i1];
                            if ((v0 < 0.0f) == (v1 < 0.0f)) continue;
                            const float denom = v0 - v1;
                            const float t     = (std::abs(denom) > 1e-6f) ? glm::clamp(v0 / denom, 0.0f, 1.0f) : 0.5f;
                            posSum += glm::mix(kCornerOff[i0], kCornerOff[i1], t);
                            ++crossings;
                        }
                        if (crossings == 0) continue;

                        const glm::vec3 avgCell = posSum / static_cast<float>(crossings);
                        const glm::vec3 localPos(
                            (static_cast<float>(cx) + avgCell.x) * s,
                            yOrigin + (static_cast<float>(cy) + avgCell.y) * s,
                            (static_cast<float>(cz) + avgCell.z) * s);
                        const glm::vec3 worldPos(chunkOrigin.x + localPos.x, localPos.y, chunkOrigin.y + localPos.z);

                        // Gradient trilinéaire analytique sur les 8 coins de la cellule (0 lecture supplémentaire)
                        const float u = avgCell.x, v = avgCell.y, w = avgCell.z;
                        const glm::vec3 grad(
                            glm::mix(glm::mix(vals[1] - vals[0], vals[3] - vals[2], v),
                                     glm::mix(vals[5] - vals[4], vals[7] - vals[6], v), w),
                            glm::mix(glm::mix(vals[2] - vals[0], vals[3] - vals[1], u),
                                     glm::mix(vals[6] - vals[4], vals[7] - vals[5], u), w),
                            glm::mix(glm::mix(vals[4] - vals[0], vals[5] - vals[1], u),
                                     glm::mix(vals[6] - vals[2], vals[7] - vals[3], u), v));
                        const float     gLen = glm::length(grad);
                        const glm::vec3 N    = (gLen > 1e-5f) ? (grad / gLen) : glm::vec3(0.0f, 1.0f, 0.0f);

                        const int         cix         = glm::clamp(cx, 0, sx - 1);
                        const int         ciz         = glm::clamp(cz, 0, sz - 1);
                        const CaveColumn& cc          = cols[static_cast<std::size_t>(ciz) * sx + cix];
                        const float       rockAbove   = std::max(0.0f, cc.hTerrain - worldPos.y);
                        const float       depthMask   = SmoothStep(0.08f, 0.55f, cc.portal) * SmoothStep(0.8f, 12.0f, rockAbove);
                        const float       portalLight = 0.38f * std::exp(-std::max(0.0f, cc.portalDist - 12.0f) / 26.0f);
                        const float       skyVis      = glm::clamp(
                            std::max(1.0f - depthMask * 0.96f, portalLight) + std::max(N.y, 0.0f) * 0.02f, 0.03f, 1.0f);

                        const float hAboveRiver = std::max(0.0f, worldPos.y - cc.riverY);
                        const float wetness     = glm::clamp(1.0f - SmoothStep(0.0f, 6.5f, hAboveRiver), 0.14f, 0.92f)
                                                * (1.0f - 0.5f * skyVis);

                        CaveVertex vtx;
                        vtx.positionSkyVis = glm::vec4(localPos, skyVis);
                        vtx.normalWetness  = glm::vec4(N, wetness);

                        cellVert[cellIdx(cx, cy, cz)] = static_cast<int>(mesh.vertices.size());
                        mesh.vertices.push_back(vtx);
                        mesh.minY = std::min(mesh.minY, localPos.y);
                        mesh.maxY = std::max(mesh.maxY, localPos.y);
                    }
                }
            }
        }
    }

    if (mesh.vertices.empty()) {
        mesh.minY = 0.0f;
        mesh.maxY = 0.0f;
        return mesh;
    }
    mesh.indices.reserve(mesh.vertices.size() * 6);

    auto emitQuad = [&](int c00, int c10, int c11, int c01, bool flip) {
        if (c00 < 0 || c10 < 0 || c11 < 0 || c01 < 0) return;
        const auto a = static_cast<std::uint32_t>(c00);
        const auto b = static_cast<std::uint32_t>(c10);
        const auto c = static_cast<std::uint32_t>(c11);
        const auto d = static_cast<std::uint32_t>(c01);
        if (!flip) {
            mesh.indices.insert(mesh.indices.end(), {a, b, c, a, c, d});
        } else {
            mesh.indices.insert(mesh.indices.end(), {a, c, b, a, d, c});
        }
    };

    // 2. Émission d'un quad par arête changeant de signe (uniquement sur les colonnes actives)
    // X-arêtes : ix ∈ [0 .. nx - 1], iy ∈ [1 .. ny], iz ∈ [1 .. nz]
    for (int iz = 1; iz <= nz; ++iz) {
        for (int ix = 0; ix < nx; ++ix) {
            const std::size_t idx0 = static_cast<std::size_t>(iz) * sx + ix;
            const std::size_t idx1 = idx0 + 1;
            if (!cols[idx0].active && !cols[idx1].active) continue;
            const int iyLo = std::max(1, std::min(cols[idx0].active ? colIyLo[idx0] : sy,
                                                  cols[idx1].active ? colIyLo[idx1] : sy));
            const int iyHi = std::min(ny, std::max(cols[idx0].active ? colIyHi[idx0] : 0,
                                                   cols[idx1].active ? colIyHi[idx1] : 0) - 1);
            for (int iy = iyLo; iy <= iyHi; ++iy) {
                const float v0 = sdfGrid[sampleIdx(ix, iy, iz)];
                const float v1 = sdfGrid[sampleIdx(ix + 1, iy, iz)];
                if ((v0 < 0.0f) == (v1 < 0.0f)) continue;
                emitQuad(cellVert[cellIdx(ix, iy - 1, iz - 1)], cellVert[cellIdx(ix, iy, iz - 1)],
                         cellVert[cellIdx(ix, iy, iz)],         cellVert[cellIdx(ix, iy - 1, iz)],
                         !(v0 < 0.0f));
            }
        }
    }

    // Y-arêtes : ix ∈ [1 .. nx], iy ∈ [0 .. ny - 1], iz ∈ [1 .. nz]
    for (int iz = 1; iz <= nz; ++iz) {
        for (int ix = 1; ix <= nx; ++ix) {
            const std::size_t idx0 = static_cast<std::size_t>(iz) * sx + ix;
            if (!cols[idx0].active) continue;
            const int iyLo = std::max(0, colIyLo[idx0] - 1);
            const int iyHi = std::min(ny - 1, colIyHi[idx0]);
            for (int iy = iyLo; iy <= iyHi; ++iy) {
                const float v0 = sdfGrid[sampleIdx(ix, iy, iz)];
                const float v1 = sdfGrid[sampleIdx(ix, iy + 1, iz)];
                if ((v0 < 0.0f) == (v1 < 0.0f)) continue;
                emitQuad(cellVert[cellIdx(ix - 1, iy, iz - 1)], cellVert[cellIdx(ix - 1, iy, iz)],
                         cellVert[cellIdx(ix, iy, iz)],         cellVert[cellIdx(ix, iy, iz - 1)],
                         !(v0 < 0.0f));
            }
        }
    }

    // Z-arêtes : ix ∈ [1 .. nx], iy ∈ [1 .. ny], iz ∈ [0 .. nz - 1]
    for (int iz = 0; iz < nz; ++iz) {
        for (int ix = 1; ix <= nx; ++ix) {
            const std::size_t idx0 = static_cast<std::size_t>(iz) * sx + ix;
            const std::size_t idx1 = idx0 + static_cast<std::size_t>(sx);
            if (!cols[idx0].active && !cols[idx1].active) continue;
            const int iyLo = std::max(1, std::min(cols[idx0].active ? colIyLo[idx0] : sy,
                                                  cols[idx1].active ? colIyLo[idx1] : sy));
            const int iyHi = std::min(ny, std::max(cols[idx0].active ? colIyHi[idx0] : 0,
                                                   cols[idx1].active ? colIyHi[idx1] : 0) - 1);
            for (int iy = iyLo; iy <= iyHi; ++iy) {
                const float v0 = sdfGrid[sampleIdx(ix, iy, iz)];
                const float v1 = sdfGrid[sampleIdx(ix, iy, iz + 1)];
                if ((v0 < 0.0f) == (v1 < 0.0f)) continue;
                emitQuad(cellVert[cellIdx(ix - 1, iy - 1, iz)], cellVert[cellIdx(ix, iy - 1, iz)],
                         cellVert[cellIdx(ix, iy, iz)],         cellVert[cellIdx(ix - 1, iy, iz)],
                         !(v0 < 0.0f));
            }
        }
    }

    BuildTunnelWaterRibbon(chunkOrigin, localCaves, localEdges, hydro, mesh);
    return mesh;
}

}  // namespace env::world

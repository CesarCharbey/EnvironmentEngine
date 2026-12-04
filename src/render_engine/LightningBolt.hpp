#pragma once
// =============================================================================
//  src/render_engine/LightningBolt.hpp                                [DEV 2]
//
//  Générateur procédural d'éclairs nuage-sol par déplacement du point milieu
//  (Reed & Wyvill 1994 / NVIDIA Subdivision-Based Lightning 2007) :
//    * Tronc principal subdivisé récursivement (6 niveaux -> 64 segments) ;
//    * Branches secondaires + rameaux descendant vers le sol ;
//    * Ordre de révélation [0, 1] pour animer le traceur par paliers.
//
//  Interne au territoire Dev 2 : aucune dépendance vers src/world_engine/.
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace env::render {

inline constexpr std::size_t kMaxLightningSegments = 512;

/// Segment d'arc envoyé au GPU dans SSBO_LightList (layout std430 : 3 × vec4).
struct alignas(16) LightningSegmentGpu {
    glm::vec4 aWidth{0.0f};      ///< xyz = début (m), w = demi-largeur du cœur (m)
    glm::vec4 bIntensity{0.0f};  ///< xyz = fin (m),   w = intensité relative
    glm::vec4 meta{0.0f};        ///< x = revealOrder [0..1], y = isBranch (0/1), z = branchDepth, w = 0
};
static_assert(sizeof(LightningSegmentGpu) == 48, "LightningSegmentGpu: 3 x vec4 (std430)");

namespace detail {

inline float LightningRand01(std::uint32_t& state) noexcept {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8u) * (1.0f / 16777216.0f);
}

inline float LightningRandSigned(std::uint32_t& state) noexcept {
    return LightningRand01(state) * 2.0f - 1.0f;
}

struct SubdivideSegment {
    glm::vec3 a;
    glm::vec3 b;
    float     t0;
    float     t1;
};

struct ForkSeed {
    glm::vec3 start;
    glm::vec3 dir;
    float     length;
    float     tStart;
    float     tEnd;
    float     width;
    float     intensity;
    int       depth;
    int       levels;
};

/// Construit une base orthonormée perpendiculaire à `dir` et applique un décalage latéral
/// (biaisé horizontalement en XZ avec une faible composante Y pour conserver la descente).
inline glm::vec3 JitteredMidpoint(const glm::vec3& a, const glm::vec3& b, float scaleRatio,
                                  std::uint32_t& rngState) noexcept {
    const glm::vec3 delta  = b - a;
    const float     segLen = glm::length(delta);
    if (segLen < 1e-3f) return 0.5f * (a + b);

    const glm::vec3 dir   = delta / segLen;
    const glm::vec3 ref   = std::abs(dir.y) < 0.95f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 side1 = glm::normalize(glm::cross(dir, ref));
    const glm::vec3 side2 = glm::cross(side1, dir);

    const float angle = LightningRand01(rngState) * 6.2831853f;
    const float mag   = (0.35f + 0.65f * LightningRand01(rngState)) * scaleRatio * segLen;
    glm::vec3   perp  = side1 * std::cos(angle) + side2 * std::sin(angle);
    perp.y *= 0.30f;  // privilégie les zigzags horizontaux pour éviter les boucles montantes

    glm::vec3 mid = 0.5f * (a + b) + perp * mag;
    // Garantit une progression monotone vers le bas quand a.y > b.y.
    if (a.y > b.y) {
        const float margin = 0.12f * (a.y - b.y);
        mid.y              = std::clamp(mid.y, b.y + margin, a.y - margin);
    }
    return mid;
}

inline void EmitBranchChain(const ForkSeed& seed, std::uint32_t& rngState, std::vector<LightningSegmentGpu>& out,
                            std::vector<ForkSeed>* childTwigs) {
    if (out.size() >= kMaxLightningSegments) return;

    const glm::vec3 endPos = seed.start + glm::normalize(seed.dir) * seed.length;
    std::vector<SubdivideSegment> cur = {{seed.start, endPos, seed.tStart, seed.tEnd}};
    std::vector<SubdivideSegment> next;
    next.reserve(16);

    for (int lvl = 0; lvl < seed.levels; ++lvl) {
        next.clear();
        next.reserve(cur.size() * 2);
        for (const SubdivideSegment& s : cur) {
            const glm::vec3 mid  = JitteredMidpoint(s.a, s.b, 0.24f, rngState);
            const float     tMid = 0.5f * (s.t0 + s.t1);
            next.push_back({s.a, mid, s.t0, tMid});
            next.push_back({mid, s.b, tMid, s.t1});

            if (childTwigs != nullptr && lvl >= 1 && lvl <= 2 && LightningRand01(rngState) < 0.22f) {
                glm::vec3 twigDir = glm::normalize(mid - s.a);
                twigDir.x += LightningRandSigned(rngState) * 0.75f;
                twigDir.z += LightningRandSigned(rngState) * 0.75f;
                twigDir.y  = -std::max(0.35f, std::abs(twigDir.y) + 0.25f);
                childTwigs->push_back({
                    mid,
                    glm::normalize(twigDir),
                    seed.length * (0.28f + 0.22f * LightningRand01(rngState)),
                    tMid,
                    std::min(1.0f, tMid + (seed.tEnd - seed.tStart) * 0.45f),
                    seed.width * (0.50f + 0.15f * LightningRand01(rngState)),
                    seed.intensity * (0.50f + 0.20f * LightningRand01(rngState)),
                    seed.depth + 1,
                    3,
                });
            }
        }
        cur.swap(next);
    }

    const float nSeg = static_cast<float>(cur.size());
    for (std::size_t i = 0; i < cur.size() && out.size() < kMaxLightningSegments; ++i) {
        const float u     = static_cast<float>(i) / std::max(nSeg, 1.0f);
        const float taper = 1.0f - 0.55f * u;
        const float fade  = 1.0f - 0.50f * u;
        LightningSegmentGpu seg{};
        seg.aWidth     = glm::vec4(cur[i].a, seed.width * taper);
        seg.bIntensity = glm::vec4(cur[i].b, seed.intensity * fade);
        seg.meta       = glm::vec4(cur[i].t0, 1.0f, static_cast<float>(seed.depth), 0.0f);
        out.push_back(seg);
    }
}

}  // namespace detail

/// Génère un éclair nuage-sol complet (tronc principal + branches secondaires + rameaux) dans `out`.
inline void GenerateLightningBolt(glm::vec3 startPos, glm::vec3 endPos, std::uint32_t& rngState,
                                  std::vector<LightningSegmentGpu>& out) {
    out.clear();
    out.reserve(kMaxLightningSegments);

    const float totalDrop = std::max(startPos.y - endPos.y, 100.0f);

    // 1. Tronc principal : 6 niveaux -> 64 segments
    constexpr int kMainLevels = 6;
    std::vector<detail::SubdivideSegment> cur = {{startPos, endPos, 0.0f, 1.0f}};
    std::vector<detail::SubdivideSegment> next;
    std::vector<detail::ForkSeed>         branches;
    branches.reserve(10);

    for (int lvl = 0; lvl < kMainLevels; ++lvl) {
        next.clear();
        next.reserve(cur.size() * 2);
        for (const detail::SubdivideSegment& s : cur) {
            const glm::vec3 mid  = detail::JitteredMidpoint(s.a, s.b, 0.24f, rngState);
            const float     tMid = 0.5f * (s.t0 + s.t1);
            next.push_back({s.a, mid, s.t0, tMid});
            next.push_back({mid, s.b, tMid, s.t1});

            // Fourches secondaires aux niveaux intermédiaires (1..3), inclinées vers le bas.
            if (lvl >= 1 && lvl <= 3 && branches.size() < 8u && tMid < 0.85f) {
                const float prob = (lvl == 1) ? 0.85f : (lvl == 2 ? 0.55f : 0.35f);
                if (detail::LightningRand01(rngState) < prob) {
                    const glm::vec3 trunkDir = glm::normalize(s.b - s.a);
                    const float     yaw      = detail::LightningRand01(rngState) * 6.2831853f;
                    const float     spread   = 0.45f + 0.55f * detail::LightningRand01(rngState);
                    glm::vec3       bDir(trunkDir.x + std::cos(yaw) * spread,
                                         -std::max(0.45f, std::abs(trunkDir.y) * (0.55f + 0.35f * detail::LightningRand01(rngState))),
                                         trunkDir.z + std::sin(yaw) * spread);
                    bDir = glm::normalize(bDir);
                    const float bLen = totalDrop * (0.20f + 0.30f * (1.0f - tMid) * detail::LightningRand01(rngState));
                    const float dt   = std::min(1.0f - tMid, 0.25f + 0.25f * detail::LightningRand01(rngState));
                    branches.push_back({
                        mid,
                        bDir,
                        bLen,
                        tMid,
                        tMid + dt,
                        3.2f * (0.40f + 0.20f * detail::LightningRand01(rngState)),
                        0.35f + 0.30f * detail::LightningRand01(rngState),
                        1,
                        (lvl <= 2) ? 4 : 3,
                    });
                }
            }
        }
        cur.swap(next);
    }

    // Assure au moins 4 branches si les tirages initiaux ont été timides.
    for (int attempt = 0; attempt < 6 && branches.size() < 4u && !cur.empty(); ++attempt) {
        const std::size_t idx = std::clamp(
            static_cast<std::size_t>((0.15f + 0.60f * detail::LightningRand01(rngState)) * static_cast<float>(cur.size())),
            std::size_t{0}, cur.size() - 1);
        const auto& seg = cur[idx];
        const float yaw = detail::LightningRand01(rngState) * 6.2831853f;
        glm::vec3   bDir = glm::normalize(glm::vec3(std::cos(yaw) * 0.7f, -0.75f, std::sin(yaw) * 0.7f));
        const float bLen = totalDrop * (0.18f + 0.22f * detail::LightningRand01(rngState));
        branches.push_back({
            seg.a,
            bDir,
            bLen,
            seg.t0,
            std::min(1.0f, seg.t0 + 0.30f),
            3.2f * (0.40f + 0.20f * detail::LightningRand01(rngState)),
            0.35f + 0.30f * detail::LightningRand01(rngState),
            1,
            3,
        });
    }

    // Émet d'abord les 64 segments du tronc principal pour qu'ils ne soient jamais tronqués.
    for (const detail::SubdivideSegment& s : cur) {
        if (out.size() >= kMaxLightningSegments) break;
        LightningSegmentGpu seg{};
        seg.aWidth     = glm::vec4(s.a, 3.2f);
        seg.bIntensity = glm::vec4(s.b, 1.0f);
        seg.meta       = glm::vec4(s.t0, 0.0f, 0.0f, 0.0f);
        out.push_back(seg);
    }

    // 2. Branches secondaires + collecte des rameaux de profondeur 2.
    std::vector<detail::ForkSeed> twigs;
    twigs.reserve(16);
    for (const detail::ForkSeed& b : branches) {
        if (out.size() >= kMaxLightningSegments) break;
        detail::EmitBranchChain(b, rngState, out, &twigs);
    }
    for (const detail::ForkSeed& tw : twigs) {
        if (out.size() >= kMaxLightningSegments) break;
        detail::EmitBranchChain(tw, rngState, out, nullptr);
    }
}

}  // namespace env::render

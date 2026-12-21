// =============================================================================
//  src/render_engine/FoliageMeshLibrary.cpp                           [DEV 2]
//  Implémentation des meshes 3D procéduraux et du chargeur .obj / .mtl / .tga
//  pour les 4 archétypes de végétation (OpenGL 4.6 DSA uniquement).
// =============================================================================
#include "render_engine/FoliageMeshLibrary.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <glm/gtc/constants.hpp>

namespace env::render {
namespace {

constexpr float kTwoPi = 6.28318530718f;

float Hash01(std::uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return static_cast<float>(x & 0x00FFFFFFu) / 16777216.0f;
}

float SrgbToLinear(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

std::string ToLowerAscii(std::string_view s) {
    std::string out(s);
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

bool ContainsAny(std::string_view haystack, std::initializer_list<std::string_view> needles) {
    for (const std::string_view n : needles) {
        if (haystack.find(n) != std::string_view::npos) return true;
    }
    return false;
}

/// Ajoute un triangle orienté vers l'extérieur (vérifié par dot(cross, hintOutward) >= 0 si non nul).
void PushTriangle(FoliageMeshData& mesh, std::uint32_t i0, std::uint32_t i1, std::uint32_t i2) {
    mesh.indices.push_back(i0);
    mesh.indices.push_back(i1);
    mesh.indices.push_back(i2);
}

void PushTriangleOutward(FoliageMeshData& mesh, std::uint32_t i0, std::uint32_t i1, std::uint32_t i2,
                         const glm::vec3& centerRef) {
    const glm::vec3& p0 = mesh.vertices[i0].position;
    const glm::vec3& p1 = mesh.vertices[i1].position;
    const glm::vec3& p2 = mesh.vertices[i2].position;
    const glm::vec3  n  = glm::cross(p1 - p0, p2 - p0);
    const glm::vec3  tc = (p0 + p1 + p2) * (1.0f / 3.0f) - centerRef;
    if (glm::dot(n, tc) < 0.0f) std::swap(i1, i2);
    PushTriangle(mesh, i0, i1, i2);
}

/// Tube / tronc effilé à sections circulaires (nappes continues CCW).
void AppendTaperedTube(FoliageMeshData& mesh, const std::vector<glm::vec3>& spinePts,
                       const std::vector<float>& radii, int sides, const glm::vec3& baseColor,
                       float leafMask, float maxHeightForWind, float windScale) {
    const int rings = static_cast<int>(spinePts.size());
    if (rings < 2 || sides < 3) return;

    const std::uint32_t baseIdx = static_cast<std::uint32_t>(mesh.vertices.size());
    for (int r = 0; r < rings; ++r) {
        const float     vCoord = static_cast<float>(r) / static_cast<float>(rings - 1);
        const glm::vec3 c      = spinePts[static_cast<std::size_t>(r)];
        const glm::vec3 prev   = spinePts[static_cast<std::size_t>(std::max(0, r - 1))];
        const glm::vec3 next   = spinePts[static_cast<std::size_t>(std::min(rings - 1, r + 1))];
        glm::vec3       tang   = glm::normalize(next - prev);
        if (glm::dot(tang, tang) < 1e-6f) tang = glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 upRef = std::abs(tang.y) < 0.95f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        const glm::vec3 axisU = glm::normalize(glm::cross(upRef, tang));
        const glm::vec3 axisV = glm::cross(tang, axisU);

        const float rad = radii[static_cast<std::size_t>(r)];
        const float h01 = std::clamp(c.y / std::max(maxHeightForWind, 0.5f), 0.0f, 1.0f);
        const float wgt = std::pow(h01, 1.6f) * windScale;

        for (int s = 0; s < sides; ++s) {
            const float a   = kTwoPi * static_cast<float>(s) / static_cast<float>(sides);
            const glm::vec3 dir = std::cos(a) * axisU + std::sin(a) * axisV;
            const float ao  = std::clamp(0.68f + 0.32f * vCoord, 0.45f, 1.0f);
            FoliageMeshVertex v{};
            v.position    = c + dir * rad;
            v.normal      = glm::normalize(dir);
            v.uv          = {static_cast<float>(s) / static_cast<float>(sides), vCoord};
            v.colorWind   = {baseColor * (0.90f + 0.14f * Hash01(static_cast<std::uint32_t>(r * 31 + s))), wgt};
            v.foliageMeta = {leafMask, ao};
            mesh.vertices.push_back(v);
        }
    }

    for (int r = 0; r < rings - 1; ++r) {
        const glm::vec3 segCenter = 0.5f * (spinePts[static_cast<std::size_t>(r)] +
                                            spinePts[static_cast<std::size_t>(r + 1)]);
        for (int s = 0; s < sides; ++s) {
            const int           sn = (s + 1) % sides;
            const std::uint32_t a  = baseIdx + static_cast<std::uint32_t>(r * sides + s);
            const std::uint32_t b  = baseIdx + static_cast<std::uint32_t>(r * sides + sn);
            const std::uint32_t c  = baseIdx + static_cast<std::uint32_t>((r + 1) * sides + s);
            const std::uint32_t d  = baseIdx + static_cast<std::uint32_t>((r + 1) * sides + sn);
            PushTriangleOutward(mesh, a, c, b, segCenter);
            PushTriangleOutward(mesh, b, c, d, segCenter);
        }
    }
}

/// Icosaèdre subdivisé déformé organiquement (smooth pour feuillage ou flat-faceted pour rochers).
void AppendOrganicIcoLobe(FoliageMeshData& mesh, const glm::vec3& center, const glm::vec3& scale,
                          int subdivisions, std::uint32_t seed, float dispAmp, bool flatFacets,
                          const glm::vec3& color, float leafMask, float maxHeightForWind,
                          float windFloor, float windScale) {
    static constexpr float kPhi = 1.61803398875f;
    std::vector<glm::vec3> pts = {
        {-1,  kPhi, 0}, { 1,  kPhi, 0}, {-1, -kPhi, 0}, { 1, -kPhi, 0},
        { 0, -1,  kPhi}, { 0,  1,  kPhi}, { 0, -1, -kPhi}, { 0,  1, -kPhi},
        { kPhi, 0, -1}, { kPhi, 0,  1}, {-kPhi, 0, -1}, {-kPhi, 0,  1},
    };
    for (glm::vec3& p : pts) p = glm::normalize(p);

    std::vector<std::array<std::uint32_t, 3>> tris = {
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2},{10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},  {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},  {9, 8, 1},
    };

    for (int sub = 0; sub < subdivisions; ++sub) {
        std::unordered_map<std::uint64_t, std::uint32_t> midCache;
        auto GetMid = [&](std::uint32_t a, std::uint32_t b) {
            if (a > b) std::swap(a, b);
            const std::uint64_t key = (static_cast<std::uint64_t>(a) << 32u) | b;
            if (auto it = midCache.find(key); it != midCache.end()) return it->second;
            const std::uint32_t idx = static_cast<std::uint32_t>(pts.size());
            pts.push_back(glm::normalize(0.5f * (pts[a] + pts[b])));
            midCache.emplace(key, idx);
            return idx;
        };
        std::vector<std::array<std::uint32_t, 3>> next;
        next.reserve(tris.size() * 4);
        for (const auto& t : tris) {
            const std::uint32_t m0 = GetMid(t[0], t[1]);
            const std::uint32_t m1 = GetMid(t[1], t[2]);
            const std::uint32_t m2 = GetMid(t[2], t[0]);
            next.push_back({t[0], m0, m2});
            next.push_back({t[1], m1, m0});
            next.push_back({t[2], m2, m1});
            next.push_back({m0, m1, m2});
        }
        tris = std::move(next);
    }

    auto DisplaceDir = [&](const glm::vec3& u, std::size_t idx) {
        const float p0 = std::sin(u.x * 3.7f + static_cast<float>(seed) * 0.37f) *
                         std::cos(u.z * 3.3f - static_cast<float>(seed) * 0.21f);
        const float p1 = std::sin((u.y * 4.9f + u.x * 2.1f) + static_cast<float>(seed) * 0.73f);
        const float n  = 1.0f + dispAmp * (0.65f * p0 + 0.35f * p1);
        glm::vec3   local = u * scale * n;
        // Légère aplatissement sous les houppiers / rochers pour une assise naturelle
        if (u.y < -0.2f && !flatFacets) local.y *= 0.78f;
        (void)idx;
        return center + local;
    };

    if (flatFacets) {
        for (std::size_t ti = 0; ti < tris.size(); ++ti) {
            const auto&     t  = tris[ti];
            const glm::vec3 p0 = DisplaceDir(pts[t[0]], t[0]);
            const glm::vec3 p1 = DisplaceDir(pts[t[1]], t[1]);
            const glm::vec3 p2 = DisplaceDir(pts[t[2]], t[2]);
            glm::vec3       fn = glm::cross(p1 - p0, p2 - p0);
            const glm::vec3 tc = (p0 + p1 + p2) * (1.0f / 3.0f);
            bool            flip = glm::dot(fn, tc - center) < 0.0f;
            if (flip) fn = -fn;
            fn = glm::dot(fn, fn) > 1e-10f ? glm::normalize(fn) : glm::vec3(0.0f, 1.0f, 0.0f);

            const float tone = 0.86f + 0.28f * Hash01(seed + static_cast<std::uint32_t>(ti * 17));
            const std::uint32_t vBase = static_cast<std::uint32_t>(mesh.vertices.size());
            const glm::vec3     ps[3] = {p0, flip ? p2 : p1, flip ? p1 : p2};
            for (int k = 0; k < 3; ++k) {
                const float h01 = std::clamp(ps[k].y / std::max(maxHeightForWind, 0.5f), 0.0f, 1.0f);
                const float ao  = std::clamp(0.68f + 0.32f * (0.5f + 0.5f * fn.y), 0.45f, 1.0f);
                FoliageMeshVertex v{};
                v.position    = ps[k];
                v.normal      = fn;
                v.uv          = {0.5f + 0.5f * pts[t[static_cast<std::size_t>(k)]].x,
                                 0.5f + 0.5f * pts[t[static_cast<std::size_t>(k)]].z};
                v.colorWind   = {color * tone, windScale > 0.0f ? std::max(windFloor, h01) * windScale : 0.0f};
                v.foliageMeta = {leafMask, ao};
                mesh.vertices.push_back(v);
            }
            PushTriangle(mesh, vBase + 0u, vBase + 1u, vBase + 2u);
        }
        return;
    }

    const std::uint32_t vBase = static_cast<std::uint32_t>(mesh.vertices.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const glm::vec3 u   = pts[i];
        const glm::vec3 pos = DisplaceDir(u, i);
        const glm::vec3 n   = glm::normalize(u * glm::vec3(1.0f / std::max(scale.x, 0.1f),
                                                           1.0f / std::max(scale.y, 0.1f),
                                                           1.0f / std::max(scale.z, 0.1f)));
        const float h01   = std::clamp(pos.y / std::max(maxHeightForWind, 0.5f), 0.0f, 1.0f);
        const float outR  = glm::length(pos - center) / std::max(glm::length(scale), 0.1f);
        const float ao    = std::clamp(0.52f + 0.34f * outR + 0.16f * std::max(n.y, 0.0f), 0.38f, 1.0f);
        const float tint  = 0.85f + 0.25f * Hash01(seed + static_cast<std::uint32_t>(i * 13));
        const float wgt   = (windFloor + (1.0f - windFloor) * std::pow(h01, 1.25f)) * windScale;
        FoliageMeshVertex v{};
        v.position    = pos;
        v.normal      = n;
        v.uv          = {0.5f + 0.5f * std::atan2(u.z, u.x) / kTwoPi, 0.5f + 0.5f * u.y};
        v.colorWind   = {color * tint, wgt};
        v.foliageMeta = {leafMask, ao};
        mesh.vertices.push_back(v);
    }
    for (const auto& t : tris) {
        PushTriangleOutward(mesh, vBase + t[0], vBase + t[1], vBase + t[2], center);
    }
}

/// Couronne feuillue conique festonnée (jupe de branches tombantes) pour donner du caractère aux arbres.
void AppendScallopedCanopyTier(FoliageMeshData& mesh, float yBase, float yTop, float radiusBase,
                               int radialSegments, std::uint32_t seed, const glm::vec3& color,
                               float maxHeightForWind) {
    const std::uint32_t baseIdx = static_cast<std::uint32_t>(mesh.vertices.size());
    const float         yMid    = glm::mix(yBase, yTop, 0.42f);

    // Sommet apex de la strate
    {
        FoliageMeshVertex apex{};
        apex.position    = {0.0f, yTop, 0.0f};
        apex.normal      = {0.0f, 1.0f, 0.0f};
        apex.uv          = {0.5f, 1.0f};
        apex.colorWind   = {color * 1.04f, std::pow(std::clamp(yTop / maxHeightForWind, 0.0f, 1.0f), 1.3f)};
        apex.foliageMeta = {1.0f, 0.96f};
        mesh.vertices.push_back(apex);
    }

    // Anneau intermédiaire (épaulement) + anneau bas festonné
    for (int ring = 0; ring < 2; ++ring) {
        const float rRing = (ring == 0) ? radiusBase * 0.62f : radiusBase;
        const float yRing = (ring == 0) ? yMid : yBase;
        for (int s = 0; s < radialSegments; ++s) {
            const float a      = kTwoPi * static_cast<float>(s) / static_cast<float>(radialSegments);
            const float jitter = 0.84f + 0.30f * Hash01(seed + static_cast<std::uint32_t>(ring * 41 + s * 7));
            const float droop  = (ring == 1 && (s & 1) == 1) ? -0.22f * radiusBase : 0.0f;
            const float r      = rRing * jitter;
            const float y      = yRing + droop;
            const glm::vec3 p(r * std::cos(a), y, r * std::sin(a));
            const glm::vec3 n = glm::normalize(glm::vec3(std::cos(a), ring == 0 ? 0.55f : 0.25f, std::sin(a)));
            const float     h01 = std::clamp(y / maxHeightForWind, 0.0f, 1.0f);

            FoliageMeshVertex v{};
            v.position    = p;
            v.normal      = n;
            v.uv          = {static_cast<float>(s) / static_cast<float>(radialSegments), ring == 0 ? 0.55f : 0.1f};
            v.colorWind   = {color * (ring == 0 ? 0.95f : 0.82f), 0.22f + 0.78f * std::pow(h01, 1.25f)};
            v.foliageMeta = {1.0f, ring == 0 ? 0.82f : 0.62f};
            mesh.vertices.push_back(v);
        }
    }

    // Centre inférieur fermé pour que la strate soit propre même vue du dessous
    const std::uint32_t bottomCenter = static_cast<std::uint32_t>(mesh.vertices.size());
    {
        FoliageMeshVertex bc{};
        bc.position    = {0.0f, yBase + 0.18f, 0.0f};
        bc.normal      = {0.0f, -0.35f, 0.0f};
        bc.uv          = {0.5f, 0.0f};
        bc.colorWind   = {color * 0.78f, std::pow(std::clamp(yBase / maxHeightForWind, 0.0f, 1.0f), 1.4f) * 0.5f};
        bc.foliageMeta = {1.0f, 0.65f};
        mesh.vertices.push_back(bc);
    }

    const glm::vec3 tierCenter(0.0f, 0.5f * (yBase + yTop), 0.0f);
    const std::uint32_t ring0 = baseIdx + 1u;
    const std::uint32_t ring1 = baseIdx + 1u + static_cast<std::uint32_t>(radialSegments);
    for (int s = 0; s < radialSegments; ++s) {
        const std::uint32_t sn = static_cast<std::uint32_t>((s + 1) % radialSegments);
        const std::uint32_t su = static_cast<std::uint32_t>(s);
        PushTriangleOutward(mesh, baseIdx, ring0 + sn, ring0 + su, tierCenter);
        PushTriangleOutward(mesh, ring0 + su, ring0 + sn, ring1 + su, tierCenter);
        PushTriangleOutward(mesh, ring1 + su, ring0 + sn, ring1 + sn, tierCenter);
        PushTriangleOutward(mesh, bottomCenter, ring1 + su, ring1 + sn, tierCenter);
    }
}

void ComputeMeshBoundsAndHeight(FoliageMeshData& mesh) {
    float maxY = 0.25f;
    for (const auto& v : mesh.vertices) maxY = std::max(maxY, v.position.y);
    mesh.meshHeight = maxY;
}

FoliageMeshData BuildGrassMesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Grass)";
    const int blades = 7;
    const int segs   = 2;

    for (int b = 0; b < blades; ++b) {
        const float angle   = kTwoPi * static_cast<float>(b) / static_cast<float>(blades) +
                              0.28f * Hash01(static_cast<std::uint32_t>(b * 19 + 3));
        const float rOff    = 0.06f + 0.16f * Hash01(static_cast<std::uint32_t>(b * 37 + 5));
        const float bladeH  = 0.52f + 0.36f * Hash01(static_cast<std::uint32_t>(b * 53 + 7));
        const float baseW   = 0.055f + 0.025f * Hash01(static_cast<std::uint32_t>(b * 71 + 11));
        const float leanOut = 0.14f + 0.18f * Hash01(static_cast<std::uint32_t>(b * 89 + 13));

        const glm::vec3 dirOut(std::cos(angle), 0.0f, std::sin(angle));
        const glm::vec3 dirSide(-dirOut.z, 0.0f, dirOut.x);
        const glm::vec3 root = dirOut * rOff;

        // Une seule face par brin : gbuffer_foliage retourne la normale via !gl_FrontFacing (GL_CULL_FACE desactive).
        const std::uint32_t baseIdx = static_cast<std::uint32_t>(mesh.vertices.size());

        for (int row = 0; row <= segs; ++row) {
            const float     t      = static_cast<float>(row) / static_cast<float>(segs);
            const float     w      = baseW * (1.0f - t);
            const float     bendR  = leanOut * (t * t);
            const float     y      = bladeH * (t - 0.16f * t * t);
            const glm::vec3 center = root + dirOut * bendR + glm::vec3(0.0f, y, 0.0f);
            const glm::vec3 n = glm::normalize(glm::vec3(dirOut.x * 0.18f, 0.96f, dirOut.z * 0.18f));

            const glm::vec3 col = glm::mix(glm::vec3(0.68f, 0.72f, 0.52f),
                                           glm::vec3(0.95f, 1.00f, 0.88f), t);
            const float wgt = std::pow(t, 1.65f);
            const float ao  = 0.80f + 0.20f * t;

            if (row < segs) {
                for (int k = 0; k < 2; ++k) {
                    const float sSign = (k == 0) ? -1.0f : 1.0f;
                    FoliageMeshVertex v{};
                    v.position    = center + dirSide * (w * sSign);
                    v.normal      = n;
                    v.uv          = {k == 0 ? 0.0f : 1.0f, t};
                    v.colorWind   = {col, wgt};
                    v.foliageMeta = {1.0f, ao};
                    mesh.vertices.push_back(v);
                }
            } else {
                FoliageMeshVertex tip{};
                tip.position    = center;
                tip.normal      = n;
                tip.uv          = {0.5f, 1.0f};
                tip.colorWind   = {col, wgt};
                tip.foliageMeta = {1.0f, 1.0f};
                mesh.vertices.push_back(tip);
            }
        }

        for (int row = 0; row < segs - 1; ++row) {
            const std::uint32_t i0 = baseIdx + static_cast<std::uint32_t>(row * 2);
            const std::uint32_t i1 = i0 + 1u;
            const std::uint32_t i2 = i0 + 2u;
            const std::uint32_t i3 = i0 + 3u;
            PushTriangle(mesh, i0, i2, i1);
            PushTriangle(mesh, i1, i2, i3);
        }
        const std::uint32_t lastL = baseIdx + static_cast<std::uint32_t>((segs - 1) * 2);
        const std::uint32_t lastR = lastL + 1u;
        const std::uint32_t tip   = lastL + 2u;
        PushTriangle(mesh, lastL, tip, lastR);
    }

    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

FoliageMeshData BuildShrubMesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Shrub)";
    const float maxH = 1.45f;

    AppendTaperedTube(mesh,
                      {{0.0f, -0.15f, 0.0f}, {0.03f, 0.25f, -0.02f}, {0.06f, 0.62f, 0.03f}},
                      {0.10f, 0.07f, 0.035f}, 6, glm::vec3(0.11f, 0.075f, 0.048f), 0.0f, maxH, 0.30f);

    const std::array<glm::vec4, 5> lobes = {{
        { 0.00f, 0.72f,  0.00f, 0.72f},
        { 0.44f, 0.56f,  0.22f, 0.56f},
        {-0.42f, 0.58f,  0.26f, 0.54f},
        { 0.12f, 0.52f, -0.44f, 0.56f},
        { 0.06f, 1.02f,  0.04f, 0.48f},
    }};
    for (std::size_t i = 0; i < lobes.size(); ++i) {
        const glm::vec3 c(lobes[i].x, lobes[i].y, lobes[i].z);
        const float     r = lobes[i].w;
        AppendOrganicIcoLobe(mesh, c, glm::vec3(r, r * 0.78f, r * 0.96f), 0,
                             static_cast<std::uint32_t>(300 + i * 29), 0.16f, false,
                             glm::vec3(0.84f, 0.92f, 0.78f), 1.0f, maxH, 0.18f, 0.95f);
    }

    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

FoliageMeshData BuildTreeMesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Tree)";
    const float     maxH  = 10.2f;
    const glm::vec3 bark(0.11f, 0.072f, 0.045f);
    const glm::vec3 leafTint(0.86f, 0.94f, 0.80f);

    AppendTaperedTube(
        mesh,
        {
            { 0.00f, -0.55f,  0.00f},
            { 0.02f,  0.00f,  0.01f},
            { 0.10f,  2.20f,  0.04f},
            { 0.10f,  4.80f, -0.04f},
            { 0.02f,  7.40f, -0.02f},
        },
        {0.46f, 0.31f, 0.21f, 0.13f, 0.04f},
        6, bark, 0.0f, maxH, 0.42f);

    const std::array<glm::vec2, 3> brAngles = {{
        {0.55f, 3.0f}, {2.65f, 3.7f}, {4.65f, 4.3f}
    }};
    for (std::size_t i = 0; i < brAngles.size(); ++i) {
        const float     ang = brAngles[i].x;
        const float     yb  = brAngles[i].y;
        const glm::vec3 dir(std::cos(ang), 0.42f, std::sin(ang));
        const glm::vec3 p0(0.10f * std::cos(ang), yb, 0.10f * std::sin(ang));
        AppendTaperedTube(mesh, {p0, p0 + dir * 1.15f, p0 + dir * 2.15f}, {0.10f, 0.065f, 0.03f},
                          4, bark, 0.0f, maxH, 0.55f);
    }

    AppendScallopedCanopyTier(mesh, 2.75f, 5.95f, 2.85f, 8, 41u, leafTint * 0.94f, maxH);
    AppendScallopedCanopyTier(mesh, 4.85f, 8.05f, 2.20f, 8, 83u, leafTint, maxH);
    AppendScallopedCanopyTier(mesh, 6.85f, 9.95f, 1.38f, 6, 127u, leafTint * 1.05f, maxH);

    const std::array<glm::vec4, 4> crownClusters = {{
        { 1.45f, 4.35f,  0.65f, 1.40f},
        {-1.35f, 4.65f,  0.85f, 1.35f},
        { 0.15f, 4.50f, -1.45f, 1.35f},
        { 0.10f, 6.45f,  0.10f, 1.30f},
    }};
    for (std::size_t i = 0; i < crownClusters.size(); ++i) {
        const glm::vec3 c(crownClusters[i].x, crownClusters[i].y, crownClusters[i].z);
        const float     r = crownClusters[i].w;
        AppendOrganicIcoLobe(mesh, c, glm::vec3(r, r * 0.76f, r), 0,
                             static_cast<std::uint32_t>(500 + i * 37), 0.18f, false,
                             leafTint, 1.0f, maxH, 0.25f, 1.0f);
    }

    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

FoliageMeshData BuildRockMesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Rock)";
    AppendOrganicIcoLobe(mesh, glm::vec3(0.0f, 0.34f, 0.0f), glm::vec3(1.12f, 0.62f, 0.86f), 1,
                         911u, 0.24f, true, glm::vec3(0.24f, 0.23f, 0.21f), 0.0f, 1.0f, 0.0f, 0.0f);
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

FoliageMeshData BuildGrassLod1Mesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Grass LOD1)";
    mesh.meshHeight  = 0.7f;
    return mesh;
}

FoliageMeshData BuildShrubLod1Mesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Shrub LOD1)";
    const float maxH = 1.45f;
    AppendOrganicIcoLobe(mesh, glm::vec3(0.0f, 0.66f, 0.0f), glm::vec3(0.88f, 0.66f, 0.86f), 0,
                         300u, 0.14f, false, glm::vec3(0.84f, 0.92f, 0.78f), 1.0f, maxH, 0.18f, 0.95f);
    AppendOrganicIcoLobe(mesh, glm::vec3(0.08f, 0.95f, -0.05f), glm::vec3(0.62f, 0.48f, 0.60f), 0,
                         329u, 0.14f, false, glm::vec3(0.84f, 0.92f, 0.78f), 1.0f, maxH, 0.18f, 0.95f);
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

FoliageMeshData BuildTreeLod1Mesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Tree LOD1)";
    const float     maxH  = 10.2f;
    const glm::vec3 bark(0.11f, 0.072f, 0.045f);
    const glm::vec3 leafTint(0.86f, 0.94f, 0.80f);

    AppendTaperedTube(
        mesh,
        {{0.0f, -0.5f, 0.0f}, {0.06f, 3.0f, 0.02f}, {0.02f, 7.0f, 0.0f}},
        {0.44f, 0.22f, 0.05f},
        5, bark, 0.0f, maxH, 0.42f);

    AppendScallopedCanopyTier(mesh, 2.75f, 5.95f, 2.85f, 6, 41u, leafTint * 0.94f, maxH);
    AppendScallopedCanopyTier(mesh, 4.85f, 8.05f, 2.20f, 6, 83u, leafTint, maxH);
    AppendScallopedCanopyTier(mesh, 6.85f, 9.95f, 1.38f, 6, 127u, leafTint * 1.05f, maxH);

    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

FoliageMeshData BuildRockLod1Mesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Procedural (Rock LOD1)";
    AppendOrganicIcoLobe(mesh, glm::vec3(0.0f, 0.34f, 0.0f), glm::vec3(1.12f, 0.62f, 0.86f), 0,
                         911u, 0.22f, true, glm::vec3(0.24f, 0.23f, 0.21f), 0.0f, 1.0f, 0.0f, 0.0f);
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

/// Brin d'herbe courbé botanique (largeur réaliste 12-25 mm, flexion parabolique, twist léger).
/// Retourne la position et la tangente à la pointe pour y accrocher un épi ou une fleur.
void AppendCurvedGrassBlade(FoliageMeshData& mesh, const glm::vec3& root, float angle, float height,
                            float halfWidth, float leanOut, float droopFactor, int quadSegs,
                            float twistRad, float toneMul, float partType,
                            glm::vec3* outTipPos = nullptr, glm::vec3* outTipDir = nullptr) {
    const glm::vec3 dirOut(std::cos(angle), 0.0f, std::sin(angle));
    const glm::vec3 dirSide(-dirOut.z, 0.0f, dirOut.x);
    const float     ct = std::cos(twistRad);
    const float     st = std::sin(twistRad);
    const glm::vec3 sideVec = dirSide * ct + dirOut * st;

    const std::uint32_t baseIdx = static_cast<std::uint32_t>(mesh.vertices.size());
    glm::vec3 prevCenter = root;

    for (int row = 0; row <= quadSegs; ++row) {
        const float     h01   = static_cast<float>(row) / static_cast<float>(quadSegs + 1);
        const float     taper = 1.0f - 0.62f * std::pow(h01, 1.55f);
        const float     w     = halfWidth * taper;
        const float     bendR = leanOut * std::pow(h01, 1.85f);
        const float     y     = height * (h01 - droopFactor * std::pow(h01, 2.3f));
        const glm::vec3 center = root + dirOut * bendR + glm::vec3(0.0f, y, 0.0f);
        const glm::vec3 n = glm::normalize(glm::vec3(dirOut.x * (0.14f + 0.18f * h01), 0.96f,
                                                     dirOut.z * (0.14f + 0.18f * h01)));
        const float     wgt = std::pow(h01, 1.55f);
        const float     ao  = glm::mix(0.42f, 1.0f, std::pow(h01, 0.85f));
        prevCenter          = center;

        for (int k = 0; k < 2; ++k) {
            const float sSign = (k == 0) ? -1.0f : 1.0f;
            FoliageMeshVertex v{};
            v.position    = center + sideVec * (w * sSign);
            v.normal      = n;
            v.uv          = {k == 0 ? 0.0f : 1.0f, h01};
            v.colorWind   = {glm::vec3(toneMul), wgt};
            v.foliageMeta = {partType, ao};
            mesh.vertices.push_back(v);
        }
    }

    // Pointe effilée
    const glm::vec3 tipPos = root + dirOut * leanOut + glm::vec3(0.0f, height * (1.0f - droopFactor), 0.0f);
    const glm::vec3 tipN   = glm::normalize(glm::vec3(dirOut.x * 0.28f, 0.94f, dirOut.z * 0.28f));
    {
        FoliageMeshVertex tip{};
        tip.position    = tipPos;
        tip.normal      = tipN;
        tip.uv          = {0.5f, 1.0f};
        tip.colorWind   = {glm::vec3(toneMul), 1.0f};
        tip.foliageMeta = {partType, 1.0f};
        mesh.vertices.push_back(tip);
    }

    for (int row = 0; row < quadSegs; ++row) {
        const std::uint32_t i0 = baseIdx + static_cast<std::uint32_t>(row * 2);
        PushTriangle(mesh, i0, i0 + 2u, i0 + 1u);
        PushTriangle(mesh, i0 + 1u, i0 + 2u, i0 + 3u);
    }
    const std::uint32_t lastL = baseIdx + static_cast<std::uint32_t>(quadSegs * 2);
    PushTriangle(mesh, lastL, lastL + 2u, lastL + 1u);

    if (outTipPos) *outTipPos = tipPos;
    if (outTipDir) {
        const glm::vec3 d = tipPos - prevCenter;
        *outTipDir = (glm::dot(d, d) > 1e-6f) ? glm::normalize(d) : glm::vec3(0.0f, 1.0f, 0.0f);
    }
}

/// Panicule d'avoine sauvage dorée (2 losanges 3D croisés = 4 tris, partType = 2.0).
void AppendSeedPanicle(FoliageMeshData& mesh, const glm::vec3& tipPos, const glm::vec3& tipDir,
                       float length, float halfWidth, float toneMul) {
    const glm::vec3 fwd = glm::normalize(tipDir + glm::vec3(0.0f, -0.25f, 0.0f));
    const glm::vec3 ref = (std::abs(fwd.y) < 0.92f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 axU = glm::normalize(glm::cross(ref, fwd));
    const glm::vec3 axV = glm::cross(fwd, axU);

    for (int p = 0; p < 2; ++p) {
        const glm::vec3 side = (p == 0) ? axU : axV;
        const glm::vec3 n    = glm::normalize(glm::vec3(0.0f, 0.85f, 0.0f) + ((p == 0) ? axV : axU) * 0.35f);
        const std::uint32_t baseIdx = static_cast<std::uint32_t>(mesh.vertices.size());
        const glm::vec3 pBase = tipPos - fwd * (length * 0.25f);
        const glm::vec3 pMidL = tipPos + fwd * (length * 0.28f) - side * halfWidth;
        const glm::vec3 pMidR = tipPos + fwd * (length * 0.28f) + side * halfWidth;
        const glm::vec3 pTip  = tipPos + fwd * (length * 0.85f);

        mesh.vertices.push_back({pBase, n, {0.5f, 0.0f}, {glm::vec3(toneMul), 0.95f}, {2.0f, 0.86f}});
        mesh.vertices.push_back({pMidL, n, {0.0f, 0.5f}, {glm::vec3(toneMul), 1.00f}, {2.0f, 0.96f}});
        mesh.vertices.push_back({pMidR, n, {1.0f, 0.5f}, {glm::vec3(toneMul), 1.00f}, {2.0f, 0.96f}});
        mesh.vertices.push_back({pTip,  n, {0.5f, 1.0f}, {glm::vec3(toneMul), 1.00f}, {2.0f, 1.00f}});
        PushTriangle(mesh, baseIdx, baseIdx + 2u, baseIdx + 1u);
        PushTriangle(mesh, baseIdx + 1u, baseIdx + 2u, baseIdx + 3u);
    }
}

/// Feuille large de trèfle / plante de sous-bois (losange arrondi = 2 tris, partType = 0.5).
void AppendCloverLeaf(FoliageMeshData& mesh, const glm::vec3& root, float angle, float height,
                      float length, float halfWidth, float toneMul) {
    const glm::vec3 dirOut(std::cos(angle), 0.0f, std::sin(angle));
    const glm::vec3 dirSide(-dirOut.z, 0.0f, dirOut.x);
    const glm::vec3 pBase = root + dirOut * 0.03f + glm::vec3(0.0f, height * 0.55f, 0.0f);
    const glm::vec3 pMidL = root + dirOut * (0.03f + length * 0.52f) - dirSide * halfWidth + glm::vec3(0.0f, height, 0.0f);
    const glm::vec3 pMidR = root + dirOut * (0.03f + length * 0.52f) + dirSide * halfWidth + glm::vec3(0.0f, height, 0.0f);
    const glm::vec3 pTip  = root + dirOut * (0.03f + length) + glm::vec3(0.0f, height * 0.88f, 0.0f);
    const glm::vec3 n     = glm::normalize(glm::vec3(dirOut.x * 0.22f, 0.96f, dirOut.z * 0.22f));

    const std::uint32_t baseIdx = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({pBase, n, {0.5f, 0.0f}, {glm::vec3(toneMul), 0.18f}, {0.5f, 0.58f}});
    mesh.vertices.push_back({pMidL, n, {0.0f, 0.55f}, {glm::vec3(toneMul), 0.35f}, {0.5f, 0.84f}});
    mesh.vertices.push_back({pMidR, n, {1.0f, 0.55f}, {glm::vec3(toneMul), 0.35f}, {0.5f, 0.84f}});
    mesh.vertices.push_back({pTip,  n, {0.5f, 1.0f}, {glm::vec3(toneMul), 0.42f}, {0.5f, 0.92f}});
    PushTriangle(mesh, baseIdx, baseIdx + 2u, baseIdx + 1u);
    PushTriangle(mesh, baseIdx + 1u, baseIdx + 2u, baseIdx + 3u);
}

/// Fleur sauvage en coupe à 4 pétales (4 tris, partType = 3.0, AO = 1.0).
void AppendWildflowerBlossom(FoliageMeshData& mesh, const glm::vec3& center, float petalRadius,
                             float yaw, float toneMul) {
    const glm::vec3 tiltN = glm::normalize(glm::vec3(std::cos(yaw) * 0.18f, 0.98f, std::sin(yaw) * 0.18f));
    const std::uint32_t cIdx = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({center, tiltN, {0.5f, 0.0f}, {glm::vec3(toneMul), 1.0f}, {3.0f, 1.0f}});

    for (int p = 0; p < 4; ++p) {
        const float     a   = yaw + static_cast<float>(p) * (kTwoPi * 0.25f);
        const glm::vec3 out(std::cos(a), 0.28f, std::sin(a));
        const glm::vec3 sid(-std::sin(a), 0.0f, std::cos(a));
        const glm::vec3 pL  = center + out * petalRadius - sid * (petalRadius * 0.44f);
        const glm::vec3 pR  = center + out * petalRadius + sid * (petalRadius * 0.44f);
        const std::uint32_t vL = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({pL, tiltN, {0.2f, 1.0f}, {glm::vec3(toneMul), 1.0f}, {3.0f, 1.0f}});
        mesh.vertices.push_back({pR, tiltN, {0.8f, 1.0f}, {glm::vec3(toneMul), 1.0f}, {3.0f, 1.0f}});
        PushTriangle(mesh, cIdx, vL, vL + 1u);
    }
}

/// Espèce 0 : Fétuque fine de prairie (~27 tris : 9 brins fins arqués, 1 segment + pointe, anti-overshading).
FoliageMeshData BuildGrassSpeciesFescue() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "GrassRing Fescue (27 tris)";
    for (int b = 0; b < 9; ++b) {
        const std::uint32_t seed    = static_cast<std::uint32_t>(b * 83 + 17);
        const bool          inner   = (b < 3);
        const float         angle   = kTwoPi * static_cast<float>(b) / (inner ? 3.0f : 6.0f) +
                                      (inner ? 0.3f : 0.0f) + 0.42f * (Hash01(seed + 1u) - 0.5f);
        const float         rOff    = inner ? (0.04f + 0.11f * Hash01(seed + 3u))
                                            : (0.12f + 0.22f * Hash01(seed + 3u));
        const float         bladeH  = inner ? glm::mix(0.22f, 0.34f, Hash01(seed + 5u))
                                            : glm::mix(0.38f, 0.54f, Hash01(seed + 5u));
        const float         halfW   = glm::mix(0.018f, 0.026f, Hash01(seed + 7u));
        const float         lean    = inner ? glm::mix(0.08f, 0.16f, Hash01(seed + 11u))
                                            : glm::mix(0.24f, 0.44f, Hash01(seed + 11u));
        const float         droop   = inner ? 0.10f : 0.24f;
        const float         twist   = (Hash01(seed + 13u) - 0.5f) * 0.44f;
        const float         toneMul = 0.88f + 0.24f * Hash01(seed + 19u);

        AppendCurvedGrassBlade(mesh, glm::vec3(std::cos(angle) * rOff, 0.0f, std::sin(angle) * rOff),
                               angle, bladeH, halfW, lean, droop, 1, twist, toneMul, 1.0f);
    }
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

/// Espèce 1 : Haute avoine sauvage avec épis dorés (~33 tris : 7 tiges + 3 panicules).
FoliageMeshData BuildGrassSpeciesWildOat() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "GrassRing WildOat (33 tris)";
    for (int b = 0; b < 7; ++b) {
        const std::uint32_t seed    = static_cast<std::uint32_t>(b * 107 + 41);
        const float         angle   = kTwoPi * static_cast<float>(b) / 7.0f + 0.38f * (Hash01(seed + 1u) - 0.5f);
        const float         rOff    = 0.05f + 0.24f * Hash01(seed + 3u);
        const bool          tall    = (b < 3);
        const float         bladeH  = tall ? glm::mix(0.68f, 0.88f, Hash01(seed + 5u))
                                           : glm::mix(0.48f, 0.64f, Hash01(seed + 5u));
        const float         halfW   = glm::mix(0.016f, 0.023f, Hash01(seed + 7u));
        const float         lean    = glm::mix(0.36f, 0.62f, Hash01(seed + 11u));
        const float         droop   = tall ? 0.28f : 0.20f;
        const float         twist   = (Hash01(seed + 13u) - 0.5f) * 0.40f;
        const float         toneMul = 0.90f + 0.22f * Hash01(seed + 19u);

        glm::vec3 tipPos, tipDir;
        AppendCurvedGrassBlade(mesh, glm::vec3(std::cos(angle) * rOff, 0.0f, std::sin(angle) * rOff),
                               angle, bladeH, halfW, lean, droop, 1, twist, toneMul, 1.0f,
                               &tipPos, &tipDir);
        if (tall) {
            AppendSeedPanicle(mesh, tipPos, tipDir, 0.13f, 0.023f, toneMul);
        }
    }
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

/// Espèce 2 : Trèfle de sous-bois & fleurs sauvages (~30 tris : 4 brins + 4 feuilles + 2 tiges fleuries).
FoliageMeshData BuildGrassSpeciesWildflower() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "GrassRing Wildflower (30 tris)";
    for (int b = 0; b < 4; ++b) {
        const std::uint32_t seed  = static_cast<std::uint32_t>(b * 71 + 109);
        const float         angle = kTwoPi * static_cast<float>(b) / 4.0f + 0.4f * (Hash01(seed + 1u) - 0.5f);
        const float         rOff  = 0.08f + 0.24f * Hash01(seed + 3u);
        const float         bladeH = glm::mix(0.20f, 0.38f, Hash01(seed + 5u));
        AppendCurvedGrassBlade(mesh, glm::vec3(std::cos(angle) * rOff, 0.0f, std::sin(angle) * rOff),
                               angle, bladeH, 0.020f, glm::mix(0.14f, 0.28f, Hash01(seed + 7u)),
                               0.18f, 1, 0.12f, 0.90f + 0.20f * Hash01(seed + 9u), 1.0f);
    }
    for (int c = 0; c < 4; ++c) {
        const std::uint32_t seed  = static_cast<std::uint32_t>(c * 59 + 211);
        const float         angle = kTwoPi * static_cast<float>(c) / 4.0f + 0.52f + 0.35f * (Hash01(seed + 1u) - 0.5f);
        const float         rOff  = 0.05f + 0.20f * Hash01(seed + 3u);
        const float         h     = glm::mix(0.12f, 0.24f, Hash01(seed + 5u));
        AppendCloverLeaf(mesh, glm::vec3(std::cos(angle) * rOff, 0.0f, std::sin(angle) * rOff),
                         angle, h, 0.12f, 0.036f, 0.88f + 0.22f * Hash01(seed + 7u));
    }
    for (int f = 0; f < 2; ++f) {
        const std::uint32_t seed  = static_cast<std::uint32_t>(f * 131 + 307);
        const float         angle = kTwoPi * static_cast<float>(f) / 2.0f + 0.65f;
        const float         rOff  = 0.06f + 0.14f * Hash01(seed + 3u);
        const float         stemH = glm::mix(0.28f, 0.44f, Hash01(seed + 5u));
        glm::vec3 tipPos, tipDir;
        AppendCurvedGrassBlade(mesh, glm::vec3(std::cos(angle) * rOff, 0.0f, std::sin(angle) * rOff),
                               angle, stemH, 0.010f, glm::mix(0.05f, 0.12f, Hash01(seed + 7u)),
                               0.06f, 0, 0.0f, 0.90f, 1.0f, &tipPos, &tipDir);
        const float rad = glm::mix(0.044f, 0.060f, Hash01(seed + 11u));
        AppendWildflowerBlossom(mesh, tipPos, rad, angle + 0.4f, 0.94f + 0.12f * Hash01(seed + 13u));
    }
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

/// Espèce 3 : Laîche / roseaux / touffe retombante en fontaine (~24 tris : 8 longs brins arqués).
FoliageMeshData BuildGrassSpeciesSedge() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "GrassRing Sedge (24 tris)";
    for (int b = 0; b < 8; ++b) {
        const std::uint32_t seed    = static_cast<std::uint32_t>(b * 89 + 503);
        const float         angle   = kTwoPi * static_cast<float>(b) / 8.0f + 0.35f * (Hash01(seed + 1u) - 0.5f);
        const float         rOff    = 0.05f + 0.18f * Hash01(seed + 3u);
        const float         bladeH  = glm::mix(0.52f, 0.98f, Hash01(seed + 5u));
        const float         halfW   = glm::mix(0.020f, 0.029f, Hash01(seed + 7u));
        const float         lean    = glm::mix(0.48f, 0.82f, Hash01(seed + 11u));
        const float         droop   = 0.36f;
        const float         twist   = (Hash01(seed + 13u) - 0.5f) * 0.42f;
        const float         toneMul = 0.86f + 0.24f * Hash01(seed + 19u);

        AppendCurvedGrassBlade(mesh, glm::vec3(std::cos(angle) * rOff, 0.0f, std::sin(angle) * rOff),
                               angle, bladeH, halfW, lean, droop, 1, twist, toneMul, 1.0f);
    }
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

/// LOD1 : 3 brins arqués plus fournis (1 segment quad + pointe = 9 tris/touffe, tapis continu).
FoliageMeshData BuildGrassRingMeshLod1() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "GrassRing LOD1 (9 tris)";
    for (int b = 0; b < 3; ++b) {
        const std::uint32_t seed    = static_cast<std::uint32_t>(b * 97 + 701);
        const float         angle   = kTwoPi * static_cast<float>(b) / 3.0f + 0.40f * (Hash01(seed + 1u) - 0.5f);
        const float         rOff    = 0.12f + 0.32f * Hash01(seed + 3u);
        const float         bladeH  = glm::mix(0.36f, 0.64f, Hash01(seed + 5u));
        const float         halfW   = glm::mix(0.058f, 0.080f, Hash01(seed + 7u));
        const float         lean    = glm::mix(0.34f, 0.50f, Hash01(seed + 11u));
        const float         toneMul = 0.90f + 0.20f * Hash01(seed + 13u);

        AppendCurvedGrassBlade(mesh, glm::vec3(std::cos(angle) * rOff, 0.0f, std::sin(angle) * rOff),
                               angle, bladeH, halfW, lean, 0.28f, 1, 0.0f, toneMul, 1.0f);
    }
    ComputeMeshBoundsAndHeight(mesh);
    return mesh;
}

// -----------------------------------------------------------------------------
// Chargeur .mtl + .obj minimaliste (zéro dépendance externe)
// -----------------------------------------------------------------------------
struct ObjMaterialInfo {
    glm::vec3 diffuseLinear{0.78f, 0.78f, 0.78f};
    bool      isFoliage = false;
    bool      explicitClass = false;
};

std::unordered_map<std::string, ObjMaterialInfo> ParseMtlFile(const std::filesystem::path& mtlPath) {
    std::unordered_map<std::string, ObjMaterialInfo> mats;
    std::ifstream in(mtlPath);
    if (!in) return mats;

    std::string currentName;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string        tag;
        if (!(iss >> tag)) continue;
        if (tag == "newmtl") {
            iss >> currentName;
            ObjMaterialInfo info;
            const std::string lower = ToLowerAscii(currentName);
            if (ContainsAny(lower, {"leaf", "leaves", "foliage", "canopy", "needle", "frond", "grass", "bush", "herb"})) {
                info.isFoliage     = true;
                info.explicitClass = true;
            } else if (ContainsAny(lower, {"bark", "trunk", "wood", "branch", "stem", "rock", "stone"})) {
                info.isFoliage     = false;
                info.explicitClass = true;
            }
            mats[currentName] = info;
        } else if (tag == "Kd" && !currentName.empty()) {
            float r = 0.8f, g = 0.8f, b = 0.8f;
            if (iss >> r >> g >> b) {
                ObjMaterialInfo& info = mats[currentName];
                info.diffuseLinear    = {SrgbToLinear(r), SrgbToLinear(g), SrgbToLinear(b)};
                if (!info.explicitClass && g > r * 1.06f && g > b * 1.06f) {
                    info.isFoliage = true;
                }
            }
        }
    }
    return mats;
}

bool ParseObjIndexToken(const std::string& token, std::size_t posCount, std::size_t uvCount, std::size_t nrmCount,
                        int& outPos, int& outUv, int& outNrm) {
    outPos = outUv = outNrm = -1;
    std::size_t firstSlash  = token.find('/');
    auto        ResolveIdx  = [](const std::string& s, std::size_t count) -> int {
        if (s.empty()) return -1;
        const int raw = std::stoi(s);
        if (raw > 0) return (static_cast<std::size_t>(raw - 1) < count) ? (raw - 1) : -1;
        if (raw < 0) {
            const int resolved = static_cast<int>(count) + raw;
            return (resolved >= 0 && static_cast<std::size_t>(resolved) < count) ? resolved : -1;
        }
        return -1;
    };

    if (firstSlash == std::string::npos) {
        outPos = ResolveIdx(token, posCount);
        return outPos >= 0;
    }
    outPos = ResolveIdx(token.substr(0, firstSlash), posCount);
    const std::size_t secondSlash = token.find('/', firstSlash + 1);
    if (secondSlash == std::string::npos) {
        outUv = ResolveIdx(token.substr(firstSlash + 1), uvCount);
    } else {
        outUv  = ResolveIdx(token.substr(firstSlash + 1, secondSlash - firstSlash - 1), uvCount);
        outNrm = ResolveIdx(token.substr(secondSlash + 1), nrmCount);
    }
    return outPos >= 0;
}

/// Charge une texture TGA non compressée (24 ou 32 bits BGR/BGRA) pour TEX_FoliageAlbedoAtlas.
bool LoadUncompressedTga(const std::filesystem::path& path, int& outW, int& outH,
                         std::vector<std::uint8_t>& outRgba) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::uint8_t hdr[18]{};
    f.read(reinterpret_cast<char*>(hdr), 18);
    if (!f || hdr[2] != 2) return false;  // uniquement TrueColor non compressé

    const int idLen = hdr[0];
    const int w     = static_cast<int>(hdr[12]) | (static_cast<int>(hdr[13]) << 8);
    const int h     = static_cast<int>(hdr[14]) | (static_cast<int>(hdr[15]) << 8);
    const int bpp   = hdr[16];
    const bool topOrigin = (hdr[17] & 0x20) != 0;
    if (w <= 0 || h <= 0 || w > 4096 || h > 4096 || (bpp != 24 && bpp != 32)) return false;

    if (idLen > 0) f.seekg(idLen, std::ios::cur);
    const std::size_t pxBytes = static_cast<std::size_t>(bpp / 8);
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * pxBytes);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!f) return false;

    outW = w;
    outH = h;
    outRgba.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u);
    for (int y = 0; y < h; ++y) {
        const int srcY = topOrigin ? (h - 1 - y) : y;
        for (int x = 0; x < w; ++x) {
            const std::size_t si = (static_cast<std::size_t>(srcY) * static_cast<std::size_t>(w) +
                                    static_cast<std::size_t>(x)) * pxBytes;
            const std::size_t di = (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                                    static_cast<std::size_t>(x)) * 4u;
            outRgba[di + 0] = raw[si + 2];
            outRgba[di + 1] = raw[si + 1];
            outRgba[di + 2] = raw[si + 0];
            outRgba[di + 3] = (bpp == 32) ? raw[si + 3] : 255u;
        }
    }
    return true;
}

const char* ObjFileName(FoliageArchetype archetype) noexcept {
    switch (archetype) {
        case FoliageArchetype::Grass: return "grass.obj";
        case FoliageArchetype::Shrub: return "shrub.obj";
        case FoliageArchetype::Tree:  return "tree.obj";
        case FoliageArchetype::Rock:  return "rock.obj";
        case FoliageArchetype::Count: break;
    }
    return "grass.obj";
}

const char* ObjLod1FileName(FoliageArchetype archetype) noexcept {
    switch (archetype) {
        case FoliageArchetype::Grass: return "grass_lod1.obj";
        case FoliageArchetype::Shrub: return "shrub_lod1.obj";
        case FoliageArchetype::Tree:  return "tree_lod1.obj";
        case FoliageArchetype::Rock:  return "rock_lod1.obj";
        case FoliageArchetype::Count: break;
    }
    return "grass_lod1.obj";
}

/// Proxy d'ombre 100 % opaque pour les conifères en CSM C1-C2 (zéro alpha-test, Early-Z plein).
FoliageMeshData BuildConiferShadowProxyMesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Conifer Shadow Proxy (Opaque)";
    mesh.meshHeight  = 18.0f;

    // Tronc 4 faces (y = -0.5..3.2 m)
    AppendTaperedTube(mesh, {{0.0f, -0.5f, 0.0f}, {0.0f, 3.2f, 0.0f}}, {0.48f, 0.28f}, 4,
                      {0.3f, 0.2f, 0.12f}, 0.0f, 18.0f, 0.35f);

    // Double cône 5 faces étagé (2.0..12.2 m puis 7.8..18.0 m)
    auto addConeTier = [&](float yBase, float yTop, float radius, int sides) {
        const std::uint32_t apexIdx = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back({{0.0f, yTop, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.5f, 1.0f},
                                 {0.2f, 0.4f, 0.2f, std::pow(yTop / 18.0f, 1.3f)}, {1.0f, 1.0f}});
        const std::uint32_t ringStart = static_cast<std::uint32_t>(mesh.vertices.size());
        for (int s = 0; s < sides; ++s) {
            const float a = kTwoPi * static_cast<float>(s) / static_cast<float>(sides);
            const glm::vec3 p(std::cos(a) * radius, yBase, std::sin(a) * radius);
            const glm::vec3 n = glm::normalize(glm::vec3(std::cos(a), 0.45f, std::sin(a)));
            mesh.vertices.push_back({p, n, {0.5f, 0.0f},
                                     {0.2f, 0.4f, 0.2f, std::pow(yBase / 18.0f, 1.3f)}, {1.0f, 0.7f}});
        }
        for (int s = 0; s < sides; ++s) {
            const std::uint32_t sn = static_cast<std::uint32_t>((s + 1) % sides);
            PushTriangle(mesh, apexIdx, ringStart + sn, ringStart + static_cast<std::uint32_t>(s));
        }
    };
    addConeTier(2.0f, 12.2f, 4.1f, 5);
    addConeTier(7.8f, 18.0f, 2.7f, 5);
    return mesh;
}

/// Proxy d'ombre 100 % opaque pour les feuillus en CSM C1-C2 (zéro alpha-test, Early-Z plein).
FoliageMeshData BuildBroadShadowProxyMesh() {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Broadleaf Shadow Proxy (Opaque)";
    mesh.meshHeight  = 15.0f;

    // Tronc 4 faces (y = -0.5..7.4 m)
    AppendTaperedTube(mesh, {{0.0f, -0.5f, 0.0f}, {0.0f, 7.4f, 0.0f}}, {0.58f, 0.22f}, 4,
                      {0.3f, 0.2f, 0.12f}, 0.0f, 15.0f, 0.35f);

    // Houppier unique icosaèdre non subdivisé (20 triangles opaques)
    AppendOrganicIcoLobe(mesh, {0.0f, 10.6f, 0.0f}, {4.5f, 4.2f, 4.5f}, 0, 17u, 0.08f, false,
                         {0.2f, 0.4f, 0.2f}, 1.0f, 15.0f, 0.30f, 0.85f);
    return mesh;
}

/// Enveloppe convexe 8 sommets (fan de 6 triangles) pour les imposteurs détourés LOD2.
/// L'indice de sommet k ∈ [0..7] est stocké dans position.z ; le shader lit uImpostorHulls[variant*8+k].
FoliageMeshData BuildImpostorCutoutFan(float defaultHalfW, float defaultHeight) {
    FoliageMeshData mesh;
    mesh.sourceLabel = "Octahedral Cutout Fan (LOD2, 6 tris)";
    mesh.meshHeight  = defaultHeight;
    const glm::vec3 n(0.0f, 0.45f, 0.893f);
    // Octogone par défaut en [0, 1]^2 (utilisé en fallback si meta absent)
    static constexpr std::array<glm::vec2, 8> kFallbackOct = {{
        {0.25f, 0.0f}, {0.75f, 0.0f}, {1.0f, 0.25f}, {1.0f, 0.75f},
        {0.75f, 1.0f}, {0.25f, 1.0f}, {0.0f, 0.75f}, {0.0f, 0.25f},
    }};
    mesh.vertices.reserve(8);
    for (int k = 0; k < 8; ++k) {
        const glm::vec2 uv = kFallbackOct[static_cast<std::size_t>(k)];
        const glm::vec3 p((uv.x * 2.0f - 1.0f) * defaultHalfW, uv.y * defaultHeight, static_cast<float>(k));
        mesh.vertices.push_back({p, n, uv, {1.0f, 1.0f, 1.0f, 0.0f}, {1.0f, 0.72f + 0.28f * uv.y}});
    }
    mesh.indices = {
        0u, 1u, 2u,
        0u, 2u, 3u,
        0u, 3u, 4u,
        0u, 4u, 5u,
        0u, 5u, 6u,
        0u, 6u, 7u,
    };
    return mesh;
}

bool LoadImpostorMeta(const std::filesystem::path& metaPath, int& outGridSize,
                      std::array<glm::vec4, 4>& outBounds, std::array<glm::vec2, 32>& outHulls) {
    // Valeurs de repli sûres (octogone englobant)
    outGridSize = 8;
    for (std::size_t v = 0; v < 4; ++v) {
        outBounds[v] = glm::vec4(4.5f, 5.4f, 5.2f, 0.0f);
        static constexpr std::array<glm::vec2, 8> kFallbackOct = {{
            {0.25f, 0.0f}, {0.75f, 0.0f}, {1.0f, 0.25f}, {1.0f, 0.75f},
            {0.75f, 1.0f}, {0.25f, 1.0f}, {0.0f, 0.75f}, {0.0f, 0.25f},
        }};
        for (std::size_t k = 0; k < 8; ++k) outHulls[v * 8 + k] = kFallbackOct[k];
    }

    std::ifstream in(metaPath);
    if (!in) return false;

    int grid = 0;
    if (!(in >> grid) || grid < 2 || grid > 32) return false;

    std::array<glm::vec4, 4>  bounds{};
    std::array<glm::vec2, 32> hulls{};
    for (std::size_t v = 0; v < 4; ++v) {
        float hw = 0.0f, hh = 0.0f, cy = 0.0f;
        if (!(in >> hw >> hh >> cy)) return false;
        bounds[v] = glm::vec4(hw, hh, cy, 0.0f);
        for (std::size_t k = 0; k < 8; ++k) {
            float u = 0.0f, tv = 0.0f;
            if (!(in >> u >> tv)) return false;
            hulls[v * 8 + k] = glm::vec2(std::clamp(u, 0.0f, 1.0f), std::clamp(tv, 0.0f, 1.0f));
        }
    }

    outGridSize = grid;
    outBounds   = bounds;
    outHulls    = hulls;
    return true;
}

float LinearToSrgb01(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

std::uint8_t LinearToByte(float c, bool isSrgb) noexcept {
    const float enc = isSrgb ? LinearToSrgb01(c) : std::clamp(c, 0.0f, 1.0f);
    return static_cast<std::uint8_t>(std::clamp(static_cast<int>(std::lround(enc * 255.0f)), 0, 255));
}

/// Génère et upload la chaîne de mipmaps avec pondération RGB par alpha (évite le noircissement
/// des bords de feuilles) et préservation de la couverture alpha par tuile (évite le dégonflement
/// du feuillage à distance avant la transition vers l'imposteur).
void UploadRgbaWithAlphaCoverageMipmaps(gpu::Texture2D& tex, const std::vector<std::uint8_t>& rgba,
                                        int width, int height, float alphaCutoff, int tileDivisions,
                                        bool isSrgb) {
    tex.Upload(rgba.data(), GL_RGBA, GL_UNSIGNED_BYTE, 0);
    const GLsizei levels = gpu::MipLevelCount(width, height);
    if (levels <= 1 || width <= 0 || height <= 0) return;

    std::array<float, 256> toLin{};
    for (int i = 0; i < 256; ++i) {
        const float v = static_cast<float>(i) * (1.0f / 255.0f);
        toLin[static_cast<std::size_t>(i)] =
            isSrgb ? ((v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f)) : v;
    }

    const std::size_t count0 = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    std::vector<float> curR(count0), curG(count0), curB(count0), curA(count0);
    for (std::size_t i = 0; i < count0; ++i) {
        curR[i] = toLin[rgba[i * 4u + 0u]];
        curG[i] = toLin[rgba[i * 4u + 1u]];
        curB[i] = toLin[rgba[i * 4u + 2u]];
        curA[i] = static_cast<float>(rgba[i * 4u + 3u]) * (1.0f / 255.0f);
    }

    const int tileDiv = std::max(tileDivisions, 1);
    const int numTiles = tileDiv * tileDiv;
    std::vector<float> refCov(static_cast<std::size_t>(numTiles), 0.0f);
    std::vector<bool>  tileHasAlpha(static_cast<std::size_t>(numTiles), false);
    if (width >= tileDiv * 4 && height >= tileDiv * 4) {
        for (int ty = 0; ty < tileDiv; ++ty) {
            const int y0 = (ty * height) / tileDiv;
            const int y1 = ((ty + 1) * height) / tileDiv;
            for (int tx = 0; tx < tileDiv; ++tx) {
                const int x0 = (tx * width) / tileDiv;
                const int x1 = ((tx + 1) * width) / tileDiv;
                std::size_t passCount = 0;
                std::size_t total     = 0;
                for (int y = y0; y < y1; ++y) {
                    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
                    for (int x = x0; x < x1; ++x) {
                        if (curA[row + static_cast<std::size_t>(x)] >= alphaCutoff) ++passCount;
                        ++total;
                    }
                }
                const std::size_t tIdx = static_cast<std::size_t>(ty * tileDiv + tx);
                if (total > 0 && passCount > 0 && passCount < total) {
                    refCov[tIdx]       = static_cast<float>(passCount) / static_cast<float>(total);
                    tileHasAlpha[tIdx] = true;
                }
            }
        }
    }

    std::vector<float>        nextR, nextG, nextB, nextA;
    std::vector<std::uint8_t> mipBytes;
    int curW = width;
    int curH = height;

    for (GLint level = 1; level < levels; ++level) {
        const int nextW = std::max(curW >> 1, 1);
        const int nextH = std::max(curH >> 1, 1);
        const std::size_t nextCount = static_cast<std::size_t>(nextW) * static_cast<std::size_t>(nextH);
        nextR.resize(nextCount);
        nextG.resize(nextCount);
        nextB.resize(nextCount);
        nextA.resize(nextCount);

        for (int y = 0; y < nextH; ++y) {
            const int sy0 = std::min(y * 2, curH - 1);
            const int sy1 = std::min(y * 2 + 1, curH - 1);
            for (int x = 0; x < nextW; ++x) {
                const int sx0 = std::min(x * 2, curW - 1);
                const int sx1 = std::min(x * 2 + 1, curW - 1);
                const std::size_t i00 = static_cast<std::size_t>(sy0) * curW + sx0;
                const std::size_t i10 = static_cast<std::size_t>(sy0) * curW + sx1;
                const std::size_t i01 = static_cast<std::size_t>(sy1) * curW + sx0;
                const std::size_t i11 = static_cast<std::size_t>(sy1) * curW + sx1;

                const float a00 = curA[i00], a10 = curA[i10], a01 = curA[i01], a11 = curA[i11];
                const float wSum = a00 + a10 + a01 + a11;
                const std::size_t dst = static_cast<std::size_t>(y) * nextW + x;
                nextA[dst] = 0.25f * wSum;
                if (wSum > 1e-4f) {
                    const float invW = 1.0f / wSum;
                    nextR[dst] = (curR[i00] * a00 + curR[i10] * a10 + curR[i01] * a01 + curR[i11] * a11) * invW;
                    nextG[dst] = (curG[i00] * a00 + curG[i10] * a10 + curG[i01] * a01 + curG[i11] * a11) * invW;
                    nextB[dst] = (curB[i00] * a00 + curB[i10] * a10 + curB[i01] * a01 + curB[i11] * a11) * invW;
                } else {
                    nextR[dst] = 0.25f * (curR[i00] + curR[i10] + curR[i01] + curR[i11]);
                    nextG[dst] = 0.25f * (curG[i00] + curG[i10] + curG[i01] + curG[i11]);
                    nextB[dst] = 0.25f * (curB[i00] + curB[i10] + curB[i01] + curB[i11]);
                }
            }
        }

        if (nextW >= tileDiv * 4 && nextH >= tileDiv * 4) {
            for (int ty = 0; ty < tileDiv; ++ty) {
                const int y0 = (ty * nextH) / tileDiv;
                const int y1 = ((ty + 1) * nextH) / tileDiv;
                for (int tx = 0; tx < tileDiv; ++tx) {
                    const std::size_t tIdx = static_cast<std::size_t>(ty * tileDiv + tx);
                    if (!tileHasAlpha[tIdx]) continue;
                    const int x0 = (tx * nextW) / tileDiv;
                    const int x1 = ((tx + 1) * nextW) / tileDiv;
                    const std::size_t total = static_cast<std::size_t>(std::max(x1 - x0, 0)) *
                                              static_cast<std::size_t>(std::max(y1 - y0, 0));
                    if (total == 0) continue;

                    const float target = refCov[tIdx];
                    float lo = 0.5f, hi = 4.0f;
                    for (int it = 0; it < 10; ++it) {
                        const float mid = 0.5f * (lo + hi);
                        std::size_t pass = 0;
                        for (int y = y0; y < y1; ++y) {
                            const std::size_t row = static_cast<std::size_t>(y) * nextW;
                            for (int x = x0; x < x1; ++x) {
                                if (std::min(1.0f, nextA[row + static_cast<std::size_t>(x)] * mid) >= alphaCutoff) {
                                    ++pass;
                                }
                            }
                        }
                        const float cov = static_cast<float>(pass) / static_cast<float>(total);
                        if (cov < target) lo = mid;
                        else              hi = mid;
                    }
                    const float scale = 0.5f * (lo + hi);
                    for (int y = y0; y < y1; ++y) {
                        const std::size_t row = static_cast<std::size_t>(y) * nextW;
                        for (int x = x0; x < x1; ++x) {
                            float& a = nextA[row + static_cast<std::size_t>(x)];
                            a = std::min(1.0f, a * scale);
                        }
                    }
                }
            }
        }

        mipBytes.resize(nextCount * 4u);
        for (std::size_t i = 0; i < nextCount; ++i) {
            mipBytes[i * 4u + 0u] = LinearToByte(nextR[i], isSrgb);
            mipBytes[i * 4u + 1u] = LinearToByte(nextG[i], isSrgb);
            mipBytes[i * 4u + 2u] = LinearToByte(nextB[i], isSrgb);
            mipBytes[i * 4u + 3u] = static_cast<std::uint8_t>(
                std::clamp(static_cast<int>(std::lround(nextA[i] * 255.0f)), 0, 255));
        }
        tex.Upload(mipBytes.data(), GL_RGBA, GL_UNSIGNED_BYTE, level);

        curR.swap(nextR);
        curG.swap(nextG);
        curB.swap(nextB);
        curA.swap(nextA);
        curW = nextW;
        curH = nextH;
    }
}

void BuildProceduralTreeImpostorAtlas(int& outW, int& outH, std::vector<std::uint8_t>& outRgba) {
    // Repli procédural 256×64 (4 variantes de silhouette d'arbre : conifère, feuillu, jungle, marais)
    constexpr int kCell = 64;
    outW = kCell * 4;
    outH = kCell;
    outRgba.assign(static_cast<std::size_t>(outW) * static_cast<std::size_t>(outH) * 4u, 0u);
    const std::array<glm::vec3, 4> kLeafCols = {{
        {0.18f, 0.36f, 0.16f}, {0.26f, 0.44f, 0.15f}, {0.16f, 0.46f, 0.16f}, {0.30f, 0.40f, 0.17f}
    }};
    for (int v = 0; v < 4; ++v) {
        const glm::vec3 col = kLeafCols[static_cast<std::size_t>(v)];
        for (int y = 0; y < kCell; ++y) {
            const float fy = static_cast<float>(y) / static_cast<float>(kCell - 1);
            for (int x = 0; x < kCell; ++x) {
                const float fx = (static_cast<float>(x) / static_cast<float>(kCell - 1)) * 2.0f - 1.0f;
                const bool  isTrunk = (fy < 0.36f && std::abs(fx) < 0.08f);
                const float crownR  = (v == 0) ? (0.42f * (1.0f - std::max(0.0f, (fy - 0.22f) / 0.78f)))
                                               : (0.40f * std::sqrt(std::max(0.0f, 1.0f - std::pow((fy - 0.62f) / 0.38f, 2.0f))));
                const bool  inCrown = (fy > 0.22f && std::abs(fx) < crownR);
                if (!isTrunk && !inCrown) continue;
                const std::size_t di = (static_cast<std::size_t>(y) * static_cast<std::size_t>(outW) +
                                        static_cast<std::size_t>(v * kCell + x)) * 4u;
                const float shade = 0.75f + 0.35f * fy;
                if (inCrown) {
                    outRgba[di + 0] = static_cast<std::uint8_t>(std::clamp(col.r * shade * 255.0f, 0.0f, 255.0f));
                    outRgba[di + 1] = static_cast<std::uint8_t>(std::clamp(col.g * shade * 255.0f, 0.0f, 255.0f));
                    outRgba[di + 2] = static_cast<std::uint8_t>(std::clamp(col.b * shade * 255.0f, 0.0f, 255.0f));
                } else {
                    outRgba[di + 0] = 68u;
                    outRgba[di + 1] = 48u;
                    outRgba[di + 2] = 32u;
                }
                outRgba[di + 3] = 255u;
            }
        }
    }
}

}  // namespace

FoliageMeshData BuildProceduralFoliageMesh(FoliageArchetype archetype) {
    switch (archetype) {
        case FoliageArchetype::Grass: return BuildGrassMesh();
        case FoliageArchetype::Shrub: return BuildShrubMesh();
        case FoliageArchetype::Tree:  return BuildTreeMesh();
        case FoliageArchetype::Rock:  return BuildRockMesh();
        case FoliageArchetype::Count: break;
    }
    return BuildGrassMesh();
}

FoliageMeshData BuildProceduralFoliageMeshLod1(FoliageArchetype archetype) {
    switch (archetype) {
        case FoliageArchetype::Grass: return BuildGrassLod1Mesh();
        case FoliageArchetype::Shrub: return BuildShrubLod1Mesh();
        case FoliageArchetype::Tree:  return BuildTreeLod1Mesh();
        case FoliageArchetype::Rock:  return BuildRockLod1Mesh();
        case FoliageArchetype::Count: break;
    }
    return BuildGrassLod1Mesh();
}

bool LoadWavefrontObjFoliage(const std::filesystem::path& objPath, FoliageArchetype archetype,
                             FoliageMeshData& outMesh, std::string* outError) {
    std::ifstream in(objPath);
    if (!in) {
        if (outError) *outError = "Impossible d'ouvrir " + objPath.string();
        return false;
    }

    std::vector<glm::vec3> positions;
    std::vector<glm::vec2> uvs;
    std::vector<glm::vec3> normals;
    std::unordered_map<std::string, ObjMaterialInfo> materials;
    std::string activeMaterial;

    FoliageMeshData mesh;
    mesh.fromAsset   = true;
    mesh.sourceLabel = "OBJ: " + objPath.filename().string();

    struct Corner {
        int p = -1;
        int t = -1;
        int n = -1;
    };

    struct ObjVertKey {
        int           p     = -1;
        int           t     = -1;
        int           n     = -1;
        std::uint32_t matId = 0u;
        bool operator==(const ObjVertKey& o) const {
            return p == o.p && t == o.t && n == o.n && matId == o.matId;
        }
    };
    struct ObjVertKeyHash {
        std::size_t operator()(const ObjVertKey& k) const {
            std::size_t h = static_cast<std::size_t>(static_cast<std::uint32_t>(k.p)) * 0x9e3779b1u;
            h ^= static_cast<std::size_t>(static_cast<std::uint32_t>(k.t)) * 0x85ebca77u;
            h ^= static_cast<std::size_t>(static_cast<std::uint32_t>(k.n)) * 0xc2b2ae3du;
            h ^= static_cast<std::size_t>(k.matId) * 0x27d4eb2fu;
            h ^= h >> 16;
            return h;
        }
    };
    std::unordered_map<ObjVertKey, std::uint32_t, ObjVertKeyHash> vertCache;
    std::unordered_map<std::string, std::uint32_t>                matIds;
    std::uint32_t                                                 activeMatId = 0u;

    float       minY      = std::numeric_limits<float>::max();
    float       maxY      = std::numeric_limits<float>::lowest();
    float       maxHorizR = 0.5f;
    std::string line;

    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string        tag;
        if (!(iss >> tag)) continue;
        if (tag == "#") continue;

        if (tag == "v") {
            glm::vec3 p(0.0f);
            if (iss >> p.x >> p.y >> p.z) {
                minY      = std::min(minY, p.y);
                maxY      = std::max(maxY, p.y);
                maxHorizR = std::max(maxHorizR, std::hypot(p.x, p.z));
                positions.push_back(p);
            }
        } else if (tag == "vt") {
            glm::vec2 uv(0.0f);
            if (iss >> uv.x >> uv.y) uvs.push_back(uv);
        } else if (tag == "vn") {
            glm::vec3 n(0.0f, 1.0f, 0.0f);
            if (iss >> n.x >> n.y >> n.z) {
                normals.push_back(glm::dot(n, n) > 1e-8f ? glm::normalize(n) : glm::vec3(0.0f, 1.0f, 0.0f));
            }
        } else if (tag == "mtllib") {
            std::string mtlRel;
            std::getline(iss >> std::ws, mtlRel);
            if (!mtlRel.empty()) {
                auto loaded = ParseMtlFile(objPath.parent_path() / mtlRel);
                materials.insert(loaded.begin(), loaded.end());
            }
        } else if (tag == "usemtl") {
            iss >> activeMaterial;
            auto [it, inserted] = matIds.try_emplace(activeMaterial, static_cast<std::uint32_t>(matIds.size() + 1u));
            activeMatId         = it->second;
        } else if (tag == "f") {
            std::vector<Corner> poly;
            std::string         tok;
            while (iss >> tok) {
                Corner c{};
                if (ParseObjIndexToken(tok, positions.size(), uvs.size(), normals.size(), c.p, c.t, c.n)) {
                    poly.push_back(c);
                }
            }
            if (poly.size() < 3) continue;

            ObjMaterialInfo matInfo{};
            matInfo.isFoliage = (archetype == FoliageArchetype::Grass || archetype == FoliageArchetype::Shrub);
            if (auto it = materials.find(activeMaterial); it != materials.end()) {
                matInfo = it->second;
            } else if (!activeMaterial.empty()) {
                const std::string lower = ToLowerAscii(activeMaterial);
                if (ContainsAny(lower, {"leaf", "leaves", "foliage", "canopy", "needle", "frond", "grass", "bush"})) {
                    matInfo.isFoliage     = true;
                    matInfo.explicitClass = true;
                } else if (ContainsAny(lower, {"bark", "trunk", "wood", "branch", "stem", "rock", "stone"})) {
                    matInfo.isFoliage     = false;
                    matInfo.explicitClass = true;
                }
            }

            const float safeSpanY = std::max(maxY - minY, 0.25f);
            for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                const Corner tri[3] = {poly[0], poly[k], poly[k + 1]};
                const glm::vec3& a = positions[static_cast<std::size_t>(tri[0].p)];
                const glm::vec3& b = positions[static_cast<std::size_t>(tri[1].p)];
                const glm::vec3& c = positions[static_cast<std::size_t>(tri[2].p)];
                glm::vec3 faceN = glm::cross(b - a, c - a);
                faceN = glm::dot(faceN, faceN) > 1e-10f ? glm::normalize(faceN) : glm::vec3(0.0f, 1.0f, 0.0f);

                std::uint32_t triIdx[3] = {0u, 0u, 0u};
                for (int ci = 0; ci < 3; ++ci) {
                    if (tri[ci].n >= 0) {
                        const ObjVertKey key{tri[ci].p, tri[ci].t, tri[ci].n, activeMatId};
                        if (auto it = vertCache.find(key); it != vertCache.end()) {
                            triIdx[ci] = it->second;
                            continue;
                        }
                    }

                    const glm::vec3 pos   = positions[static_cast<std::size_t>(tri[ci].p)];
                    const float     h01   = std::clamp((pos.y - minY) / safeSpanY, 0.0f, 1.0f);
                    const float     r01   = std::clamp(std::hypot(pos.x, pos.z) / maxHorizR, 0.0f, 1.0f);
                    const bool      isLeaf = (archetype == FoliageArchetype::Rock)
                                                 ? false
                                                 : (matInfo.explicitClass
                                                        ? matInfo.isFoliage
                                                        : (matInfo.isFoliage ||
                                                           (archetype == FoliageArchetype::Tree && h01 > 0.42f)));
                    float windW = 0.0f;
                    if (archetype == FoliageArchetype::Grass || archetype == FoliageArchetype::Shrub) {
                        windW = std::pow(h01, 1.45f);
                    } else if (archetype == FoliageArchetype::Tree) {
                        // Tronc et départ des branches (r01=0) partagent exactement le même windW
                        windW = std::pow(h01, 1.5f) * (isLeaf ? (0.72f + 0.28f * r01) : 0.72f);
                    }

                    float ao = std::clamp(0.58f + 0.42f * h01, 0.40f, 1.0f);
                    if (archetype == FoliageArchetype::Tree || archetype == FoliageArchetype::Shrub) {
                        if (isLeaf) {
                            ao = std::clamp(0.32f + 0.36f * h01 + 0.34f * r01, 0.30f, 1.0f);
                        } else if (archetype == FoliageArchetype::Tree) {
                            ao = std::clamp(0.42f + 0.38f * h01, 0.35f, 0.85f);
                        }
                    }

                    FoliageMeshVertex v{};
                    v.position    = pos;
                    v.normal      = (tri[ci].n >= 0) ? normals[static_cast<std::size_t>(tri[ci].n)] : faceN;
                    v.uv          = (tri[ci].t >= 0) ? uvs[static_cast<std::size_t>(tri[ci].t)] : glm::vec2(0.5f, h01);
                    v.colorWind   = {matInfo.diffuseLinear, windW};
                    v.foliageMeta = {isLeaf ? 1.0f : 0.0f, ao};
                    const auto idx = static_cast<std::uint32_t>(mesh.vertices.size());
                    mesh.vertices.push_back(v);
                    if (tri[ci].n >= 0) {
                        vertCache.emplace(ObjVertKey{tri[ci].p, tri[ci].t, tri[ci].n, activeMatId}, idx);
                    }
                    triIdx[ci] = idx;
                }
                PushTriangle(mesh, triIdx[0], triIdx[1], triIdx[2]);
            }
        }
    }

    if (mesh.vertices.empty() || mesh.indices.empty()) {
        if (outError) *outError = "OBJ vide ou sans faces valides : " + objPath.string();
        return false;
    }

    // Recale la base exacte du modèle à Y = 0
    if (std::isfinite(minY)) {
        for (auto& v : mesh.vertices) v.position.y -= minY;
    }
    ComputeMeshBoundsAndHeight(mesh);
    outMesh = std::move(mesh);
    return true;
}

void FoliageMeshLibrary::Init(const std::filesystem::path& assetDir) {
    assetDir_ = assetDir;
    vao_.Create("gpass.foliageMeshVao");
    vao_.SetAttribute(0, 0, 3, GL_FLOAT, static_cast<GLuint>(offsetof(FoliageMeshVertex, position)));
    vao_.SetAttribute(1, 0, 3, GL_FLOAT, static_cast<GLuint>(offsetof(FoliageMeshVertex, normal)));
    vao_.SetAttribute(2, 0, 2, GL_FLOAT, static_cast<GLuint>(offsetof(FoliageMeshVertex, uv)));
    vao_.SetAttribute(3, 0, 4, GL_FLOAT, static_cast<GLuint>(offsetof(FoliageMeshVertex, colorWind)));
    vao_.SetAttribute(4, 0, 2, GL_FLOAT, static_cast<GLuint>(offsetof(FoliageMeshVertex, foliageMeta)));
    Reload();
}

bool FoliageMeshLibrary::Reload() {
    std::vector<FoliageMeshVertex> allVerts;
    std::vector<std::uint32_t>     allIndices;
    std::string                    summary;

    for (std::size_t a = 0; a < kFoliageArchetypeCount; ++a) {
        const auto arch = static_cast<FoliageArchetype>(a);
        FoliageMeshData data;
        std::string     err;
        const auto      candidate = assetDir_ / ObjFileName(arch);
        if (!assetDir_.empty() && std::filesystem::exists(candidate) &&
            LoadWavefrontObjFoliage(candidate, arch, data, &err)) {
            if (!summary.empty()) summary += " | ";
            summary += data.sourceLabel;
        } else {
            data = BuildProceduralFoliageMesh(arch);
            if (!err.empty()) {
                if (!summary.empty()) summary += " | ";
                summary += "Fallback (" + err + ")";
            }
        }

        FoliageMeshRange& range = ranges_[a];
        range.baseVertex        = static_cast<std::int32_t>(allVerts.size());
        range.firstIndex        = static_cast<std::uint32_t>(allIndices.size());
        range.vertexCount       = static_cast<std::uint32_t>(data.vertices.size());
        range.indexCount        = static_cast<std::uint32_t>(data.indices.size());
        range.meshHeight        = data.meshHeight;
        range.fromAsset         = data.fromAsset;
        range.sourceLabel       = std::move(data.sourceLabel);

        allVerts.insert(allVerts.end(), data.vertices.begin(), data.vertices.end());
        allIndices.insert(allIndices.end(), data.indices.begin(), data.indices.end());

        if (data.fromAsset) {
            FoliageMeshData lod1Data;
            std::string     lod1Err;
            const auto      lod1Path = assetDir_ / ObjLod1FileName(arch);
            if (!assetDir_.empty() && std::filesystem::exists(lod1Path) &&
                LoadWavefrontObjFoliage(lod1Path, arch, lod1Data, &lod1Err)) {
                FoliageMeshRange& rangeLod1 = rangesLod1_[a];
                rangeLod1.baseVertex        = static_cast<std::int32_t>(allVerts.size());
                rangeLod1.firstIndex        = static_cast<std::uint32_t>(allIndices.size());
                rangeLod1.vertexCount       = static_cast<std::uint32_t>(lod1Data.vertices.size());
                rangeLod1.indexCount        = static_cast<std::uint32_t>(lod1Data.indices.size());
                rangeLod1.meshHeight        = range.meshHeight;
                rangeLod1.fromAsset         = true;
                rangeLod1.sourceLabel       = std::move(lod1Data.sourceLabel);

                allVerts.insert(allVerts.end(), lod1Data.vertices.begin(), lod1Data.vertices.end());
                allIndices.insert(allIndices.end(), lod1Data.indices.begin(), lod1Data.indices.end());
            } else {
                rangesLod1_[a] = range;
            }
        } else {
            FoliageMeshData  lod1Data  = BuildProceduralFoliageMeshLod1(arch);
            FoliageMeshRange& rangeLod1 = rangesLod1_[a];
            rangeLod1.baseVertex        = static_cast<std::int32_t>(allVerts.size());
            rangeLod1.firstIndex        = static_cast<std::uint32_t>(allIndices.size());
            rangeLod1.vertexCount       = static_cast<std::uint32_t>(lod1Data.vertices.size());
            rangeLod1.indexCount        = static_cast<std::uint32_t>(lod1Data.indices.size());
            rangeLod1.meshHeight        = range.meshHeight;
            rangeLod1.fromAsset         = false;
            rangeLod1.sourceLabel       = std::move(lod1Data.sourceLabel);

            allVerts.insert(allVerts.end(), lod1Data.vertices.begin(), lod1Data.vertices.end());
            allIndices.insert(allIndices.end(), lod1Data.indices.begin(), lod1Data.indices.end());
        }

        // LOD2 imposteur détouré 8 sommets (6 tris) pour l'atlas hémi-octaédrique
        if (arch == FoliageArchetype::Tree) {
            float maxR = 2.8f;
            for (const auto& v : data.vertices) {
                maxR = std::max(maxR, std::max(std::abs(v.position.x), std::abs(v.position.z)));
            }
            FoliageMeshData   fan       = BuildImpostorCutoutFan(maxR, range.meshHeight);
            FoliageMeshRange& rangeLod2 = rangesLod2_[a];
            rangeLod2.baseVertex        = static_cast<std::int32_t>(allVerts.size());
            rangeLod2.firstIndex        = static_cast<std::uint32_t>(allIndices.size());
            rangeLod2.vertexCount       = static_cast<std::uint32_t>(fan.vertices.size());
            rangeLod2.indexCount        = static_cast<std::uint32_t>(fan.indices.size());
            rangeLod2.meshHeight        = range.meshHeight;
            rangeLod2.fromAsset         = true;
            rangeLod2.sourceLabel       = std::move(fan.sourceLabel);
            allVerts.insert(allVerts.end(), fan.vertices.begin(), fan.vertices.end());
            allIndices.insert(allIndices.end(), fan.indices.begin(), fan.indices.end());
        } else {
            rangesLod2_[a] = FoliageMeshRange{};
        }
    }

    // Meshes conifère multi-espèces (tree_conifer.obj / tree_conifer_lod1.obj) avec fallback sur Tree
    auto loadOptionalObj = [&](const char* filename, FoliageArchetype arch,
                               const FoliageMeshRange& fallback, FoliageMeshRange& dst) {
        FoliageMeshData optData;
        std::string     optErr;
        const auto      optPath = assetDir_ / filename;
        if (!assetDir_.empty() && std::filesystem::exists(optPath) &&
            LoadWavefrontObjFoliage(optPath, arch, optData, &optErr)) {
            dst.baseVertex  = static_cast<std::int32_t>(allVerts.size());
            dst.firstIndex  = static_cast<std::uint32_t>(allIndices.size());
            dst.vertexCount = static_cast<std::uint32_t>(optData.vertices.size());
            dst.indexCount  = static_cast<std::uint32_t>(optData.indices.size());
            dst.meshHeight  = optData.meshHeight;
            dst.fromAsset   = true;
            dst.sourceLabel = std::move(optData.sourceLabel);
            allVerts.insert(allVerts.end(), optData.vertices.begin(), optData.vertices.end());
            allIndices.insert(allIndices.end(), optData.indices.begin(), optData.indices.end());
        } else {
            dst = fallback;
        }
    };
    loadOptionalObj("tree_conifer.obj", FoliageArchetype::Tree,
                    ranges_[static_cast<std::size_t>(FoliageArchetype::Tree)], coniferLod0_);
    loadOptionalObj("tree_conifer_lod1.obj", FoliageArchetype::Tree,
                    rangesLod1_[static_cast<std::size_t>(FoliageArchetype::Tree)], coniferLod1_);

    // Meshes dédiés à l'anneau d'herbe dynamique Early-Z (zéro discard)
    auto appendCustom = [&](FoliageMeshData data, FoliageMeshRange& dst) {
        dst.baseVertex  = static_cast<std::int32_t>(allVerts.size());
        dst.firstIndex  = static_cast<std::uint32_t>(allIndices.size());
        dst.vertexCount = static_cast<std::uint32_t>(data.vertices.size());
        dst.indexCount  = static_cast<std::uint32_t>(data.indices.size());
        dst.meshHeight  = data.meshHeight;
        dst.fromAsset   = false;
        dst.sourceLabel = std::move(data.sourceLabel);
        allVerts.insert(allVerts.end(), data.vertices.begin(), data.vertices.end());
        allIndices.insert(allIndices.end(), data.indices.begin(), data.indices.end());
    };
    appendCustom(BuildConiferShadowProxyMesh(), coniferShadowProxy_);
    appendCustom(BuildBroadShadowProxyMesh(), broadShadowProxy_);
    appendCustom(BuildGrassSpeciesFescue(),     grassRingBuckets_[0]);
    appendCustom(BuildGrassSpeciesWildOat(),    grassRingBuckets_[1]);
    appendCustom(BuildGrassSpeciesWildflower(), grassRingBuckets_[2]);
    appendCustom(BuildGrassSpeciesSedge(),      grassRingBuckets_[3]);
    appendCustom(BuildGrassRingMeshLod1(),      grassRingBuckets_[4]);

    vbo_.CreateFrom(std::span<const FoliageMeshVertex>(allVerts), 0, "gpass.foliageMegaVbo");
    ibo_.CreateFrom(std::span<const std::uint32_t>(allIndices), 0, "gpass.foliageMegaIbo");
    vao_.SetVertexBuffer(0, vbo_, 0, static_cast<GLsizei>(sizeof(FoliageMeshVertex)));
    vao_.SetElementBuffer(ibo_);

    // Texture atlas optionnelle (assets/foliage/foliage_atlas.tga) uniquement si au moins un .obj est chargé
    bool anyFromAsset = false;
    for (const auto& r : ranges_) {
        if (r.fromAsset) {
            anyFromAsset = true;
            break;
        }
    }
    int                        tw = 1, th = 1;
    std::vector<std::uint8_t>  rgba{255, 255, 255, 255};
    hasCustomAtlas_ = false;
    const auto atlasPath = assetDir_ / "foliage_atlas.tga";
    if (anyFromAsset && !assetDir_.empty() && std::filesystem::exists(atlasPath) &&
        LoadUncompressedTga(atlasPath, tw, th, rgba)) {
        hasCustomAtlas_ = true;
    }

    gpu::Texture2D::Desc texDesc{};
    texDesc.width          = tw;
    texDesc.height         = th;
    texDesc.internalFormat = GL_SRGB8_ALPHA8;
    texDesc.levels         = hasCustomAtlas_ ? 0 : 1;
    texDesc.sampler        = hasCustomAtlas_ ? gpu::SamplerDesc::LinearMipmapped(4.0f) : gpu::SamplerDesc::Nearest();
    texDesc.debugName      = "gpass.foliageAlbedoAtlas";
    albedoAtlas_.Create(texDesc);
    if (hasCustomAtlas_) {
        UploadRgbaWithAlphaCoverageMipmaps(albedoAtlas_, rgba, tw, th, 0.42f, 4, true);
    } else {
        albedoAtlas_.Upload(rgba.data(), GL_RGBA, GL_UNSIGNED_BYTE);
    }

    // Atlas d'imposteurs d'arbres LOD2 (assets/foliage/tree_impostor.tga, 4 variantes côte à côte)
    int                       iw = 0, ih = 0;
    std::vector<std::uint8_t> impRgba;
    hasImpostorAtlas_ = false;
    const auto impPath = assetDir_ / "tree_impostor.tga";
    if (!assetDir_.empty() && std::filesystem::exists(impPath) &&
        LoadUncompressedTga(impPath, iw, ih, impRgba)) {
        hasImpostorAtlas_ = true;
    } else {
        BuildProceduralTreeImpostorAtlas(iw, ih, impRgba);
    }
    gpu::Texture2D::Desc impDesc{};
    impDesc.width          = iw;
    impDesc.height         = ih;
    impDesc.internalFormat = GL_SRGB8_ALPHA8;
    impDesc.levels         = 0;
    impDesc.sampler        = gpu::SamplerDesc::LinearMipmapped(4.0f);
    impDesc.sampler.wrapS  = GL_CLAMP_TO_EDGE;
    impDesc.sampler.wrapT  = GL_CLAMP_TO_EDGE;
    impDesc.debugName      = "gpass.treeImpostorAtlas";
    impostorAtlas_.Create(impDesc);
    UploadRgbaWithAlphaCoverageMipmaps(impostorAtlas_, impRgba, iw, ih, 0.42f, 2, true);

    // Métadonnées hémi-octaédriques + enveloppes convexes 8 sommets (tree_impostor_meta.txt)
    const bool hasMeta = !assetDir_.empty() &&
                         LoadImpostorMeta(assetDir_ / "tree_impostor_meta.txt",
                                          impostorGridSize_, impostorBounds_, impostorHulls_);

    // Atlas linéaire des normales locales 3D + AO des imposteurs (tree_impostor_normal.tga)
    int                       inw = 1, inh = 1;
    std::vector<std::uint8_t> impNrmRgba{128u, 255u, 128u, 220u};
    hasImpostorNormalAtlas_ = false;
    const auto impNrmPath   = assetDir_ / "tree_impostor_normal.tga";
    if (!assetDir_.empty() && std::filesystem::exists(impNrmPath) &&
        LoadUncompressedTga(impNrmPath, inw, inh, impNrmRgba)) {
        hasImpostorNormalAtlas_ = true;
    }
    gpu::Texture2D::Desc impNrmDesc{};
    impNrmDesc.width          = inw;
    impNrmDesc.height         = inh;
    impNrmDesc.internalFormat = GL_RGBA8;
    impNrmDesc.levels         = hasImpostorNormalAtlas_ ? 0 : 1;
    impNrmDesc.sampler        = hasImpostorNormalAtlas_ ? gpu::SamplerDesc::LinearMipmapped(4.0f)
                                                        : gpu::SamplerDesc::Nearest();
    impNrmDesc.sampler.wrapS  = GL_CLAMP_TO_EDGE;
    impNrmDesc.sampler.wrapT  = GL_CLAMP_TO_EDGE;
    impNrmDesc.debugName      = "gpass.treeImpostorNormalAtlas";
    impostorNormalAtlas_.Create(impNrmDesc);
    impostorNormalAtlas_.Upload(impNrmRgba.data(), GL_RGBA, GL_UNSIGNED_BYTE);
    if (hasImpostorNormalAtlas_) impostorNormalAtlas_.GenerateMipmaps();

    hasOctahedralImpostor_ = hasImpostorAtlas_ && hasImpostorNormalAtlas_ && hasMeta;

    statusMessage_ = summary.empty() ? "Meshes proceduraux actifs (deposez vos .obj dans assets/foliage/)" : summary;
    return true;
}

void FoliageMeshLibrary::Destroy() {
    impostorNormalAtlas_.Destroy();
    impostorAtlas_.Destroy();
    albedoAtlas_.Destroy();
    vao_.Destroy();
    ibo_.Destroy();
    vbo_.Destroy();
}

}  // namespace env::render

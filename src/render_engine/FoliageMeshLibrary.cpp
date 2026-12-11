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
        bc.normal      = {0.0f, -1.0f, 0.0f};
        bc.uv          = {0.5f, 0.0f};
        bc.colorWind   = {color * 0.62f, std::pow(std::clamp(yBase / maxHeightForWind, 0.0f, 1.0f), 1.4f) * 0.5f};
        bc.foliageMeta = {1.0f, 0.42f};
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
            const glm::vec3 n = glm::normalize(glm::vec3(dirOut.x * (0.25f + 0.45f * t), 0.85f,
                                                         dirOut.z * (0.25f + 0.45f * t)));

            const glm::vec3 col = glm::mix(glm::vec3(0.45f, 0.58f, 0.40f),
                                           glm::vec3(0.95f, 1.00f, 0.88f), t);
            const float wgt = std::pow(t, 1.65f);
            const float ao  = 0.55f + 0.45f * t;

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

    AppendScallopedCanopyTier(mesh, 2.75f, 6.40f, 2.90f, 6, 41u, leafTint * 0.94f, maxH);
    AppendScallopedCanopyTier(mesh, 5.40f, 9.95f, 2.00f, 6, 83u, leafTint * 1.02f, maxH);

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

    float       minY = std::numeric_limits<float>::max();
    float       maxY = std::numeric_limits<float>::lowest();
    std::string line;

    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string        tag;
        if (!(iss >> tag)) continue;
        if (tag == "#") continue;

        if (tag == "v") {
            glm::vec3 p(0.0f);
            if (iss >> p.x >> p.y >> p.z) {
                minY = std::min(minY, p.y);
                maxY = std::max(maxY, p.y);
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

                const std::uint32_t vBase = static_cast<std::uint32_t>(mesh.vertices.size());
                for (int ci = 0; ci < 3; ++ci) {
                    const glm::vec3 pos   = positions[static_cast<std::size_t>(tri[ci].p)];
                    const float     h01   = std::clamp((pos.y - minY) / safeSpanY, 0.0f, 1.0f);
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
                        windW = std::pow(h01, 1.5f) * (isLeaf ? 1.0f : 0.45f);
                    }

                    FoliageMeshVertex v{};
                    v.position    = pos;
                    v.normal      = (tri[ci].n >= 0) ? normals[static_cast<std::size_t>(tri[ci].n)] : faceN;
                    v.uv          = (tri[ci].t >= 0) ? uvs[static_cast<std::size_t>(tri[ci].t)] : glm::vec2(0.5f, h01);
                    v.colorWind   = {matInfo.diffuseLinear, windW};
                    v.foliageMeta = {isLeaf ? 1.0f : 0.0f, std::clamp(0.58f + 0.42f * h01, 0.4f, 1.0f)};
                    mesh.vertices.push_back(v);
                }
                PushTriangle(mesh, vBase + 0u, vBase + 1u, vBase + 2u);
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
            rangesLod1_[a] = range;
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
    }

    vbo_.CreateFrom(std::span<const FoliageMeshVertex>(allVerts), 0, "gpass.foliageMegaVbo");
    ibo_.CreateFrom(std::span<const std::uint32_t>(allIndices), 0, "gpass.foliageMegaIbo");
    vao_.SetVertexBuffer(0, vbo_, 0, static_cast<GLsizei>(sizeof(FoliageMeshVertex)));
    vao_.SetElementBuffer(ibo_);

    // Texture atlas optionnelle (assets/foliage/foliage_atlas.tga) ou repli blanc 1x1
    int                        tw = 1, th = 1;
    std::vector<std::uint8_t>  rgba{255, 255, 255, 255};
    hasCustomAtlas_ = false;
    const auto atlasPath = assetDir_ / "foliage_atlas.tga";
    if (!assetDir_.empty() && std::filesystem::exists(atlasPath) &&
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
    albedoAtlas_.Upload(rgba.data(), GL_RGBA, GL_UNSIGNED_BYTE);
    if (hasCustomAtlas_) albedoAtlas_.GenerateMipmaps();

    statusMessage_ = summary.empty() ? "Meshes proceduraux actifs (deposez vos .obj dans assets/foliage/)" : summary;
    return true;
}

void FoliageMeshLibrary::Destroy() {
    albedoAtlas_.Destroy();
    vao_.Destroy();
    ibo_.Destroy();
    vbo_.Destroy();
}

}  // namespace env::render

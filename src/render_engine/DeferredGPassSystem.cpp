// =============================================================================
//  src/render_engine/DeferredGPassSystem.cpp                        [DEV 2]
//  Stage : GBufferPass
//
//  Rôle : remplissage du G-Buffer du pipeline différé (ADR-004) à partir du
//  terrain et de la végétation de tous les chunks prêts (mock inclus). Ce système
//  possède le G-Buffer et le publie dans le blackboard (clés gbuffer.*).
//  La résolution de l'éclairage est faite par DeferredLightingSystem.
//
//  * Update : taille du G-Buffer (+ republication), liste des chunks visibles
//             (frustum vs AABB issue de heightRange) et niveau de détail par distance.
//  * Render : passe terrain (grilles LOD déplacées par heightNormalTex, jupes anti-fentes)
//             puis passe végétation (un glMultiDrawElementsIndirect par chunk).
//
//  Végétation : bibliothèque de meshes 3D (assets/foliage/*.obj ou repli procédural)
//  empaquetée dans un VAO/VBO/IBO unique. Une passe compute (foliage_indirect_patch.comp)
//  injecte {count, firstIndex, baseVertex} de nos meshes sur {instanceCount, baseInstance}
//  produits par Dev 1 (ou le mock) avant glMultiDrawElementsIndirect.
//
//  RÈGLE : ce fichier n'inclut jamais src/world_engine/ (vérifié au build).
// =============================================================================
#include <imgui.h>
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <entt/entt.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "contracts/GpuBindings.hpp"
#include "core/SystemRegistry.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/Framebuffer.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "render_engine/FoliageMeshLibrary.hpp"
#include "render_engine/LightingShared.hpp"
#include "render_engine/TerrainMaterialLibrary.hpp"

namespace env::render {
namespace {

constexpr std::string_view kProducer                  = "DeferredGPassSystem";
constexpr int              kLodCount                  = 4;
/// Marge verticale (m) ajoutée à l'AABB d'un chunk pour la végétation (grands arbres).
constexpr float            kFoliageHeightMargin       = 32.0f;
/// Capacités des 7 buckets globaux de végétation visible (tri GPU par instance).
/// 0=ConiferLOD0, 1=BroadLOD0, 2=ConiferLOD1, 3=BroadLOD1, 4=Shrub, 5=Rock, 6=TreeLOD2.
constexpr std::size_t      kFoliageBucketCount        = 7;
constexpr std::array<std::uint32_t, kFoliageBucketCount> kFoliageBucketCaps = {
    65536u, 65536u, 0u, 0u, 131072u, 65536u, 655360u
};
constexpr std::array<std::uint32_t, kFoliageBucketCount> kFoliageBucketBases = {
    0u, 65536u, 131072u, 131072u, 131072u, 262144u, 327680u
};
constexpr std::uint32_t    kFoliageVisibleTotalCap    = 983040u;
/// Capacités des 5 buckets d'herbe dynamique (0=Fétuque, 1=Avoine/épis, 2=Trèfle/fleurs, 3=Laîche/roseaux, 4=LOD1).
constexpr std::size_t                                          kGrassRingBucketCount = FoliageMeshLibrary::kGrassRingBucketCount;
constexpr std::array<std::uint32_t, kGrassRingBucketCount>     kGrassRingBucketCaps = {
    36864u, 18432u, 12288u, 14336u, 81920u
};
constexpr std::array<std::uint32_t, kGrassRingBucketCount>     kGrassRingBucketBases = {
    0u, 36864u, 55296u, 67584u, 81920u
};
constexpr std::uint32_t    kGrassRingTotalCap    = 163840u;
constexpr int              kGrassRingCellsLod0   = 416;  ///< 256 / 416 ≈ 0.615 m (touffes entremêlées)
constexpr int              kGrassRingCellsLod1   = 256;  ///< 256 / 256 = 1.0 m (moins d'overshading au loin)
constexpr float            kGrassRingLod0Radius  = 46.0f;
constexpr GLsizei          kTerrainHizWidth      = 512;
constexpr GLsizei          kTerrainHizHeight     = 256;
constexpr int              kTerrainHizLevels     = 8;
constexpr float            kHorizonExtent        = 32768.0f;
constexpr int              kHorizonSnapChunks    = 4;
constexpr int              kHorizonGridRes       = 256;
constexpr int              kHorizonSectors       = 16;

/// Miroir std140 de MaterialParamsBlock (shaders/render/material_params.glsl), UBO_MaterialParams.
struct MaterialParamsUbo {
    glm::vec4 snowLine{0.0f};          ///< x = premières neiges (m), y = neige maximale (m), z = demi-transition (m), w = neiges éternelles (m)
    glm::vec4 weatherMapBounds{0.0f};  ///< xy = weatherOriginRel + shift, z = extent, w = 0 off / 1 manuel / 2 autonome
    glm::vec4 surfaceWeather{0.0f};    ///< x = snowAccumulation [0,1], y = dustAccumulation [0,1], zw = 0
};
static_assert(sizeof(MaterialParamsUbo) == 48);

/// Grille de terrain d'un niveau de détail : res x res quads sur [0, kChunkSizeMeters]² + jupes.
struct TerrainGrid {
    gpu::GpuBuffer   vertices;
    gpu::GpuBuffer   indices;
    gpu::VertexArray vao;
    GLsizei          indexCount = 0;
    int              resolution = 0;
};

/// Sommet : x, z = position locale (m) ; y = 1 pour un sommet de jupe (abaissé dans le shader).
void BuildTerrainGrid(TerrainGrid& grid, int res, const char* debugName) {
    res = std::max(res, 2);
    const float step = kChunkSizeMeters / static_cast<float>(res);
    std::vector<glm::vec3>     v;
    std::vector<std::uint32_t> idx;
    v.reserve(static_cast<std::size_t>((res + 1) * (res + 1) + 4 * (res + 1)));
    idx.reserve(static_cast<std::size_t>(res * res * 6 + 4 * res * 6));

    for (int j = 0; j <= res; ++j)
        for (int i = 0; i <= res; ++i)
            v.emplace_back(static_cast<float>(i) * step, 0.0f, static_cast<float>(j) * step);

    auto at = [res](int i, int j) { return static_cast<std::uint32_t>(j * (res + 1) + i); };
    for (int j = 0; j < res; ++j)
        for (int i = 0; i < res; ++i) {
            const std::uint32_t a = at(i, j), b = at(i + 1, j), c = at(i, j + 1), d = at(i + 1, j + 1);
            idx.insert(idx.end(), {a, c, b, b, c, d});  // CCW vu de +Y
        }

    // Jupes : quads verticaux orientés vers l'extérieur le long des 4 bords.
    auto addSkirt = [&](auto edgeVertex, bool flip) {
        const auto base = static_cast<std::uint32_t>(v.size());
        for (int k = 0; k <= res; ++k) {
            glm::vec3 p = v[edgeVertex(k)];
            p.y = 1.0f;
            v.push_back(p);
        }
        for (int k = 0; k < res; ++k) {
            const std::uint32_t e0 = edgeVertex(k), e1 = edgeVertex(k + 1);
            const std::uint32_t s0 = base + static_cast<std::uint32_t>(k), s1 = s0 + 1;
            if (flip)
                idx.insert(idx.end(), {e0, e1, s0, e1, s1, s0});
            else
                idx.insert(idx.end(), {e0, s0, e1, e1, s0, s1});
        }
    };
    addSkirt([&](int k) { return at(k, 0); }, true);     // -Z
    addSkirt([&](int k) { return at(k, res); }, false);  // +Z
    addSkirt([&](int k) { return at(0, k); }, false);    // -X
    addSkirt([&](int k) { return at(res, k); }, true);   // +X

    grid.vertices.CreateFrom(std::span<const glm::vec3>(v), 0, debugName);
    grid.indices.CreateFrom(std::span<const std::uint32_t>(idx), 0, debugName);
    grid.vao.Create(debugName);
    grid.vao.SetVertexBuffer(0, grid.vertices, 0, sizeof(glm::vec3));
    grid.vao.SetElementBuffer(grid.indices);
    grid.vao.SetAttribute(0, 0, 3, GL_FLOAT, 0);
    grid.indexCount = static_cast<GLsizei>(idx.size());
    grid.resolution = res;
}

/// Grille radiale normalisée [0, 1]^2 (plus dense autour du joueur, étendue à ±16.4 km).
void BuildHorizonGrid(TerrainGrid& grid, int res, const char* debugName) {
    res = std::max(res, 16);
    std::vector<glm::vec3>     v;
    std::vector<std::uint32_t> idx;
    v.reserve(static_cast<std::size_t>((res + 1) * (res + 1)));
    idx.reserve(static_cast<std::size_t>(res * res * 6));

    for (int j = 0; j <= res; ++j) {
        const float sy = (static_cast<float>(j) / static_cast<float>(res)) * 2.0f - 1.0f;
        const float wy = (sy < 0.0f ? -1.0f : 1.0f) * std::pow(std::abs(sy), 1.45f) * 0.5f + 0.5f;
        for (int i = 0; i <= res; ++i) {
            const float sx = (static_cast<float>(i) / static_cast<float>(res)) * 2.0f - 1.0f;
            const float wx = (sx < 0.0f ? -1.0f : 1.0f) * std::pow(std::abs(sx), 1.45f) * 0.5f + 0.5f;
            v.emplace_back(wx, 0.0f, wy);
        }
    }
    auto at = [res](int i, int j) { return static_cast<std::uint32_t>(j * (res + 1) + i); };
    for (int j = 0; j < res; ++j) {
        for (int i = 0; i < res; ++i) {
            const std::uint32_t a = at(i, j), b = at(i + 1, j), c = at(i, j + 1), d = at(i + 1, j + 1);
            idx.insert(idx.end(), {a, c, b, b, c, d});
        }
    }
    grid.vertices.CreateFrom(std::span<const glm::vec3>(v), 0, debugName);
    grid.indices.CreateFrom(std::span<const std::uint32_t>(idx), 0, debugName);
    grid.vao.Create(debugName);
    grid.vao.SetVertexBuffer(0, grid.vertices, 0, sizeof(glm::vec3));
    grid.vao.SetElementBuffer(grid.indices);
    grid.vao.SetAttribute(0, 0, 3, GL_FLOAT, 0);
    grid.indexCount = static_cast<GLsizei>(idx.size());
    grid.resolution = res;
}

/// Plans gauche / droite / bas / haut / proche de viewProj (Gribb-Hartmann, Reverse-Z infini).
std::array<glm::vec4, 5> FrustumPlanes(const glm::mat4& m) {
    auto row = [&](int r) { return glm::vec4(m[0][r], m[1][r], m[2][r], m[3][r]); };
    return {row(3) + row(0), row(3) - row(0), row(3) + row(1), row(3) - row(1), row(3) - row(2)};
}

bool AabbInFrustum(const std::array<glm::vec4, 5>& planes, const glm::vec3& mn, const glm::vec3& mx) {
    for (const glm::vec4& p : planes) {
        const glm::vec3 positive(p.x >= 0.0f ? mx.x : mn.x, p.y >= 0.0f ? mx.y : mn.y, p.z >= 0.0f ? mx.z : mn.z);
        if (glm::dot(glm::vec3(p), positive) + p.w < 0.0f) return false;
    }
    return true;
}

float DistanceToAabb(const glm::vec3& p, const glm::vec3& mn, const glm::vec3& mx) {
    return glm::length(glm::max(glm::max(mn - p, p - mx), glm::vec3(0.0f)));
}

class DeferredGPassSystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        terrainProg_       = &ctx.shaders.LoadGraphics("render.gbuffer_terrain", "render/gbuffer_terrain.vert",
                                                         "render/gbuffer_terrain.frag");
        terrainPortalProg_ = &ctx.shaders.LoadGraphics("render.gbuffer_terrain_portal", "render/gbuffer_terrain.vert",
                                                         "render/gbuffer_terrain_portal.frag");
        horizonProg_       = &ctx.shaders.LoadGraphics("render.gbuffer_horizon", "render/gbuffer_horizon.vert",
                                                         "render/gbuffer_horizon.frag");
        caveProg_         = &ctx.shaders.LoadGraphics("render.gbuffer_cave", "render/gbuffer_cave.vert",
                                                        "render/gbuffer_cave.frag");
        BuildHorizonGrid(horizonGrid_, kHorizonGridRes, "gpass.horizonGrid");
        foliageProg_      = &ctx.shaders.LoadGraphics("render.gbuffer_foliage", "render/gbuffer_foliage.vert",
                                                        "render/gbuffer_foliage.frag");
        foliageRockProg_  = &ctx.shaders.LoadGraphics("render.gbuffer_foliage_rock", "render/gbuffer_foliage.vert",
                                                        "render/gbuffer_foliage_rock.frag");
        foliageCullProg_  = &ctx.shaders.LoadCompute("render.foliage_cull_lod", "render/foliage_cull_lod.comp");
        terrainHizProg_   = &ctx.shaders.LoadCompute("render.terrain_hiz", "render/terrain_hiz.comp");
        grassRingCompProg_ = &ctx.shaders.LoadCompute("render.grass_ring", "render/grass_ring.comp");
        grassRingProg_     = &ctx.shaders.LoadGraphics("render.gbuffer_grass_ring", "render/gbuffer_grass_ring.vert",
                                                       "render/gbuffer_grass_ring.frag");
        grassRingCompGen_  = grassRingCompProg_->Generation();

        // Caverne 3D : VAO partagé, VBO/IBO liés par chunk via DSA (glVertexArrayVertexBuffer/ElementBuffer).
        caveVao_.Create("gpass.caveVao");
        caveVao_.SetAttribute(0, 0, 4, GL_FLOAT, static_cast<GLuint>(offsetof(CaveVertex, positionSkyVis)));
        caveVao_.SetAttribute(1, 0, 4, GL_FLOAT, static_cast<GLuint>(offsetof(CaveVertex, normalWetness)));

        // Végétation 3D : bibliothèque de meshes (assets/foliage/*.obj ou repli procédural) + commandes patchées.
        std::filesystem::path foliageAssetDir = ctx.shaders.Root().parent_path() / "assets" / "foliage";
        if (!std::filesystem::exists(foliageAssetDir)) {
            const auto cwdDir = std::filesystem::current_path() / "assets" / "foliage";
            if (std::filesystem::exists(cwdDir)) foliageAssetDir = cwdDir;
        }
        foliageMeshes_.Init(foliageAssetDir);
        PublishFoliageMeshes();

        std::filesystem::path terrainPackedDir = ctx.shaders.Root().parent_path() / "assets" / "terrain" / "packed";
        if (!std::filesystem::exists(terrainPackedDir)) {
            const auto cwdDir = std::filesystem::current_path() / "assets" / "terrain" / "packed";
            if (std::filesystem::exists(cwdDir)) terrainPackedDir = cwdDir;
        }
        terrainMaterials_.Init(terrainPackedDir);

        foliageVisibleInstances_.Create(
            static_cast<GLsizeiptr>(kFoliageVisibleTotalCap * sizeof(FoliageInstance)),
            0, nullptr, "gpass.foliageVisibleInstances");
        foliageVisibleCmds_.Create(
            static_cast<GLsizeiptr>(kFoliageBucketCount * sizeof(DrawElementsIndirectCommand)),
            GL_DYNAMIC_STORAGE_BIT, nullptr, "gpass.foliageVisibleCmds");
        grassRingInstances_.Create(
            static_cast<GLsizeiptr>(kGrassRingTotalCap * sizeof(FoliageInstance)),
            0, nullptr, "gpass.grassRingInstances");
        grassRingCmds_.Create(
            static_cast<GLsizeiptr>(kGrassRingBucketCount * sizeof(DrawElementsIndirectCommand)),
            GL_DYNAMIC_STORAGE_BIT, nullptr, "gpass.grassRingCmds");
        materialUbo_.Create(sizeof(MaterialParamsUbo), GL_DYNAMIC_STORAGE_BIT, nullptr, "gpass.materialParams");

        gpu::Texture2D::Desc hizDesc{};
        hizDesc.width             = kTerrainHizWidth;
        hizDesc.height            = kTerrainHizHeight;
        hizDesc.internalFormat    = GL_R32F;
        hizDesc.levels            = kTerrainHizLevels;
        hizDesc.sampler.minFilter = GL_NEAREST_MIPMAP_NEAREST;
        hizDesc.sampler.magFilter = GL_NEAREST;
        hizDesc.sampler.wrapS     = GL_CLAMP_TO_EDGE;
        hizDesc.sampler.wrapT     = GL_CLAMP_TO_EDGE;
        hizDesc.debugName         = "gpass.terrainHiz";
        terrainHiz_.Create(hizDesc);

        gpu::Framebuffer::Desc desc;
        desc.width  = ScaledSize(ctx.viewportSize.x);
        desc.height = ScaledSize(ctx.viewportSize.y);
        desc.colors = {
            {GL_SRGB8_ALPHA8, {}, "gbuffer.albedo"},
            {GL_RGBA16F, {}, "gbuffer.normal"},
            {GL_RGBA8, {}, "gbuffer.material"},
            {GL_RG16F, {}, "gbuffer.velocity"},
        };
        desc.depthFormat = GL_DEPTH_COMPONENT32F;
        desc.debugName   = "gbuffer";
        gbuffer_.Create(desc);
        Publish(ctx);
    }

    void Update(EngineContext& ctx) override {
        if (autoResolutionScale_) {
            resolutionScale_ = (ctx.viewportSize.y > 1440) ? 0.75f : 1.0f;
        }
        // --- Taille du G-Buffer : les ids de texture changent à chaque réallocation -> republier ---
        if (gbuffer_.Resize(ScaledSize(ctx.viewportSize.x), ScaledSize(ctx.viewportSize.y))) Publish(ctx);

        // --- Chunks visibles + niveau de détail (CPU uniquement) ---
        drawList_.clear();
        grassRingChunks_.clear();
        chunksCulled_ = 0;
        const auto       planes      = FrustumPlanes(ctx.environment.viewProj);
        const glm::vec3  cam         = glm::vec3(ctx.environment.cameraPosition);
        const glm::dvec3 absCam      = RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(cam);
        const glm::ivec2 camC        = WorldToChunk(absCam);
        horizonCenterChunk_          = {env::detail::FloorDiv(camC.x, kHorizonSnapChunks) * kHorizonSnapChunks,
                                        env::detail::FloorDiv(camC.y, kHorizonSnapChunks) * kHorizonSnapChunks};
        const float      grassBoundR = grassRingRadius_ * 1.12f + 2.0f;
        std::array<float, kHorizonSectors> sectorMaxReady{};
        std::array<float, kHorizonSectors> sectorMinUnready{};
        sectorMinUnready.fill(1e9f);

        const bool skipMock = SharedLighting().hideMockWhenWorldReady && HasReadyWorldChunks(ctx.registry);
        auto view = ctx.registry.view<const ChunkCoordComponent, const ChunkStateComponent, const ChunkGpuResources>();
        for (const entt::entity e : view) {
            if (skipMock && ctx.registry.all_of<MockChunkTag>(e)) continue;
            const auto& [coord, state, res] = view.get(e);
            if (state.state == ChunkState::Evicting) continue;

            const glm::vec3 offset = ChunkOriginRelative(coord.coord, ctx.renderOriginChunk);
            const glm::vec2 centerXZ(offset.x + kChunkSizeMeters * 0.5f, offset.z + kChunkSizeMeters * 0.5f);
            const glm::vec2 relXZ  = centerXZ - glm::vec2(cam.x, cam.z);
            const float     dChunk = glm::length(relXZ);
            const int       sec    = static_cast<int>(std::floor(((std::atan2(relXZ.y, relXZ.x) + 3.14159265f) / 6.28318530f) *
                                                                  static_cast<float>(kHorizonSectors))) &
                                     (kHorizonSectors - 1);

            const bool isReady = (state.readyMask & ChunkReady::HeightNormal) != 0 && res.heightNormalTex != 0;
            if (!isReady) {
                if (!ctx.registry.all_of<MockChunkTag>(e) && state.generation == 0) {
                    sectorMinUnready[static_cast<std::size_t>(sec)] =
                        std::min(sectorMinUnready[static_cast<std::size_t>(sec)],
                                 std::max(0.0f, dChunk - kChunkSizeMeters * 0.75f));
                }
                continue;
            }

            if (!ctx.registry.all_of<MockChunkTag>(e)) {
                sectorMaxReady[static_cast<std::size_t>(sec)] =
                    std::max(sectorMaxReady[static_cast<std::size_t>(sec)], dChunk);
                if (dChunk < kChunkSizeMeters * 1.5f) {
                    for (float& sr : sectorMaxReady) sr = std::max(sr, dChunk);
                }
            }

            // Chunks chevauchant le disque XZ de l'anneau d'herbe (même si proche bord caméra).
            if (grassRingEnabled_ && (state.readyMask & ChunkReady::BiomeHydro) != 0 && res.biomeHydroTex != 0) {
                const bool overlapX = (offset.x <= cam.x + grassBoundR) &&
                                      (offset.x + kChunkSizeMeters >= cam.x - grassBoundR);
                const bool overlapZ = (offset.z <= cam.z + grassBoundR) &&
                                      (offset.z + kChunkSizeMeters >= cam.z - grassBoundR);
                if (overlapX && overlapZ) {
                    grassRingChunks_.push_back({e, coord.coord, offset, state.generation});
                }
            }

            // heightRange (0, 0) = inconnu : plage large par défaut.
            const bool      known  = res.heightRange.x != 0.0f || res.heightRange.y != 0.0f;
            const float     hMin   = known ? res.heightRange.x : -500.0f;
            const float     hMax   = known ? res.heightRange.y : 3000.0f;
            const glm::vec3 mn     = offset + glm::vec3(0.0f, hMin - skirtDepth_, 0.0f);
            const glm::vec3 mx     = offset + glm::vec3(kChunkSizeMeters, hMax + kFoliageHeightMargin, kChunkSizeMeters);
            if (!AabbInFrustum(planes, mn, mx)) {
                ++chunksCulled_;
                continue;
            }

            const float dist = DistanceToAabb(cam, mn, mx);
            constexpr float kTerrainLodHyst = 24.0f;
            int lod = 0;
            if (auto itLod = terrainLodCache_.find(e); itLod != terrainLodCache_.end()) {
                lod = std::clamp(itLod->second, 0, kLodCount - 1);
                while (lod < kLodCount - 1 && dist > lodDistances_[lod] + kTerrainLodHyst) ++lod;
                while (lod > 0 && dist < lodDistances_[lod - 1] - kTerrainLodHyst) --lod;
                itLod->second = lod;
            } else {
                while (lod < kLodCount - 1 && dist > lodDistances_[lod]) ++lod;
                terrainLodCache_.emplace(e, lod);
            }

            DrawItem item;
            item.entity  = e;
            item.offset  = offset;
            item.dist    = dist;
            item.lod     = lod;
            item.cave    = (state.readyMask & ChunkReady::CaveMesh) != 0 && res.caveVertexBuffer != 0 &&
                           res.caveIndexBuffer != 0 && res.caveIndexCount > 0;
            item.foliage = (state.readyMask & ChunkReady::Foliage) != 0 && res.foliageInstanceSSBO != 0 &&
                           res.foliageIndirectCmdBuffer != 0 && res.foliageCommandCount > 0 &&
                           dist <= foliageDrawDistance_;
            drawList_.push_back(item);
        }
        std::sort(drawList_.begin(), drawList_.end(),
                  [](const DrawItem& a, const DrawItem& b) { return a.dist < b.dist; });
        std::sort(grassRingChunks_.begin(), grassRingChunks_.end(),
                  [](const GrassChunkItem& a, const GrassChunkItem& b) {
                      return (a.coord.x != b.coord.x) ? (a.coord.x < b.coord.x) : (a.coord.y < b.coord.y);
                  });
        std::array<float, kHorizonSectors> rawSectorR{};
        for (std::size_t s = 0; s < kHorizonSectors; ++s) {
            rawSectorR[s] = std::clamp(std::min(sectorMaxReady[s], sectorMinUnready[s]), 0.0f, 3584.0f);
        }
        for (std::size_t s = 0; s < kHorizonSectors; ++s) {
            const float nL = rawSectorR[(s + kHorizonSectors - 1u) & (kHorizonSectors - 1u)];
            const float nR = rawSectorR[(s + 1u) & (kHorizonSectors - 1u)];
            horizonSectorRadius_[s] = std::min(rawSectorR[s], std::min(nL, nR) + 180.0f);
        }

        for (auto it = terrainLodCache_.begin(); it != terrainLodCache_.end();) {
            if (!ctx.registry.valid(it->first)) {
                it = terrainLodCache_.erase(it);
                continue;
            }
            const auto* st = ctx.registry.try_get<ChunkStateComponent>(it->first);
            if (!st || st->state == ChunkState::Evicting) {
                it = terrainLodCache_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void Render(EngineContext& ctx) override {
        if (builtGridResolution_ != terrainGridResolution_) RebuildTerrainGrids();

        // Effacement (toujours : le G-Buffer est publié même si un shader est en erreur).
        gbuffer_.Bind();
        for (GLuint i = 0; i < 4; ++i) gbuffer_.ClearColor(i, 0.0f, 0.0f, 0.0f, 0.0f);
        gbuffer_.ClearDepth(0.0f);  // Reverse-Z : 0 = infini

        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_GREATER);
        glDepthMask(GL_TRUE);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
        // L'albédo est SRGB8_ALPHA8 : les shaders écrivent du linéaire, le GPU encode en sRGB.
        glEnable(GL_FRAMEBUFFER_SRGB);
        if (wireframe_) glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);

        const GLuint neutralBiome = ctx.blackboard.FallbackTexture(bb::Fallback::NeutralBiomeHydro).id;
        chunksDrawn_        = 0;
        caveChunksDrawn_    = 0;
        foliageChunksDrawn_ = 0;

        // Paramètres de matériaux, aussi lus par la voxélisation VXGI (stage LightingWater, plus loin dans
        // la frame) : le binding indexé persiste.
        const LightingShared& sh           = SharedLighting();
        const bool            weatherValid = sh.clouds.valid && ctx.blackboard.IsPublished(env::bb::CloudWeatherMap);
        const glm::vec2       wShift       = glm::vec2(sh.clouds.originChunk - ctx.renderOriginChunk) * kChunkSizeMeters;
        MaterialParamsUbo     material;
        material.snowLine         = glm::vec4(snowLineFirst_, snowLineFull_, snowTransition_, permanentSnowAltitude_);
        material.weatherMapBounds = glm::vec4(sh.clouds.weatherOriginRel + wShift, sh.clouds.weatherExtent,
                                              weatherValid ? (sh.weatherField.autonomous ? 2.0f : 1.0f) : 0.0f);
        material.surfaceWeather   = glm::vec4(sh.snowAccumulation, sh.dustAccumulation, 0.0f, 0.0f);
        materialUbo_.UploadObject(material);
        materialUbo_.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::MaterialParams);
        if (weatherValid) ctx.blackboard.BindTexture(env::bb::CloudWeatherMap, env::bind::tex::CloudWeatherMap);

        terrainMaterials_.Bind(env::bind::tex::TerrainMaterialArray);
        const bool useTerrainPbr = useTerrainTextures_ && terrainMaterials_.IsLoaded();

        // --- Passe terrain (Early-Z sur chunks sans portail, puis découpe sur chunks avec caverne) ---
        if (drawTerrain_) {
            auto drawTerrainSubset = [&](gpu::ShaderProgram* prog, bool wantCave) {
                if (!prog || !prog->IsValid()) return;
                bool any = false;
                for (const DrawItem& item : drawList_) {
                    if (item.cave == wantCave) {
                        any = true;
                        break;
                    }
                }
                if (!any) return;

                prog->Use();
                prog->Set("uSkirtDepth", skirtDepth_);
                prog->Set("uUseTerrainTextures", useTerrainPbr);
                prog->Set("uTerrainTileScale", terrainTileScale_);
                prog->Set("uTerrainNormalStrength", terrainNormalStrength_);
                prog->Set("uTerrainHeightBlend", terrainHeightBlend_);
                const GLuint tPid             = prog->Id();
                const GLint  locTerrainOffset = prog->UniformLocation("uChunkOffset");
                int          boundLod         = -1;
                for (const DrawItem& item : drawList_) {
                    if (item.cave != wantCave) continue;
                    const ChunkGpuResources* res = Resources(ctx, item);
                    if (!res) continue;
                    const auto& state   = ctx.registry.get<ChunkStateComponent>(item.entity);
                    const bool  hasBiome = (state.readyMask & ChunkReady::BiomeHydro) != 0 && res->biomeHydroTex != 0;
                    glBindTextureUnit(env::bind::tex::HeightNormal, res->heightNormalTex);
                    glBindTextureUnit(env::bind::tex::BiomeHydro, hasBiome ? res->biomeHydroTex : neutralBiome);
                    if (locTerrainOffset >= 0) glProgramUniform3fv(tPid, locTerrainOffset, 1, &item.offset.x);

                    if (item.lod != boundLod) {
                        terrainGrids_[static_cast<std::size_t>(item.lod)].vao.Bind();
                        boundLod = item.lod;
                    }
                    const TerrainGrid& grid = terrainGrids_[static_cast<std::size_t>(item.lod)];
                    glDrawElements(GL_TRIANGLES, grid.indexCount, GL_UNSIGNED_INT, nullptr);
                    ++chunksDrawn_;
                }
            };
            drawTerrainSubset(terrainProg_, false);
            drawTerrainSubset(terrainPortalProg_, true);
        }

        // --- Passe cavernes / voûtes 3D ---
        if (drawCaves_ && caveProg_->IsValid()) {
            caveProg_->Use();
            caveProg_->Set("uUseTerrainTextures", useTerrainPbr);
            caveProg_->Set("uTerrainTileScale", terrainTileScale_);
            caveProg_->Set("uTerrainNormalStrength", terrainNormalStrength_);
            const GLuint cPid          = caveProg_->Id();
            const GLint  locCaveOffset = caveProg_->UniformLocation("uChunkOffset");
            caveVao_.Bind();
            for (const DrawItem& item : drawList_) {
                if (!item.cave) continue;
                const ChunkGpuResources* res = Resources(ctx, item);
                if (!res || res->caveVertexBuffer == 0 || res->caveIndexBuffer == 0 || res->caveIndexCount == 0) continue;
                glVertexArrayVertexBuffer(caveVao_.Id(), 0, res->caveVertexBuffer, 0,
                                          static_cast<GLsizei>(sizeof(CaveVertex)));
                glVertexArrayElementBuffer(caveVao_.Id(), res->caveIndexBuffer);
                if (locCaveOffset >= 0) glProgramUniform3fv(cPid, locCaveOffset, 1, &item.offset.x);
                glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(res->caveIndexCount), GL_UNSIGNED_INT, nullptr);
                ++caveChunksDrawn_;
            }
        }

        // --- Passe horizon macro-terrain 32 km (Early-Z gratuit derrière les chunks détaillés) ---
        if (drawHorizon_ && horizonProg_ && horizonProg_->IsValid() &&
            ctx.blackboard.IsPublished(bb::WorldHydroMacroMap) && horizonGrid_.indexCount > 0) {
            ctx.blackboard.BindTexture(bb::WorldHydroMacroMap, env::bind::tex::HydroMacro);
            horizonProg_->Use();
            const glm::vec2 hOriginRel =
                glm::vec2(horizonCenterChunk_ - ctx.renderOriginChunk) * kChunkSizeMeters -
                glm::vec2(kHorizonExtent * 0.5f);
            horizonProg_->Set("uHorizonOriginRel", hOriginRel);
            horizonProg_->Set("uHorizonExtent", kHorizonExtent);
            GLint locSec = horizonProg_->UniformLocation("uHorizonSectorRadius[0]");
            if (locSec < 0) locSec = horizonProg_->UniformLocation("uHorizonSectorRadius");
            if (locSec >= 0) {
                glProgramUniform1fv(horizonProg_->Id(), locSec, kHorizonSectors, horizonSectorRadius_.data());
            }
            horizonProg_->Set("uUseTerrainTextures", useTerrainPbr);
            horizonProg_->Set("uTerrainTileScale", terrainTileScale_);
            horizonProg_->Set("uTerrainNormalStrength", terrainNormalStrength_);
            horizonProg_->Set("uTerrainHeightBlend", terrainHeightBlend_);
            horizonGrid_.vao.Bind();
            glDrawElements(GL_TRIANGLES, horizonGrid_.indexCount, GL_UNSIGNED_INT, nullptr);
        }

        // --- Passe végétation : culling frustum & tri LOD PAR INSTANCE sur GPU + cross-fade Bayer ---
        bool hizBuiltThisFrame = false;
        if (drawFoliage_ && foliageProg_->IsValid() && foliageCullProg_ && foliageCullProg_->IsValid()) {
            const auto& msh    = SharedLighting().foliageMeshes;
            const auto& con0   = foliageMeshes_.ConiferLod0();
            const auto& con1   = foliageMeshes_.ConiferLod1();
            const auto& broad0 = foliageMeshes_.Range(FoliageArchetype::Tree);
            const auto& broad1 = foliageMeshes_.RangeLod1(FoliageArchetype::Tree);
            const auto& shrub  = foliageMeshes_.Range(FoliageArchetype::Shrub);
            const auto& rock   = foliageMeshes_.Range(FoliageArchetype::Rock);
            const auto& imp    = foliageMeshes_.RangeLod2(FoliageArchetype::Tree);

            foliageItems_.clear();
            for (const DrawItem& item : drawList_) {
                if (!item.foliage) continue;
                const ChunkGpuResources* res = Resources(ctx, item);
                if (!res || res->foliageInstanceSSBO == 0 || res->foliageIndirectCmdBuffer == 0 ||
                    res->foliageCommandCount == 0) {
                    continue;
                }
                foliageItems_.push_back(&item);
            }

            if (!foliageItems_.empty()) {
                // 1. Initialisation des 7 buckets globaux (baseInstance fixe, instanceCount = 0)
                std::array<DrawElementsIndirectCommand, kFoliageBucketCount> initCmds{};
                auto setCmd = [&](std::size_t b, const FoliageMeshRange& r) {
                    initCmds[b] = {r.indexCount, 0u, r.firstIndex, r.baseVertex, kFoliageBucketBases[b]};
                };
                setCmd(0, con0);
                setCmd(1, broad0);
                setCmd(2, con1);
                setCmd(3, broad1);
                setCmd(4, shrub);
                setCmd(5, rock);
                setCmd(6, imp);
                foliageVisibleCmds_.UploadSpan(std::span<const DrawElementsIndirectCommand>(initCmds));
                glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

                const auto               rawPlanes = FrustumPlanes(ctx.environment.viewProj);
                std::array<glm::vec4, 5> normPlanes{};
                for (std::size_t i = 0; i < 5; ++i) {
                    const float invLen = 1.0f / std::max(glm::length(glm::vec3(rawPlanes[i])), 1e-6f);
                    normPlanes[i]      = rawPlanes[i] * invLen;
                }

                const float     impEnd   = std::max(foliageImpostorDistance_, 90.0f);
                const float     impStart = std::max(impEnd - 55.0f, 35.0f);
                const glm::vec4 lodRanges(impEnd, impStart, impEnd, impStart);
                const glm::vec4 maxDists(340.0f, 500.0f, foliageDrawDistance_, 0.0f);

                // 1b. Pyramide Hi-Z conservatrice (MIN Reverse-Z) depuis Terrain+Cavernes (même frame, zéro pop)
                const bool useHiz = hizOcclusionEnabled_ && terrainHizProg_ && terrainHizProg_->IsValid() &&
                                    terrainHiz_.IsValid();
                if (useHiz) {
                    // Détacher le FBO avant de lire gbuffer_.Depth() comme texture dans la passe compute.
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

                    terrainHizProg_->Use();
                    const GLuint hPid        = terrainHizProg_->Id();
                    const GLint  locHPass    = terrainHizProg_->UniformLocation("uPass");
                    const GLint  locHSrcLvl  = terrainHizProg_->UniformLocation("uSrcLevel");
                    const GLint  locHSrcSize = terrainHizProg_->UniformLocation("uSrcSize");
                    const GLint  locHDstSize = terrainHizProg_->UniformLocation("uDstSize");

                    gbuffer_.Depth().BindUnit(env::bind::tex::GBufferDepth);
                    terrainHiz_.BindImage(env::bind::image::AtmoLutOut, GL_WRITE_ONLY, 0);
                    if (locHPass >= 0) glProgramUniform1i(hPid, locHPass, 0);
                    if (locHSrcLvl >= 0) glProgramUniform1i(hPid, locHSrcLvl, 0);
                    if (locHSrcSize >= 0) glProgramUniform2i(hPid, locHSrcSize, gbuffer_.Width(), gbuffer_.Height());
                    if (locHDstSize >= 0) glProgramUniform2i(hPid, locHDstSize, kTerrainHizWidth, kTerrainHizHeight);
                    terrainHizProg_->Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(kTerrainHizWidth), 8),
                                              gpu::ShaderProgram::GroupCount(static_cast<GLuint>(kTerrainHizHeight), 8));
                    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

                    terrainHiz_.BindUnit(env::bind::tex::CloudDetailNoise);
                    if (locHPass >= 0) glProgramUniform1i(hPid, locHPass, 1);
                    for (int lvl = 1; lvl < kTerrainHizLevels; ++lvl) {
                        const GLsizei sw = terrainHiz_.LevelWidth(lvl - 1);
                        const GLsizei shLvl = terrainHiz_.LevelHeight(lvl - 1);
                        const GLsizei dw = terrainHiz_.LevelWidth(lvl);
                        const GLsizei dh = terrainHiz_.LevelHeight(lvl);
                        terrainHiz_.BindImage(env::bind::image::AtmoLutOut, GL_WRITE_ONLY, lvl);
                        if (locHSrcLvl >= 0) glProgramUniform1i(hPid, locHSrcLvl, lvl - 1);
                        if (locHSrcSize >= 0) glProgramUniform2i(hPid, locHSrcSize, sw, shLvl);
                        if (locHDstSize >= 0) glProgramUniform2i(hPid, locHDstSize, dw, dh);
                        terrainHizProg_->Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(dw), 8),
                                                  gpu::ShaderProgram::GroupCount(static_cast<GLuint>(dh), 8));
                        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
                    }
                    hizBuiltThisFrame = true;
                }

                // 2. Dispatch GPU culling & routage LOD par instance (+ occlusion Hi-Z terrain)
                foliageCullProg_->Use();
                const GLuint cPid          = foliageCullProg_->Id();
                const GLint  locCOffset    = foliageCullProg_->UniformLocation("uChunkOffset");
                GLint        locCPlanes    = foliageCullProg_->UniformLocation("uFrustumPlanes[0]");
                if (locCPlanes < 0) locCPlanes = foliageCullProg_->UniformLocation("uFrustumPlanes");
                const GLint  locCRanges    = foliageCullProg_->UniformLocation("uLodRanges");
                const GLint  locCMaxDists  = foliageCullProg_->UniformLocation("uMaxDists");
                const GLint  locCFirstArch = foliageCullProg_->UniformLocation("uFirstArch");
                const GLint  locCUseHiz    = foliageCullProg_->UniformLocation("uUseHiz");
                const GLint  locCHizSize   = foliageCullProg_->UniformLocation("uHizSize");
                const GLint  locCHizMaxMip = foliageCullProg_->UniformLocation("uHizMaxMip");
                GLint locCBases = foliageCullProg_->UniformLocation("uBucketBase[0]");
                if (locCBases < 0) locCBases = foliageCullProg_->UniformLocation("uBucketBase");
                GLint locCCaps = foliageCullProg_->UniformLocation("uBucketCap[0]");
                if (locCCaps < 0) locCCaps = foliageCullProg_->UniformLocation("uBucketCap");

                if (locCPlanes >= 0) glProgramUniform4fv(cPid, locCPlanes, 5, &normPlanes[0].x);
                if (locCRanges >= 0) glProgramUniform4fv(cPid, locCRanges, 1, &lodRanges.x);
                if (locCMaxDists >= 0) glProgramUniform4fv(cPid, locCMaxDists, 1, &maxDists.x);
                if (locCUseHiz >= 0) glProgramUniform1i(cPid, locCUseHiz, useHiz ? 1 : 0);
                if (locCHizSize >= 0) {
                    glProgramUniform2f(cPid, locCHizSize, static_cast<float>(kTerrainHizWidth),
                                       static_cast<float>(kTerrainHizHeight));
                }
                if (locCHizMaxMip >= 0) glProgramUniform1i(cPid, locCHizMaxMip, kTerrainHizLevels - 1);
                if (useHiz) terrainHiz_.BindUnit(env::bind::tex::CloudDetailNoise);
                if (locCBases >= 0) {
                    glProgramUniform1uiv(cPid, locCBases, static_cast<GLsizei>(kFoliageBucketCount),
                                         kFoliageBucketBases.data());
                }
                if (locCCaps >= 0) {
                    glProgramUniform1uiv(cPid, locCCaps, static_cast<GLsizei>(kFoliageBucketCount),
                                         kFoliageBucketCaps.data());
                }

                foliageVisibleInstances_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageVisible);
                foliageVisibleCmds_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::Dev2Scratch);

                for (const DrawItem* item : foliageItems_) {
                    const ChunkGpuResources* res = Resources(ctx, *item);
                    if (!res) continue;
                    const bool isNear = (item->dist <= 540.0f);
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances,
                                     res->foliageInstanceSSBO);
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds,
                                     res->foliageIndirectCmdBuffer);
                    if (locCOffset >= 0) glProgramUniform3fv(cPid, locCOffset, 1, &item->offset.x);
                    if (locCFirstArch >= 0) glProgramUniform1i(cPid, locCFirstArch, isNear ? 1 : 2);
                    glDispatchCompute(40u, isNear ? 3u : 1u, 1u);
                    ++foliageChunksDrawn_;
                }
                glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

                // Ré-attacher le G-Buffer après la passe Hi-Z et restaurer le viewport/profondeur.
                if (useHiz) {
                    gbuffer_.Bind();
                    glEnable(GL_DEPTH_TEST);
                    glDepthFunc(GL_GREATER);
                    glDepthMask(GL_TRUE);
                    glEnable(GL_FRAMEBUFFER_SRGB);
                }

                // 3. Tirage G-Buffer : transition directe LOD0 (3D) <-> Imposteur 2D (parité silhouette 1:1)
                glDisable(GL_CULL_FACE);
                const glm::vec4 fadeDist(impStart, impEnd, foliageDrawDistance_ * 0.86f, foliageDrawDistance_ - 50.0f);
                SharedLighting().foliageMeshes.fadeDistances = fadeDist;

                foliageProg_->Use();
                foliageProg_->Set("uWindStrength", SharedLighting().windStrength);
                foliageProg_->Set("uArchetypeHeights", msh.archHeights);
                foliageProg_->Set("uFoliageFade", fadeDist);
                const GLuint fPid = foliageProg_->Id();
                if (const GLint loc = foliageProg_->UniformLocation("uArchetypeFromAsset"); loc >= 0) {
                    glProgramUniform4uiv(fPid, loc, 1, &msh.fromAsset.x);
                }
                const GLint locFoliageOffset = foliageProg_->UniformLocation("uChunkOffset");
                const GLint locIsImpostor    = foliageProg_->UniformLocation("uIsImpostor");
                const GLint locLodStage      = foliageProg_->UniformLocation("uLodStage");
                const GLint locLodRanges     = foliageProg_->UniformLocation("uLodRanges");
                const GLint locBucketCap     = foliageProg_->UniformLocation("uBucketCap");
                if (locFoliageOffset >= 0) {
                    const glm::vec3 zeroOff(0.0f);
                    glProgramUniform3fv(fPid, locFoliageOffset, 1, &zeroOff.x);
                }
                if (locLodRanges >= 0) glProgramUniform4fv(fPid, locLodRanges, 1, &lodRanges.x);

                foliageVisibleInstances_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances);
                foliageMeshes_.Vao().Bind();
                foliageVisibleCmds_.Bind(GL_DRAW_INDIRECT_BUFFER);

                auto drawBucket = [&](std::size_t b) {
                    if (locBucketCap >= 0) glProgramUniform1ui(fPid, locBucketCap, kFoliageBucketCaps[b]);
                    const auto byteOffset = static_cast<std::uintptr_t>(b * sizeof(DrawElementsIndirectCommand));
                    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT,
                                                reinterpret_cast<const void*>(byteOffset), 1, 0);
                };

                foliageMeshes_.BindAlbedoAtlas(env::bind::tex::FoliageAlbedoAtlas);
                if (locIsImpostor >= 0) glProgramUniform1i(fPid, locIsImpostor, 0);

                // LOD0 : Conifères + Feuillus
                if (locLodStage >= 0) glProgramUniform1i(fPid, locLodStage, 0);
                drawBucket(0);
                drawBucket(1);

                // Buissons/fougères (sans dither de LOD arbre)
                if (locLodStage >= 0) glProgramUniform1i(fPid, locLodStage, -1);
                drawBucket(4);

                // Rochers opaques (shader dédié Early-Z sans discard)
                {
                    foliageRockProg_->Use();
                    const GLuint rPid = foliageRockProg_->Id();
                    foliageRockProg_->Set("uWindStrength", 0.0f);
                    foliageRockProg_->Set("uArchetypeHeights", msh.archHeights);
                    foliageRockProg_->Set("uFoliageFade", fadeDist);
                    if (const GLint loc = foliageRockProg_->UniformLocation("uArchetypeFromAsset"); loc >= 0) {
                        glProgramUniform4uiv(rPid, loc, 1, &msh.fromAsset.x);
                    }
                    if (const GLint loc = foliageRockProg_->UniformLocation("uChunkOffset"); loc >= 0) {
                        const glm::vec3 zeroOff(0.0f);
                        glProgramUniform3fv(rPid, loc, 1, &zeroOff.x);
                    }
                    if (const GLint loc = foliageRockProg_->UniformLocation("uIsImpostor"); loc >= 0) {
                        glProgramUniform1i(rPid, loc, 0);
                    }
                    if (const GLint loc = foliageRockProg_->UniformLocation("uBucketCap"); loc >= 0) {
                        glProgramUniform1ui(rPid, loc, kFoliageBucketCaps[5]);
                    }
                    const auto byteOffset = static_cast<std::uintptr_t>(5u * sizeof(DrawElementsIndirectCommand));
                    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT,
                                                reinterpret_cast<const void*>(byteOffset), 1, 0);
                    foliageProg_->Use();
                }

                // LOD2 : imposteurs hémi-octaédriques + enveloppe convexe serrée 8 sommets (4 espèces)
                if (imp.indexCount > 0u) {
                    foliageMeshes_.BindImpostorAtlas(env::bind::tex::FoliageAlbedoAtlas);
                    foliageMeshes_.BindImpostorNormalAtlas(env::bind::tex::BlueNoise);
                    if (locIsImpostor >= 0) glProgramUniform1i(fPid, locIsImpostor, 1);
                    if (locLodStage >= 0) glProgramUniform1i(fPid, locLodStage, 2);
                    if (const GLint locGrid = foliageProg_->UniformLocation("uImpostorGridSize"); locGrid >= 0) {
                        glProgramUniform1i(fPid, locGrid, foliageMeshes_.ImpostorGridSize());
                    }
                    GLint locBounds = foliageProg_->UniformLocation("uImpostorBounds[0]");
                    if (locBounds < 0) locBounds = foliageProg_->UniformLocation("uImpostorBounds");
                    if (locBounds >= 0) {
                        glProgramUniform4fv(fPid, locBounds, 4, &foliageMeshes_.ImpostorBounds()[0].x);
                    }
                    GLint locHulls = foliageProg_->UniformLocation("uImpostorHulls[0]");
                    if (locHulls < 0) locHulls = foliageProg_->UniformLocation("uImpostorHulls");
                    if (locHulls >= 0) {
                        glProgramUniform2fv(fPid, locHulls, 32, &foliageMeshes_.ImpostorHulls()[0].x);
                    }
                    drawBucket(6);
                }
            }
        }

        // --- Passe anneau d'herbe dynamique centré caméra (Early-Z, zéro discard) ---
        if (drawFoliage_ && grassRingEnabled_ && grassRingCompProg_ && grassRingCompProg_->IsValid() &&
            grassRingProg_ && grassRingProg_->IsValid() && !grassRingChunks_.empty()) {
            const auto& gr0 = foliageMeshes_.GrassRingLod0();
            const auto& gr1 = foliageMeshes_.GrassRingLod1();
            if (gr0.indexCount > 0u && gr1.indexCount > 0u) {
                if (grassRingCompProg_->Generation() != grassRingCompGen_) {
                    grassRingCompGen_    = grassRingCompProg_->Generation();
                    grassRingForceDirty_ = true;
                }

                const glm::vec3 camPos = glm::vec3(ctx.environment.cameraPosition);
                const glm::vec3 camFwd = glm::normalize(glm::vec3(-ctx.environment.invView[2]));

                grassCurrKeys_.clear();
                grassCurrKeys_.reserve(grassRingChunks_.size());
                for (const GrassChunkItem& gc : grassRingChunks_) {
                    grassCurrKeys_.push_back({gc.coord.x, gc.coord.y, gc.generation});
                }

                const bool dirty = grassRingForceDirty_ ||
                                   (glm::length(camPos - grassLastCamPos_) > 1.25f) ||
                                   (glm::dot(camFwd, grassLastCamFwd_) < 0.9985f) ||
                                   (ctx.renderOriginChunk != grassLastOriginChunk_) ||
                                   (grassRingRadius_ != grassLastRadius_) ||
                                   (grassRingDensity_ != grassLastDensity_) ||
                                   (grassCurrKeys_ != grassLastChunkKeys_);

                if (dirty) {
                    std::array<DrawElementsIndirectCommand, kGrassRingBucketCount> initCmds{};
                    for (std::size_t b = 0; b < kGrassRingBucketCount; ++b) {
                        const auto& gr = foliageMeshes_.GrassRingBucket(b);
                        initCmds[b]    = {gr.indexCount, 0u, gr.firstIndex, gr.baseVertex, kGrassRingBucketBases[b]};
                    }
                    grassRingCmds_.UploadSpan(std::span<const DrawElementsIndirectCommand>(initCmds));
                    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

                    // Plans frustum normalisés pour test sphère-plan exact en compute.
                    const auto                rawPlanes = FrustumPlanes(ctx.environment.viewProj);
                    std::array<glm::vec4, 5>  normPlanes{};
                    for (std::size_t i = 0; i < 5; ++i) {
                        const float invLen = 1.0f / std::max(glm::length(glm::vec3(rawPlanes[i])), 1e-6f);
                        normPlanes[i]      = rawPlanes[i] * invLen;
                    }

                    const float lod0R = std::min(kGrassRingLod0Radius, grassRingRadius_ * 0.55f);
                    grassRingCompProg_->Use();
                    const GLuint gCid      = grassRingCompProg_->Id();
                    const GLint  locCoord  = grassRingCompProg_->UniformLocation("uChunkCoord");
                    const GLint  locOffset = grassRingCompProg_->UniformLocation("uChunkOffset");
                    const GLint  locMin    = grassRingCompProg_->UniformLocation("uCellMin");
                    const GLint  locMax    = grassRingCompProg_->UniformLocation("uCellMax");
                    const GLint  locCells  = grassRingCompProg_->UniformLocation("uCellsPerChunk");
                    const GLint  locLod    = grassRingCompProg_->UniformLocation("uLod");
                    const GLint  locParams = grassRingCompProg_->UniformLocation("uRingParams");
                    GLint        locBases  = grassRingCompProg_->UniformLocation("uBucketBase[0]");
                    if (locBases < 0) locBases = grassRingCompProg_->UniformLocation("uBucketBase");
                    GLint        locCaps   = grassRingCompProg_->UniformLocation("uBucketCap[0]");
                    if (locCaps < 0) locCaps = grassRingCompProg_->UniformLocation("uBucketCap");
                    GLint        locPlanes = grassRingCompProg_->UniformLocation("uFrustumPlanes[0]");
                    if (locPlanes < 0) locPlanes = grassRingCompProg_->UniformLocation("uFrustumPlanes");
                    const GLint  locGUseHiz    = grassRingCompProg_->UniformLocation("uUseHiz");
                    const GLint  locGHizSize   = grassRingCompProg_->UniformLocation("uHizSize");
                    const GLint  locGHizMaxMip = grassRingCompProg_->UniformLocation("uHizMaxMip");

                    if (locBases >= 0) {
                        glProgramUniform1uiv(gCid, locBases, static_cast<GLsizei>(kGrassRingBucketCount),
                                             kGrassRingBucketBases.data());
                    }
                    if (locCaps >= 0) {
                        glProgramUniform1uiv(gCid, locCaps, static_cast<GLsizei>(kGrassRingBucketCount),
                                             kGrassRingBucketCaps.data());
                    }
                    if (locParams >= 0) {
                        const glm::vec4 rParams(lod0R, grassRingRadius_, grassRingDensity_, 1350.0f);
                        glProgramUniform4fv(gCid, locParams, 1, &rParams.x);
                    }
                    if (locPlanes >= 0) {
                        glProgramUniform4fv(gCid, locPlanes, 5, &normPlanes[0].x);
                    }
                    if (locGUseHiz >= 0) glProgramUniform1i(gCid, locGUseHiz, hizBuiltThisFrame ? 1 : 0);
                    if (locGHizSize >= 0) {
                        glProgramUniform2f(gCid, locGHizSize, static_cast<float>(kTerrainHizWidth),
                                           static_cast<float>(kTerrainHizHeight));
                    }
                    if (locGHizMaxMip >= 0) glProgramUniform1i(gCid, locGHizMaxMip, kTerrainHizLevels - 1);
                    if (hizBuiltThisFrame) terrainHiz_.BindUnit(env::bind::tex::CloudDetailNoise);

                    grassRingInstances_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances);
                    grassRingCmds_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds);

                    const int   lodCells[2]  = {kGrassRingCellsLod0, kGrassRingCellsLod1};
                    const float lodRadii[2]  = {lod0R * 1.15f + 4.0f, grassRingRadius_ * 1.12f + 4.0f};

                    for (const GrassChunkItem& gc : grassRingChunks_) {
                        if (!ctx.registry.valid(gc.entity)) continue;
                        const auto* res = ctx.registry.try_get<ChunkGpuResources>(gc.entity);
                        if (!res || res->heightNormalTex == 0 || res->biomeHydroTex == 0) continue;

                        glBindTextureUnit(env::bind::tex::HeightNormal, res->heightNormalTex);
                        glBindTextureUnit(env::bind::tex::BiomeHydro, res->biomeHydroTex);
                        if (locCoord >= 0) glProgramUniform2iv(gCid, locCoord, 1, &gc.coord.x);
                        if (locOffset >= 0) glProgramUniform3fv(gCid, locOffset, 1, &gc.offset.x);

                        for (int lod = 0; lod < 2; ++lod) {
                            const int   cpc      = lodCells[lod];
                            const float cellSize = kChunkSizeMeters / static_cast<float>(cpc);
                            const float rad      = lodRadii[lod];
                            const int   minX = std::clamp(
                                static_cast<int>(std::floor((camPos.x - rad - gc.offset.x) / cellSize)), 0, cpc);
                            const int   maxX = std::clamp(
                                static_cast<int>(std::ceil((camPos.x + rad - gc.offset.x) / cellSize)), 0, cpc);
                            const int   minZ = std::clamp(
                                static_cast<int>(std::floor((camPos.z - rad - gc.offset.z) / cellSize)), 0, cpc);
                            const int   maxZ = std::clamp(
                                static_cast<int>(std::ceil((camPos.z + rad - gc.offset.z) / cellSize)), 0, cpc);
                            if (minX >= maxX || minZ >= maxZ) continue;

                            const glm::ivec2 cMin(minX, minZ);
                            const glm::ivec2 cMax(maxX, maxZ);
                            if (locMin >= 0) glProgramUniform2iv(gCid, locMin, 1, &cMin.x);
                            if (locMax >= 0) glProgramUniform2iv(gCid, locMax, 1, &cMax.x);
                            if (locCells >= 0) glProgramUniform1i(gCid, locCells, cpc);
                            if (locLod >= 0) glProgramUniform1i(gCid, locLod, lod);

                            glDispatchCompute(static_cast<GLuint>((maxX - minX + 7) / 8),
                                              static_cast<GLuint>((maxZ - minZ + 7) / 8), 1u);
                        }
                    }

                    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

                    grassLastCamPos_      = camPos;
                    grassLastCamFwd_      = camFwd;
                    grassLastOriginChunk_ = ctx.renderOriginChunk;
                    grassLastRadius_      = grassRingRadius_;
                    grassLastDensity_     = grassRingDensity_;
                    grassLastChunkKeys_   = grassCurrKeys_;
                    grassRingForceDirty_  = false;
                }

                // 1 seul appel glMultiDrawElementsIndirect (4 espèces LOD0 + LOD1), zéro discard, Early-Z actif
                const float lod0R = std::min(kGrassRingLod0Radius, grassRingRadius_ * 0.55f);
                const glm::vec4 fadeParams(lod0R * 0.50f, lod0R * 0.92f, 14.0f, 28.0f);
                glDisable(GL_CULL_FACE);
                grassRingProg_->Use();
                const GLuint gPid = grassRingProg_->Id();
                grassRingProg_->Set("uWindStrength", SharedLighting().windStrength);
                grassRingProg_->Set("uGrassFadeParams", fadeParams);
                GLint locGBases = grassRingProg_->UniformLocation("uBucketBase[0]");
                if (locGBases < 0) locGBases = grassRingProg_->UniformLocation("uBucketBase");
                GLint locGCaps  = grassRingProg_->UniformLocation("uBucketCap[0]");
                if (locGCaps < 0) locGCaps = grassRingProg_->UniformLocation("uBucketCap");
                if (locGBases >= 0) {
                    glProgramUniform1uiv(gPid, locGBases, static_cast<GLsizei>(kGrassRingBucketCount),
                                         kGrassRingBucketBases.data());
                }
                if (locGCaps >= 0) {
                    glProgramUniform1uiv(gPid, locGCaps, static_cast<GLsizei>(kGrassRingBucketCount),
                                         kGrassRingBucketCaps.data());
                }
                grassRingInstances_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances);
                foliageMeshes_.Vao().Bind();
                grassRingCmds_.Bind(GL_DRAW_INDIRECT_BUFFER);
                glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr,
                                            static_cast<GLsizei>(kGrassRingBucketCount), 0);
            }
        }

        // Restauration (le core remet aussi l'état à zéro, mais pas GL_FRAMEBUFFER_SRGB).
        glDisable(GL_FRAMEBUFFER_SRGB);
        glDisable(GL_CULL_FACE);
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        glBindVertexArray(0);
    }

    void Shutdown(EngineContext& ctx) override {
        for (std::string_view key : {bb::GBufferAlbedo, bb::GBufferNormal, bb::GBufferMaterial, bb::GBufferVelocity,
                                     bb::GBufferDepth})
            ctx.blackboard.UnpublishIfProducer(key, kProducer);
        gbuffer_.Destroy();
        for (TerrainGrid& g : terrainGrids_) g = TerrainGrid{};
        horizonGrid_ = TerrainGrid{};
        caveVao_.Destroy();
        foliageMeshes_.Destroy();
        SharedLighting().foliageMeshes = {};
        terrainMaterials_.Destroy();
        foliageVisibleInstances_.Destroy();
        foliageVisibleCmds_.Destroy();
        grassRingInstances_.Destroy();
        grassRingCmds_.Destroy();
        terrainHiz_.Destroy();
        materialUbo_.Destroy();
        terrainLodCache_.clear();
        terrainProg_ = terrainPortalProg_ = horizonProg_ = caveProg_ = foliageProg_ = foliageCullProg_ = nullptr;
        terrainHizProg_ = grassRingCompProg_ = grassRingProg_ = nullptr;
    }

    void OnGui(EngineContext&) override {
        ImGui::Text("Chunks dessines : %d (hors champ : %d) | Cavernes 3D : %d | Vegetation : %d",
                    chunksDrawn_, chunksCulled_, caveChunksDrawn_, foliageChunksDrawn_);
        ImGui::Text("G-Buffer : %d x %d", gbuffer_.Width(), gbuffer_.Height());
        ImGui::Checkbox("Auto-echelle (>1440p -> 0.75)", &autoResolutionScale_);
        if (ImGui::SliderFloat("Echelle de resolution", &resolutionScale_, 0.25f, 1.0f, "%.2f")) {
            autoResolutionScale_ = false;
        }
        ImGui::Checkbox("Terrain", &drawTerrain_);
        ImGui::SameLine();
        ImGui::Checkbox("Horizon montagnes 32 km (clipmap)", &drawHorizon_);
        ImGui::SameLine();
        ImGui::Checkbox("Cavernes 3D", &drawCaves_);
        ImGui::SameLine();
        ImGui::Checkbox("Vegetation", &drawFoliage_);
        ImGui::SameLine();
        ImGui::Checkbox("Wireframe", &wireframe_);
        ImGui::Checkbox("Masquer chunk mock si Dev 1 actif", &SharedLighting().hideMockWhenWorldReady);
        ImGui::SliderInt("Resolution grille terrain", &terrainGridResolution_, 16, 256);
        ImGui::SetItemTooltip("Quads par cote au LOD 0 (256 = 1 quad par texel). LOD n = resolution / 2^n.");
        ImGui::DragFloat3("Distances LOD terrain", lodDistances_, 4.0f, 16.0f, 8192.0f, "%.0f m");
        ImGui::SliderFloat("Profondeur des jupes", &skirtDepth_, 0.0f, 50.0f, "%.1f m");
        ImGui::SliderFloat("Distance vegetation", &foliageDrawDistance_, 32.0f, 4608.0f, "%.0f m");
        ImGui::SliderFloat("Distance imposteurs (LOD0 -> 2D)", &foliageImpostorDistance_, 90.0f, 500.0f, "%.0f m");
        ImGui::Checkbox("Occlusion Hi-Z terrain", &hizOcclusionEnabled_);
        ImGui::SliderFloat("Force du vent (vegetation)", &SharedLighting().windStrength, 0.0f, 4.0f);
        if (ImGui::Checkbox("Herbe dynamique (anneau Early-Z)", &grassRingEnabled_)) {
            grassRingForceDirty_ = true;
        }
        ImGui::SliderFloat("Portee herbe", &grassRingRadius_, 40.0f, 240.0f, "%.0f m");
        ImGui::SliderFloat("Densite herbe", &grassRingDensity_, 0.1f, 2.0f, "%.2f");

        ImGui::SeparatorText("Terrain PBR (assets/terrain/packed/)");
        ImGui::Checkbox("Textures terrain PBR", &useTerrainTextures_);
        ImGui::SameLine();
        if (ImGui::Button("Recharger textures terrain")) terrainMaterials_.Reload();
        int texResIdx = terrainMaterials_.MaxResolution() >= 2048 ? 1 : 0;
        const char* kTexResLabels[2] = {"1024x1024 (Rapide / ~96 Mio)", "2048x2048 (Origine / ~384 Mio)"};
        if (ImGui::Combo("Resolution terrain PBR", &texResIdx, kTexResLabels, 2)) {
            terrainMaterials_.SetMaxResolution(texResIdx == 1 ? 2048 : 1024);
            terrainMaterials_.Reload();
        }
        ImGui::TextDisabled("%s", terrainMaterials_.StatusMessage().c_str());
        ImGui::SliderFloat("Taille tuile terrain", &terrainTileScale_, 2.0f, 32.0f, "%.1f m");
        ImGui::SliderFloat("Force normal map terrain", &terrainNormalStrength_, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Height-blend terrain", &terrainHeightBlend_, 0.04f, 0.70f, "%.2f");

        ImGui::SeparatorText("Assets vegetation (assets/foliage/)");
        if (ImGui::Button("Recharger assets (.obj / .tga)")) {
            foliageMeshes_.Reload();
            PublishFoliageMeshes();
        }
        ImGui::SameLine();
        ImGui::TextDisabled("%s", foliageMeshes_.HasCustomAtlas() ? "Atlas .tga actif" : "Atlas repli 1x1");
        for (std::size_t a = 0; a < kFoliageArchetypeCount; ++a) {
            const auto& r = foliageMeshes_.Range(static_cast<FoliageArchetype>(a));
            ImGui::BulletText("%.*s : %s (%u tris, H=%.2f m)",
                              static_cast<int>(kFoliageArchetypeNames[a].size()), kFoliageArchetypeNames[a].data(),
                              r.sourceLabel.c_str(), r.indexCount / 3u, r.meshHeight);
        }
        const auto& impR = foliageMeshes_.RangeLod2(FoliageArchetype::Tree);
        ImGui::BulletText("Imposteur LOD2 : %s (%dx%d vues, %u tris / arbre)",
                          foliageMeshes_.HasOctahedralImpostor() ? "Hemi-octaedrique + normal/AO" : "Fallback",
                          foliageMeshes_.ImpostorGridSize(), foliageMeshes_.ImpostorGridSize(),
                          impR.indexCount / 3u);

        ImGui::SeparatorText("Neige (quantite : panneau Celestial)");
        ImGui::DragFloat("Premieres neiges", &snowLineFirst_, 1.0f, -500.0f, 9000.0f, "%.0f m");
        ImGui::SetItemTooltip("Altitude de la limite des neiges quand il commence a neiger.");
        ImGui::DragFloat("Neige maximale", &snowLineFull_, 1.0f, -500.0f, 9000.0f, "%.0f m");
        ImGui::SetItemTooltip("Altitude atteinte par la limite des neiges quand la neige meteo vaut 1.");
        ImGui::SliderFloat("Transition", &snowTransition_, 0.5f, 100.0f, "%.1f m", ImGuiSliderFlags_Logarithmic);
        ImGui::DragFloat("Neiges eternelles", &permanentSnowAltitude_, 10.0f, 100.0f, 9000.0f, "%.0f m");
        ImGui::SetItemTooltip("Altitude au-dessus de laquelle la neige persiste meme par temps clair.");
    }

private:
    struct GrassChunkItem {
        entt::entity  entity = entt::null;
        glm::ivec2    coord{0};
        glm::vec3     offset{0.0f};
        std::uint32_t generation = 0;
    };

    struct GrassChunkKey {
        std::int32_t  x          = 0;
        std::int32_t  y          = 0;
        std::uint32_t generation = 0;
        bool operator==(const GrassChunkKey& o) const noexcept {
            return x == o.x && y == o.y && generation == o.generation;
        }
    };

    struct DrawItem {
        entt::entity entity = entt::null;
        glm::vec3    offset{0.0f};
        float        dist    = 0.0f;
        int          lod     = 0;
        bool         cave    = false;
        bool         foliage = false;
    };

    GLsizei ScaledSize(int viewportPixels) const {
        return std::max(1, static_cast<GLsizei>(static_cast<float>(viewportPixels) * resolutionScale_ + 0.5f));
    }

    void PublishFoliageMeshes() {
        const auto& rGrass  = foliageMeshes_.Range(FoliageArchetype::Grass);
        const auto& rShrub  = foliageMeshes_.Range(FoliageArchetype::Shrub);
        const auto& rTree   = foliageMeshes_.Range(FoliageArchetype::Tree);
        const auto& rRock   = foliageMeshes_.Range(FoliageArchetype::Rock);
        const auto& l1Grass = foliageMeshes_.RangeLod1(FoliageArchetype::Grass);
        const auto& l1Shrub = foliageMeshes_.RangeLod1(FoliageArchetype::Shrub);
        const auto& l1Tree  = foliageMeshes_.RangeLod1(FoliageArchetype::Tree);
        const auto& l1Rock  = foliageMeshes_.RangeLod1(FoliageArchetype::Rock);
        const auto& l2Tree  = foliageMeshes_.RangeLod2(FoliageArchetype::Tree);
        const auto& con0    = foliageMeshes_.ConiferLod0();
        const auto& conPrx  = foliageMeshes_.ConiferShadowProxy();
        const auto& brdPrx  = foliageMeshes_.BroadShadowProxy();

        auto& dst            = SharedLighting().foliageMeshes;
        dst.vao              = foliageMeshes_.Vao().Id();
        dst.albedoAtlasTex   = foliageMeshes_.AlbedoAtlasId();
        dst.indexCounts      = {rGrass.indexCount, rShrub.indexCount, rTree.indexCount, rRock.indexCount};
        dst.firstIndices     = {rGrass.firstIndex, rShrub.firstIndex, rTree.firstIndex, rRock.firstIndex};
        dst.baseVertices     = {rGrass.baseVertex, rShrub.baseVertex, rTree.baseVertex, rRock.baseVertex};
        dst.indexCountsLod1  = {l1Grass.indexCount, l1Shrub.indexCount, l1Tree.indexCount, l1Rock.indexCount};
        dst.firstIndicesLod1 = {l1Grass.firstIndex, l1Shrub.firstIndex, l1Tree.firstIndex, l1Rock.firstIndex};
        dst.baseVerticesLod1 = {l1Grass.baseVertex, l1Shrub.baseVertex, l1Tree.baseVertex, l1Rock.baseVertex};
        dst.indexCountsLod2  = {0u, 0u, l2Tree.indexCount, 0u};
        dst.firstIndicesLod2 = {0u, 0u, l2Tree.firstIndex, 0u};
        dst.baseVerticesLod2 = {0, 0, l2Tree.baseVertex, 0};
        dst.coniferLod0IndexCount  = con0.indexCount;
        dst.coniferLod0FirstIndex  = con0.firstIndex;
        dst.coniferLod0BaseVertex  = con0.baseVertex;
        dst.coniferProxyIndexCount = conPrx.indexCount;
        dst.coniferProxyFirstIndex = conPrx.firstIndex;
        dst.coniferProxyBaseVertex = conPrx.baseVertex;
        dst.broadProxyIndexCount   = brdPrx.indexCount;
        dst.broadProxyFirstIndex   = brdPrx.firstIndex;
        dst.broadProxyBaseVertex   = brdPrx.baseVertex;
        dst.archHeights      = {rGrass.meshHeight, rShrub.meshHeight, rTree.meshHeight, rRock.meshHeight};
        dst.fromAsset        = {rGrass.fromAsset ? 1u : 0u, rShrub.fromAsset ? 1u : 0u,
                                rTree.fromAsset ? 1u : 0u, rRock.fromAsset ? 1u : 0u};
        dst.valid            = (dst.vao != 0);
    }

    void Publish(EngineContext& ctx) {
        ctx.blackboard.PublishTexture(bb::GBufferAlbedo,   gbuffer_.Color(0), kProducer);
        ctx.blackboard.PublishTexture(bb::GBufferNormal,   gbuffer_.Color(1), kProducer);
        ctx.blackboard.PublishTexture(bb::GBufferMaterial, gbuffer_.Color(2), kProducer);
        ctx.blackboard.PublishTexture(bb::GBufferVelocity, gbuffer_.Color(3), kProducer);
        ctx.blackboard.PublishTexture(bb::GBufferDepth,    gbuffer_.Depth(),  kProducer);
    }

    void RebuildTerrainGrids() {
        static constexpr const char* kNames[kLodCount] = {"gpass.terrainLod0", "gpass.terrainLod1",
                                                          "gpass.terrainLod2", "gpass.terrainLod3"};
        for (int lod = 0; lod < kLodCount; ++lod)
            BuildTerrainGrid(terrainGrids_[static_cast<std::size_t>(lod)], std::max(8, terrainGridResolution_ >> lod),
                             kNames[lod]);
        builtGridResolution_ = terrainGridResolution_;
    }

    /// Ressources du chunk, ou nullptr si l'entité a disparu entre Update et Render.
    static const ChunkGpuResources* Resources(EngineContext& ctx, const DrawItem& item) {
        if (!ctx.registry.valid(item.entity)) return nullptr;
        return ctx.registry.try_get<ChunkGpuResources>(item.entity);
    }

    gpu::ShaderProgram*                    terrainProg_       = nullptr;
    gpu::ShaderProgram*                    terrainPortalProg_ = nullptr;
    gpu::ShaderProgram*                    horizonProg_       = nullptr;
    gpu::ShaderProgram*                    caveProg_          = nullptr;
    gpu::ShaderProgram*                    foliageProg_       = nullptr;
    gpu::ShaderProgram*                    foliageRockProg_   = nullptr;
    gpu::ShaderProgram*                    foliageCullProg_   = nullptr;
    gpu::ShaderProgram*                    terrainHizProg_    = nullptr;
    gpu::ShaderProgram*                    grassRingCompProg_ = nullptr;
    gpu::ShaderProgram*                    grassRingProg_     = nullptr;
    gpu::Framebuffer                       gbuffer_;
    gpu::Texture2D                         terrainHiz_;
    std::array<TerrainGrid, kLodCount>     terrainGrids_;
    TerrainGrid                            horizonGrid_;
    glm::ivec2                             horizonCenterChunk_{0};
    std::array<float, kHorizonSectors>     horizonSectorRadius_{};
    gpu::VertexArray                       caveVao_;
    FoliageMeshLibrary                     foliageMeshes_;
    TerrainMaterialLibrary                 terrainMaterials_;
    gpu::GpuBuffer                         foliageVisibleInstances_;
    gpu::GpuBuffer                         foliageVisibleCmds_;
    gpu::GpuBuffer                         grassRingInstances_;
    gpu::GpuBuffer                         grassRingCmds_;
    gpu::GpuBuffer                         materialUbo_;
    std::vector<DrawItem>                  drawList_;
    std::unordered_map<entt::entity, int>  terrainLodCache_;
    std::vector<const DrawItem*>           foliageItems_;
    std::vector<GrassChunkItem>            grassRingChunks_;
    std::vector<GrassChunkKey>             grassCurrKeys_;
    std::vector<GrassChunkKey>             grassLastChunkKeys_;
    glm::vec3                              grassLastCamPos_{0.0f};
    glm::vec3                              grassLastCamFwd_{0.0f, 0.0f, -1.0f};
    glm::ivec2                             grassLastOriginChunk_{0};
    float                                  grassLastRadius_     = 0.0f;
    float                                  grassLastDensity_    = 0.0f;
    std::uint32_t                          grassRingCompGen_    = 0;
    bool                                   grassRingForceDirty_ = true;
    int                                    builtGridResolution_ = 0;
    int                                    chunksDrawn_         = 0;
    int                                    caveChunksDrawn_     = 0;
    int                                    foliageChunksDrawn_  = 0;
    int                                    chunksCulled_        = 0;

    // Paramètres (OnGui)
    bool  autoResolutionScale_   = false;
    float resolutionScale_       = 1.0f;
    bool  drawTerrain_           = true;
    bool  drawHorizon_           = true;
    bool  drawCaves_             = true;
    bool  drawFoliage_           = true;
    bool  wireframe_             = false;
    int   terrainGridResolution_ = 128;
    float lodDistances_[3]       = {384.0f, 1024.0f, 2560.0f};
    float skirtDepth_            = 28.0f;
    float foliageDrawDistance_     = 3600.0f;
    float foliageImpostorDistance_ = 190.0f;
    bool  hizOcclusionEnabled_     = true;
    bool  grassRingEnabled_      = true;
    float grassRingRadius_       = 110.0f;
    float grassRingDensity_      = 1.0f;
    bool  useTerrainTextures_    = true;
    float terrainTileScale_      = 10.0f;
    float terrainNormalStrength_ = 0.85f;
    float terrainHeightBlend_    = 0.28f;
    // Neige : valeurs adaptées au mock (sommet de la colline ≈ 72 m) ; à régler pour le terrain de Dev 1.
    float snowLineFirst_         = 60.0f;
    float snowLineFull_          = -10.0f;
    float snowTransition_        = 4.0f;
    float permanentSnowAltitude_ = 1400.0f;
};

}  // namespace
REGISTER_SYSTEM(DeferredGPassSystem, PassStage::GBufferPass);
}  // namespace env::render

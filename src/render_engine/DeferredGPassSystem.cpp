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
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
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

constexpr std::string_view kProducer = "DeferredGPassSystem";
constexpr int              kLodCount = 4;
/// Nombre maximal de chunks de végétation tirés par frame via le tampon de commandes patchées.
constexpr std::size_t      kMaxFoliageChunksPerFrame = 256;
/// Marge verticale (m) ajoutée à l'AABB d'un chunk pour la végétation (grands arbres).
constexpr float            kFoliageHeightMargin = 20.0f;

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
        caveProg_         = &ctx.shaders.LoadGraphics("render.gbuffer_cave", "render/gbuffer_cave.vert",
                                                        "render/gbuffer_cave.frag");
        foliageProg_      = &ctx.shaders.LoadGraphics("render.gbuffer_foliage", "render/gbuffer_foliage.vert",
                                                        "render/gbuffer_foliage.frag");
        foliagePatchProg_ = &ctx.shaders.LoadCompute("render.foliage_indirect_patch",
                                                       "render/foliage_indirect_patch.comp");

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

        foliagePatchedCmds_.Create(
            static_cast<GLsizeiptr>(kMaxFoliageChunksPerFrame * kFoliageArchetypeCount *
                                    sizeof(DrawElementsIndirectCommand)),
            0, nullptr, "gpass.foliagePatchedCmds");
        materialUbo_.Create(sizeof(MaterialParamsUbo), GL_DYNAMIC_STORAGE_BIT, nullptr, "gpass.materialParams");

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
        // --- Taille du G-Buffer : les ids de texture changent à chaque réallocation -> republier ---
        if (gbuffer_.Resize(ScaledSize(ctx.viewportSize.x), ScaledSize(ctx.viewportSize.y))) Publish(ctx);

        // --- Chunks visibles + niveau de détail (CPU uniquement) ---
        drawList_.clear();
        chunksCulled_ = 0;
        const auto      planes = FrustumPlanes(ctx.environment.viewProj);
        const glm::vec3 cam    = glm::vec3(ctx.environment.cameraPosition);

        const bool skipMock = SharedLighting().hideMockWhenWorldReady && HasReadyWorldChunks(ctx.registry);
        auto view = ctx.registry.view<const ChunkCoordComponent, const ChunkStateComponent, const ChunkGpuResources>();
        for (const entt::entity e : view) {
            if (skipMock && ctx.registry.all_of<MockChunkTag>(e)) continue;
            const auto& [coord, state, res] = view.get(e);
            if (state.state == ChunkState::Evicting) continue;
            if ((state.readyMask & ChunkReady::HeightNormal) == 0 || res.heightNormalTex == 0) continue;

            const glm::vec3 offset = ChunkOriginRelative(coord.coord, ctx.renderOriginChunk);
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
            int lod = 0;
            while (lod < kLodCount - 1 && dist > lodDistances_[lod]) ++lod;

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
                const GLint  locTerrainOffset = glGetUniformLocation(tPid, "uChunkOffset");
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
            const GLint  locCaveOffset = glGetUniformLocation(cPid, "uChunkOffset");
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

        // --- Passe végétation ---
        if (drawFoliage_ && foliageProg_->IsValid() && foliagePatchProg_ && foliagePatchProg_->IsValid()) {
            const auto& msh = SharedLighting().foliageMeshes;

            foliageItems_.clear();
            for (const DrawItem& item : drawList_) {
                if (!item.foliage) continue;
                const ChunkGpuResources* res = Resources(ctx, item);
                if (!res || res->foliageInstanceSSBO == 0 || res->foliageIndirectCmdBuffer == 0 ||
                    res->foliageCommandCount == 0) {
                    continue;
                }
                foliageItems_.push_back(&item);
                if (foliageItems_.size() >= kMaxFoliageChunksPerFrame) break;
            }

            if (!foliageItems_.empty()) {
                std::size_t lod1Start = foliageItems_.size();
                for (std::size_t k = 0; k < foliageItems_.size(); ++k) {
                    if (foliageItems_[k]->dist > foliageLodDistance_) {
                        lod1Start = k;
                        break;
                    }
                }

                // 1. Passe compute de patch sur SSBO_FoliageVisible : LOD0 proche, LOD1 lointain
                foliagePatchProg_->Use();
                const GLuint pPid       = foliagePatchProg_->Id();
                const GLint  locCounts  = foliagePatchProg_->UniformLocation("uMeshIndexCount");
                const GLint  locFirsts  = foliagePatchProg_->UniformLocation("uMeshFirstIndex");
                const GLint  locBases   = foliagePatchProg_->UniformLocation("uMeshBaseVertex");
                const GLint  locDstOff  = foliagePatchProg_->UniformLocation("uDstCmdOffset");
                const GLint  locSrcCnt  = foliagePatchProg_->UniformLocation("uSrcCmdCount");
                foliagePatchedCmds_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageVisible);

                auto dispatchPatchRange = [&](std::size_t begin, std::size_t end, const glm::uvec4& counts,
                                              const glm::uvec4& firsts, const glm::ivec4& bases) {
                    if (begin >= end) return;
                    if (locCounts >= 0) glProgramUniform4uiv(pPid, locCounts, 1, &counts.x);
                    if (locFirsts >= 0) glProgramUniform4uiv(pPid, locFirsts, 1, &firsts.x);
                    if (locBases >= 0) glProgramUniform4iv(pPid, locBases, 1, &bases.x);
                    for (std::size_t k = begin; k < end; ++k) {
                        const ChunkGpuResources* res = Resources(ctx, *foliageItems_[k]);
                        if (!res) continue;
                        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds,
                                         res->foliageIndirectCmdBuffer);
                        if (locDstOff >= 0) {
                            glProgramUniform1ui(pPid, locDstOff, static_cast<GLuint>(k * kFoliageArchetypeCount));
                        }
                        if (locSrcCnt >= 0) {
                            glProgramUniform1ui(pPid, locSrcCnt,
                                                std::min<GLuint>(res->foliageCommandCount, kFoliageArchetypeCount));
                        }
                        glDispatchCompute(1u, 1u, 1u);
                    }
                };
                dispatchPatchRange(0, lod1Start, msh.indexCounts, msh.firstIndices, msh.baseVertices);
                dispatchPatchRange(lod1Start, foliageItems_.size(), msh.indexCountsLod1, msh.firstIndicesLod1,
                                   msh.baseVerticesLod1);
                glMemoryBarrier(GL_COMMAND_BARRIER_BIT);

                // 2. Tirage G-Buffer instancié (sans culling dos pour les brins d'herbe simple face)
                glDisable(GL_CULL_FACE);
                const float     grassEnd   = std::max(foliageLodDistance_ - 8.0f, 32.0f);
                const float     grassStart = std::min(foliageLodDistance_ * 0.62f, grassEnd - 16.0f);
                const float     farEnd     = std::max(grassEnd + 40.0f, std::min(760.0f, foliageDrawDistance_ - 40.0f));
                const float     farStart   = std::min(580.0f, farEnd * 0.76f);
                const glm::vec4 fadeDist(grassStart, grassEnd, farStart, farEnd);
                SharedLighting().foliageMeshes.fadeDistances = fadeDist;

                foliageProg_->Use();
                foliageProg_->Set("uWindStrength", windStrength_);
                foliageProg_->Set("uArchetypeHeights", msh.archHeights);
                foliageProg_->Set("uFoliageFade", fadeDist);
                const GLuint fPid = foliageProg_->Id();
                if (const GLint loc = foliageProg_->UniformLocation("uArchetypeFromAsset"); loc >= 0) {
                    glProgramUniform4uiv(fPid, loc, 1, &msh.fromAsset.x);
                }
                const GLint locFoliageOffset = foliageProg_->UniformLocation("uChunkOffset");

                foliageMeshes_.BindAlbedoAtlas(env::bind::tex::FoliageAlbedoAtlas);
                foliageMeshes_.Vao().Bind();
                foliagePatchedCmds_.Bind(GL_DRAW_INDIRECT_BUFFER);

                const std::size_t lod1FirstArch = (msh.indexCountsLod1.x == 0u) ? 1u : 0u;
                for (std::size_t k = 0; k < foliageItems_.size(); ++k) {
                    const DrawItem*          item = foliageItems_[k];
                    const ChunkGpuResources* res  = Resources(ctx, *item);
                    if (!res) continue;
                    if (locFoliageOffset >= 0) glProgramUniform3fv(fPid, locFoliageOffset, 1, &item->offset.x);
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances,
                                     res->foliageInstanceSSBO);
                    const std::size_t firstArch = (k >= lod1Start) ? lod1FirstArch : 0u;
                    const GLsizei     drawCount = static_cast<GLsizei>(kFoliageArchetypeCount - firstArch);
                    const auto        byteOffset = static_cast<std::uintptr_t>(
                        (k * kFoliageArchetypeCount + firstArch) * sizeof(DrawElementsIndirectCommand));
                    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT,
                                                reinterpret_cast<const void*>(byteOffset), drawCount, 0);
                    ++foliageChunksDrawn_;
                }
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
        caveVao_.Destroy();
        foliageMeshes_.Destroy();
        SharedLighting().foliageMeshes = {};
        terrainMaterials_.Destroy();
        foliagePatchedCmds_.Destroy();
        materialUbo_.Destroy();
        terrainProg_ = terrainPortalProg_ = caveProg_ = foliageProg_ = foliagePatchProg_ = nullptr;
    }

    void OnGui(EngineContext&) override {
        ImGui::Text("Chunks dessines : %d (hors champ : %d) | Cavernes 3D : %d | Vegetation : %d",
                    chunksDrawn_, chunksCulled_, caveChunksDrawn_, foliageChunksDrawn_);
        ImGui::Text("G-Buffer : %d x %d", gbuffer_.Width(), gbuffer_.Height());
        ImGui::SliderFloat("Echelle de resolution", &resolutionScale_, 0.25f, 1.0f, "%.2f");
        ImGui::Checkbox("Terrain", &drawTerrain_);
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
        ImGui::SliderFloat("Distance vegetation", &foliageDrawDistance_, 32.0f, 4096.0f, "%.0f m");
        ImGui::SliderFloat("Distance LOD vegetation", &foliageLodDistance_, 40.0f, 512.0f, "%.0f m");
        ImGui::SliderFloat("Force du vent (vegetation)", &windStrength_, 0.0f, 4.0f);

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

        auto& dst            = SharedLighting().foliageMeshes;
        dst.vao              = foliageMeshes_.Vao().Id();
        dst.indexCounts      = {rGrass.indexCount, rShrub.indexCount, rTree.indexCount, rRock.indexCount};
        dst.firstIndices     = {rGrass.firstIndex, rShrub.firstIndex, rTree.firstIndex, rRock.firstIndex};
        dst.baseVertices     = {rGrass.baseVertex, rShrub.baseVertex, rTree.baseVertex, rRock.baseVertex};
        dst.indexCountsLod1  = {l1Grass.indexCount, l1Shrub.indexCount, l1Tree.indexCount, l1Rock.indexCount};
        dst.firstIndicesLod1 = {l1Grass.firstIndex, l1Shrub.firstIndex, l1Tree.firstIndex, l1Rock.firstIndex};
        dst.baseVerticesLod1 = {l1Grass.baseVertex, l1Shrub.baseVertex, l1Tree.baseVertex, l1Rock.baseVertex};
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
    gpu::ShaderProgram*                    caveProg_          = nullptr;
    gpu::ShaderProgram*                    foliageProg_       = nullptr;
    gpu::ShaderProgram*                    foliagePatchProg_  = nullptr;
    gpu::Framebuffer                       gbuffer_;
    std::array<TerrainGrid, kLodCount>     terrainGrids_;
    gpu::VertexArray                       caveVao_;
    FoliageMeshLibrary                     foliageMeshes_;
    TerrainMaterialLibrary                 terrainMaterials_;
    gpu::GpuBuffer                         foliagePatchedCmds_;
    gpu::GpuBuffer                         materialUbo_;
    std::vector<DrawItem>                  drawList_;
    std::vector<const DrawItem*>           foliageItems_;
    int                                    builtGridResolution_ = 0;
    int                                    chunksDrawn_         = 0;
    int                                    caveChunksDrawn_     = 0;
    int                                    foliageChunksDrawn_  = 0;
    int                                    chunksCulled_        = 0;

    // Paramètres (OnGui)
    float resolutionScale_       = 1.0f;
    bool  drawTerrain_           = true;
    bool  drawCaves_             = true;
    bool  drawFoliage_           = true;
    bool  wireframe_             = false;
    int   terrainGridResolution_ = 128;
    float lodDistances_[3]       = {256.0f, 768.0f, 2048.0f};
    float skirtDepth_            = 8.0f;
    float foliageDrawDistance_   = 960.0f;
    float foliageLodDistance_    = 210.0f;
    float windStrength_          = 1.0f;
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

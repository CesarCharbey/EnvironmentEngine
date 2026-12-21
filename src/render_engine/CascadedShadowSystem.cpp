// =============================================================================
//  src/render_engine/CascadedShadowSystem.cpp                         [DEV 2]
//  Stage : LightingWater (ordre -12, avant VoxelIlluminationSystem)
//
//  Rôle : Shadow Maps en Cascades (CSM) haute résolution (3 × 2048², DEPTH32F)
//  couvrant terrain ET végétation (arbres, buissons, rochers, herbe proche) sur
//  les 500 premiers mètres, avec stabilisation par texel snapping en espace monde
//  absolu (zéro scintillement) et synchronisation complète du vent végétation.
//
//  RÈGLE : ce fichier n'inclut jamais src/world_engine/ (vérifié au build).
// =============================================================================
#include <imgui.h>
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <entt/entt.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "contracts/GpuBindings.hpp"
#include "core/SystemRegistry.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "render_engine/LightingShared.hpp"

namespace env::render {
namespace {

constexpr int           kCascadeCount            = 3;
constexpr float         kZPullBack               = 480.0f;  ///< marge amont pour arbres/falaises hors frustum côté soleil
constexpr float         kSkirtDepth              = 8.0f;
constexpr float         kFoliageHeightMargin     = 32.0f;
constexpr std::size_t   kMaxFoliageChunksPerFrame = 256;

struct TerrainGrid {
    gpu::GpuBuffer   vertices;
    gpu::GpuBuffer   indices;
    gpu::VertexArray vao;
    GLsizei          indexCount = 0;
};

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
            idx.insert(idx.end(), {a, c, b, b, c, d});
        }

    auto addSkirt = [&](auto edgeVertex, bool flip) {
        const auto base = static_cast<std::uint32_t>(v.size());
        for (int k = 0; k <= res; ++k) {
            glm::vec3 p = v[edgeVertex(k)];
            p.y         = 1.0f;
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
    addSkirt([&](int k) { return at(k, 0); }, true);
    addSkirt([&](int k) { return at(k, res); }, false);
    addSkirt([&](int k) { return at(0, k); }, false);
    addSkirt([&](int k) { return at(res, k); }, true);

    grid.vertices.CreateFrom(std::span<const glm::vec3>(v), 0, debugName);
    grid.indices.CreateFrom(std::span<const std::uint32_t>(idx), 0, debugName);
    grid.vao.Create(debugName);
    grid.vao.SetVertexBuffer(0, grid.vertices, 0, sizeof(glm::vec3));
    grid.vao.SetElementBuffer(grid.indices);
    grid.vao.SetAttribute(0, 0, 3, GL_FLOAT, 0);
    grid.indexCount = static_cast<GLsizei>(idx.size());
}

class CascadedShadowSystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        terrainProg_      = &ctx.shaders.LoadGraphics("render.csm_terrain", "render/csm_terrain.vert",
                                                        "render/csm_depth.frag");
        foliageProg_       = &ctx.shaders.LoadGraphics("render.csm_foliage", "render/csm_foliage.vert",
                                                         "render/csm_foliage.frag");
        foliageOpaqueProg_ = &ctx.shaders.LoadGraphics("render.csm_foliage_opaque", "render/csm_foliage.vert",
                                                         "render/csm_depth.frag");
        foliagePatchProg_  = &ctx.shaders.LoadCompute("render.foliage_indirect_patch",
                                                        "render/foliage_indirect_patch.comp");

        static constexpr std::array<int, kCascadeCount>   kGridRes   = {64, 32, 32};
        static constexpr std::array<const char*, 3>       kGridNames = {"csm.grid0", "csm.grid1", "csm.grid2"};
        for (int c = 0; c < kCascadeCount; ++c) {
            BuildTerrainGrid(terrainGrids_[static_cast<std::size_t>(c)], kGridRes[static_cast<std::size_t>(c)],
                             kGridNames[static_cast<std::size_t>(c)]);
        }

        // 4 régions : [0] C0 feuillu+buisson+rocher, [1] C0 conifère, [2] C1/C2 feuillu proxy+rocher, [3] C1/C2 conifère proxy
        foliagePatchedCmds_.Create(
            static_cast<GLsizeiptr>(4u * kMaxFoliageChunksPerFrame * kFoliageArchetypeCount *
                                    sizeof(DrawElementsIndirectCommand)),
            0, nullptr, "csm.foliagePatchedCmds");

        EnsureShadowTargets(shadowRes_);
    }

    void Update(EngineContext& ctx) override {
        EnsureShadowTargets(shadowRes_);
        LightingShared& sh = SharedLighting();
        sh.csmFrame        = ctx.time.frameIndex;
        sh.csmShadowTex    = shadowArray_;
        sh.csmSplits       = splits_;
        sh.csmSoftness     = softness_;

        const glm::vec3 sunRaw(ctx.environment.sunDirIlluminance);
        const glm::vec3 moonRaw(ctx.environment.moonDirPhase);
        const glm::vec3 sunDir  = glm::length(sunRaw) > 1e-4f ? glm::normalize(sunRaw) : glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 moonDir = glm::length(moonRaw) > 1e-4f ? glm::normalize(moonRaw) : glm::vec3(0.0f, -1.0f, 0.0f);
        const bool      sunUp   = sunDir.y > -0.01f;
        lightDir_               = sunUp ? sunDir : moonDir;
        lightActive_            = sh.csmEnabled && (sunUp || moonDir.y > -0.01f) && lightDir_.y > 0.015f;
        sh.csmLightDir          = lightDir_;

        for (auto& v : cascadeChunks_) v.clear();
        chunks_.clear();
        if (!lightActive_) return;

        // Inventaire des chunks valides (trié par distance croissante pour ne jamais jeter les proches)
        const glm::vec3 camPos(ctx.environment.cameraPosition);
        const bool skipMock = sh.hideMockWhenWorldReady && HasReadyWorldChunks(ctx.registry);
        auto       view =
            ctx.registry.view<const ChunkCoordComponent, const ChunkStateComponent, const ChunkGpuResources>();
        for (const entt::entity e : view) {
            if (skipMock && ctx.registry.all_of<MockChunkTag>(e)) continue;
            const auto& [coord, state, res] = view.get(e);
            if (state.state == ChunkState::Evicting) continue;
            if ((state.readyMask & ChunkReady::HeightNormal) == 0 || res.heightNormalTex == 0) continue;

            const bool  known = res.heightRange.x != 0.0f || res.heightRange.y != 0.0f;
            const float hMin  = (known ? res.heightRange.x : -500.0f) - kSkirtDepth;
            const float hMax  = (known ? res.heightRange.y : 3000.0f) + kFoliageHeightMargin;

            ChunkItem item;
            item.entity           = e;
            item.offset           = ChunkOriginRelative(coord.coord, ctx.renderOriginChunk);
            item.boxCenter        = item.offset + glm::vec3(kChunkSizeMeters * 0.5f, 0.5f * (hMin + hMax), kChunkSizeMeters * 0.5f);
            item.boxHalf          = glm::vec3(kChunkSizeMeters * 0.5f, 0.5f * (hMax - hMin), kChunkSizeMeters * 0.5f);
            const glm::vec3 diff  = item.boxCenter - camPos;
            item.distSq           = glm::dot(diff, diff);
            item.hasFoliage       = (state.readyMask & ChunkReady::Foliage) != 0 && res.foliageInstanceSSBO != 0 &&
                                    res.foliageIndirectCmdBuffer != 0 && res.foliageCommandCount > 0;
            chunks_.push_back(item);
        }
        std::sort(chunks_.begin(), chunks_.end(), [](const ChunkItem& a, const ChunkItem& b) {
            return a.distSq < b.distSq;
        });

        // Orthonormalisation de la base lumière
        const glm::vec3 upRef      = std::abs(lightDir_.y) < 0.98f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        const glm::vec3 lightRight = glm::normalize(glm::cross(upRef, lightDir_));
        const glm::vec3 lightUp    = glm::cross(lightDir_, lightRight);

        const float nearPlane = std::max(ctx.environment.cameraParams.x, 0.1f);
        const float s0        = std::max(splits_.x, nearPlane + 2.0f);
        const float s1        = std::max(splits_.y, s0 + 10.0f);
        const float s2        = std::max(splits_.z, s1 + 20.0f);
        sh.csmSplits          = {s0, s1, s2};

        const std::array<float, 3> sliceNear = {nearPlane, s0 * 0.88f, s1 * 0.88f};
        const std::array<float, 3> sliceFar  = {s0, s1, s2};

        const float tanY = std::clamp(ctx.environment.cameraParams.z, 0.1f, 3.0f);
        const float asp  = std::clamp(ctx.environment.cameraParams.w, 0.25f, 4.0f);
        const float tanX = tanY * asp;

        const glm::dvec3 originWorld(static_cast<double>(ctx.renderOriginChunk.x) * kChunkSizeMeters, 0.0,
                                     static_cast<double>(ctx.renderOriginChunk.y) * kChunkSizeMeters);

        for (int c = 0; c < kCascadeCount; ++c) {
            glm::vec3 corners[8];
            int       idx = 0;
            for (int zi = 0; zi < 2; ++zi) {
                const float d = (zi == 0) ? sliceNear[static_cast<std::size_t>(c)]
                                          : sliceFar[static_cast<std::size_t>(c)];
                const float x = tanX * d;
                const float y = tanY * d;
                for (int yi = 0; yi < 2; ++yi)
                    for (int xi = 0; xi < 2; ++xi) {
                        const glm::vec4 vc(xi ? x : -x, yi ? y : -y, -d, 1.0f);
                        corners[idx++] = glm::vec3(ctx.environment.invView * vc);
                    }
            }

            glm::vec3 center(0.0f);
            for (const glm::vec3& p : corners) center += p;
            center *= (1.0f / 8.0f);

            // Rayon analytique exact de la sphère englobante du tronçon de frustum (indépendant de la rotation)
            const float dNear  = sliceNear[static_cast<std::size_t>(c)];
            const float dFar   = sliceFar[static_cast<std::size_t>(c)];
            const float halfZ  = 0.5f * (dFar - dNear);
            const float radius = std::ceil(std::sqrt((tanX * dFar) * (tanX * dFar) +
                                                     (tanY * dFar) * (tanY * dFar) +
                                                     halfZ * halfZ) * 2.0f) * 0.5f;

            const float texelWorld = (2.0f * radius) / static_cast<float>(shadowRes_);
            sh.csmTexelSizes[c]    = texelWorld;

            // Texel snapping en coordonnées absolues double précision (zéro dérive au recentrage)
            const glm::dvec3 centerAbs = originWorld + glm::dvec3(center);
            const double     px = std::floor(glm::dot(centerAbs, glm::dvec3(lightRight)) / texelWorld + 0.5) * texelWorld;
            const double     py = std::floor(glm::dot(centerAbs, glm::dvec3(lightUp)) / texelWorld + 0.5) * texelWorld;
            const double     pz = std::floor(glm::dot(centerAbs, glm::dvec3(lightDir_)) / texelWorld + 0.5) * texelWorld;
            const glm::dvec3 snappedAbs =
                glm::dvec3(lightRight) * px + glm::dvec3(lightUp) * py + glm::dvec3(lightDir_) * pz;
            const glm::vec3 snappedRel = glm::vec3(snappedAbs - originWorld);

            const float     backDist  = radius + kZPullBack;
            const float     zFarClip  = 2.0f * radius + kZPullBack + 250.0f;
            const glm::mat4 lightView = glm::lookAt(snappedRel + lightDir_ * backDist, snappedRel, lightUp);
            const glm::mat4 lightProj = glm::orthoRH_ZO(-radius, radius, -radius, radius, 1.0f, zFarClip);
            sh.csmViewProj[static_cast<std::size_t>(c)] = lightProj * lightView;

            // Culling SAT exact dans le plan (lightRight, lightUp) : capture aussi les sommets/arbres en amont
            if (c == 2) {
                const bool needC2 = !c2CacheEnabled_ || !c2Valid_ || ctx.renderOriginShifted ||
                                    glm::length(lightDir_ - c2LastLightDir_) > 0.002f ||
                                    glm::length(snappedAbs - c2LastCenterAbs_) > 24.0 ||
                                    (ctx.time.frameIndex >= c2LastFrame_ + 2u);
                if (!needC2) {
                    sh.csmViewProj[2]   = c2CachedViewProj_;
                    sh.csmTexelSizes[2] = c2CachedTexelSize_;
                    c2RebuiltThisFrame_ = false;
                    continue;
                }
                c2CachedViewProj_   = sh.csmViewProj[2];
                c2CachedTexelSize_  = texelWorld;
                c2LastLightDir_     = lightDir_;
                c2LastCenterAbs_    = snappedAbs;
                c2LastFrame_        = ctx.time.frameIndex;
                c2Valid_            = true;
                c2RebuiltThisFrame_ = true;
            }
            auto& outList = cascadeChunks_[static_cast<std::size_t>(c)];
            const float bound = radius + 4.0f;
            for (std::uint32_t i = 0; i < chunks_.size(); ++i) {
                const ChunkItem& item = chunks_[i];
                const glm::vec3  rel  = item.boxCenter - snappedRel;
                const float      cR   = glm::dot(rel, lightRight);
                const float      rR   = glm::dot(item.boxHalf, glm::abs(lightRight));
                if (cR + rR < -bound || cR - rR > bound) continue;
                const float cU = glm::dot(rel, lightUp);
                const float rU = glm::dot(item.boxHalf, glm::abs(lightUp));
                if (cU + rU < -bound || cU - rU > bound) continue;
                outList.push_back(i);
            }
        }
    }

    void Render(EngineContext& ctx) override {
        LightingShared& sh = SharedLighting();
        sh.csmValid        = false;
        if (!lightActive_ || !terrainProg_ || !terrainProg_->IsValid() || !foliageProg_ || !foliageProg_->IsValid()) {
            return;
        }

        const GLuint tPid          = terrainProg_->Id();
        const GLint  tLocMvp       = terrainProg_->UniformLocation("uLightViewProj");
        const GLint  tLocOffset    = terrainProg_->UniformLocation("uChunkOffset");
        const GLint  tLocSkirt     = terrainProg_->UniformLocation("uSkirtDepth");

        const GLint  fLocMvp       = foliageProg_->UniformLocation("uLightViewProj");
        const GLint  fLocOffset    = foliageProg_->UniformLocation("uChunkOffset");
        const GLint  fLocWind      = foliageProg_->UniformLocation("uWindStrength");
        const GLint  fLocHeights   = foliageProg_->UniformLocation("uArchetypeHeights");
        const GLint  fLocFromAsset = foliageProg_->UniformLocation("uArchetypeFromAsset");
        const GLint  fLocFade      = foliageProg_->UniformLocation("uFoliageFade");
        const GLint  fLocSpecies   = foliageProg_->UniformLocation("uSpeciesFilter");

        const bool   useOpaqueProxies = opaqueProxies_ && foliageOpaqueProg_ && foliageOpaqueProg_->IsValid() &&
                                        sh.foliageMeshes.coniferProxyIndexCount > 0u &&
                                        sh.foliageMeshes.broadProxyIndexCount > 0u;
        const bool   hasConiferLod0   = sh.foliageMeshes.coniferLod0IndexCount > 0u;
        const bool   hasConiferLod1   = sh.foliageMeshes.coniferLod1IndexCount > 0u;
        const bool   hasBroadLod1     = sh.foliageMeshes.indexCountsLod1[2] > 0u;
        const bool   hasConiferC0     = hasConiferLod1 || hasConiferLod0;

        // Patch des commandes indirectes de végétation sur SSBO_FoliageVisible.
        chunkLod0Slot_.assign(chunks_.size(), ~0u);
        chunkLod1Slot_.assign(chunks_.size(), ~0u);
        uniqueLod0_.clear();
        uniqueLod1_.clear();
        if (sh.foliageMeshes.valid && foliagePatchProg_ && foliagePatchProg_->IsValid()) {
            auto collectChunks = [&](int firstCascade, int lastCascade, std::vector<std::uint32_t>& slotMap,
                                     std::vector<std::uint32_t>& outList, std::uint32_t baseSlot) {
                for (int c = firstCascade; c <= lastCascade && outList.size() < kMaxFoliageChunksPerFrame; ++c) {
                    for (const std::uint32_t idx : cascadeChunks_[static_cast<std::size_t>(c)]) {
                        if (slotMap[idx] != ~0u) continue;
                        const ChunkItem& item = chunks_[idx];
                        if (!item.hasFoliage) continue;
                        const auto* res = ctx.registry.try_get<ChunkGpuResources>(item.entity);
                        if (!res || res->foliageInstanceSSBO == 0 || res->foliageIndirectCmdBuffer == 0 ||
                            res->foliageCommandCount == 0) {
                            continue;
                        }
                        slotMap[idx] = baseSlot + static_cast<std::uint32_t>(outList.size());
                        outList.push_back(idx);
                        if (outList.size() >= kMaxFoliageChunksPerFrame) break;
                    }
                }
            };
            collectChunks(0, 0, chunkLod0Slot_, uniqueLod0_, 0u);
            collectChunks(1, 2, chunkLod1Slot_, uniqueLod1_, 2u * static_cast<std::uint32_t>(kMaxFoliageChunksPerFrame));

            if (!uniqueLod0_.empty() || !uniqueLod1_.empty()) {
                foliagePatchProg_->Use();
                const GLuint pPid      = foliagePatchProg_->Id();
                const GLint  locCounts = foliagePatchProg_->UniformLocation("uMeshIndexCount");
                const GLint  locFirsts = foliagePatchProg_->UniformLocation("uMeshFirstIndex");
                const GLint  locBases  = foliagePatchProg_->UniformLocation("uMeshBaseVertex");
                const GLint  locDstOff = foliagePatchProg_->UniformLocation("uDstCmdOffset");
                const GLint  locSrcCnt = foliagePatchProg_->UniformLocation("uSrcCmdCount");
                foliagePatchedCmds_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageVisible);

                auto dispatchLodPatch = [&](const std::vector<std::uint32_t>& list, std::uint32_t baseSlot,
                                            const glm::uvec4& counts, const glm::uvec4& firsts,
                                            const glm::ivec4& bases) {
                    if (list.empty()) return;
                    if (locCounts >= 0) glProgramUniform4uiv(pPid, locCounts, 1, &counts.x);
                    if (locFirsts >= 0) glProgramUniform4uiv(pPid, locFirsts, 1, &firsts.x);
                    if (locBases >= 0) glProgramUniform4iv(pPid, locBases, 1, &bases.x);
                    for (std::size_t k = 0; k < list.size(); ++k) {
                        const auto* res = ctx.registry.try_get<ChunkGpuResources>(chunks_[list[k]].entity);
                        if (!res) continue;
                        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds,
                                         res->foliageIndirectCmdBuffer);
                        if (locDstOff >= 0) {
                            glProgramUniform1ui(
                                pPid, locDstOff,
                                static_cast<GLuint>((baseSlot + k) * kFoliageArchetypeCount));
                        }
                        if (locSrcCnt >= 0) {
                            glProgramUniform1ui(pPid, locSrcCnt,
                                                std::min<GLuint>(res->foliageCommandCount, kFoliageArchetypeCount));
                        }
                        glDispatchCompute(1u, 1u, 1u);
                    }
                };
                const std::uint32_t kMaxC = static_cast<std::uint32_t>(kMaxFoliageChunksPerFrame);
                // CSM C0 : utilise les meshes LOD1 pour les arbres (3x moins de triangles alpha-testés)
                glm::uvec4 c0Counts = sh.foliageMeshes.indexCounts;
                glm::uvec4 c0Firsts = sh.foliageMeshes.firstIndices;
                glm::ivec4 c0Bases  = sh.foliageMeshes.baseVertices;
                if (hasBroadLod1) {
                    c0Counts[2] = sh.foliageMeshes.indexCountsLod1[2];
                    c0Firsts[2] = sh.foliageMeshes.firstIndicesLod1[2];
                    c0Bases[2]  = sh.foliageMeshes.baseVerticesLod1[2];
                }
                dispatchLodPatch(uniqueLod0_, 0u, c0Counts, c0Firsts, c0Bases);
                if (hasConiferC0) {
                    glm::uvec4 cCounts = sh.foliageMeshes.indexCounts;
                    glm::uvec4 cFirsts = sh.foliageMeshes.firstIndices;
                    glm::ivec4 cBases  = sh.foliageMeshes.baseVertices;
                    if (hasConiferLod1) {
                        cCounts[2] = sh.foliageMeshes.coniferLod1IndexCount;
                        cFirsts[2] = sh.foliageMeshes.coniferLod1FirstIndex;
                        cBases[2]  = sh.foliageMeshes.coniferLod1BaseVertex;
                    } else {
                        cCounts[2] = sh.foliageMeshes.coniferLod0IndexCount;
                        cFirsts[2] = sh.foliageMeshes.coniferLod0FirstIndex;
                        cBases[2]  = sh.foliageMeshes.coniferLod0BaseVertex;
                    }
                    dispatchLodPatch(uniqueLod0_, kMaxC, cCounts, cFirsts, cBases);
                }

                if (useOpaqueProxies) {
                    glm::uvec4 bCounts = sh.foliageMeshes.indexCountsLod1;
                    glm::uvec4 bFirsts = sh.foliageMeshes.firstIndicesLod1;
                    glm::ivec4 bBases  = sh.foliageMeshes.baseVerticesLod1;
                    bCounts[2] = sh.foliageMeshes.broadProxyIndexCount;
                    bFirsts[2] = sh.foliageMeshes.broadProxyFirstIndex;
                    bBases[2]  = sh.foliageMeshes.broadProxyBaseVertex;
                    dispatchLodPatch(uniqueLod1_, 2u * kMaxC, bCounts, bFirsts, bBases);

                    glm::uvec4 cCounts = sh.foliageMeshes.indexCountsLod1;
                    glm::uvec4 cFirsts = sh.foliageMeshes.firstIndicesLod1;
                    glm::ivec4 cBases  = sh.foliageMeshes.baseVerticesLod1;
                    cCounts[2] = sh.foliageMeshes.coniferProxyIndexCount;
                    cFirsts[2] = sh.foliageMeshes.coniferProxyFirstIndex;
                    cBases[2]  = sh.foliageMeshes.coniferProxyBaseVertex;
                    dispatchLodPatch(uniqueLod1_, 3u * kMaxC, cCounts, cFirsts, cBases);
                } else {
                    dispatchLodPatch(uniqueLod1_, 2u * kMaxC, sh.foliageMeshes.indexCountsLod1,
                                     sh.foliageMeshes.firstIndicesLod1, sh.foliageMeshes.baseVerticesLod1);
                }
                glMemoryBarrier(GL_COMMAND_BARRIER_BIT);
            }
        }

        glViewport(0, 0, shadowRes_, shadowRes_);
        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
        glEnable(GL_DEPTH_CLAMP);

        constexpr float kClearOne = 1.0f;

        for (int c = 0; c < kCascadeCount; ++c) {
            if (c == 2 && !c2RebuiltThisFrame_) continue;
            const GLuint fbo = fbos_[static_cast<std::size_t>(c)];
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glClearNamedFramebufferfv(fbo, GL_DEPTH, 0, &kClearOne);

            const glm::mat4& mvp  = sh.csmViewProj[static_cast<std::size_t>(c)];
            const auto&      list = cascadeChunks_[static_cast<std::size_t>(c)];
            const TerrainGrid& grid = terrainGrids_[static_cast<std::size_t>(c)];

            // 1) Terrain de la cascade
            glEnable(GL_CULL_FACE);
            glCullFace(GL_BACK);
            glEnable(GL_POLYGON_OFFSET_FILL);
            glPolygonOffset(slopeScaleBias_, constantBias_);
            terrainProg_->Use();
            if (tLocMvp >= 0) glProgramUniformMatrix4fv(tPid, tLocMvp, 1, GL_FALSE, &mvp[0][0]);
            if (tLocSkirt >= 0) glProgramUniform1f(tPid, tLocSkirt, kSkirtDepth);
            grid.vao.Bind();
            for (const std::uint32_t idx : list) {
                const ChunkItem& item = chunks_[idx];
                const auto*      res  = ctx.registry.try_get<ChunkGpuResources>(item.entity);
                if (!res || res->heightNormalTex == 0) continue;
                glBindTextureUnit(env::bind::tex::HeightNormal, res->heightNormalTex);
                if (tLocOffset >= 0) glProgramUniform3fv(tPid, tLocOffset, 1, &item.offset.x);
                glDrawElements(GL_TRIANGLES, grid.indexCount, GL_UNSIGNED_INT, nullptr);
            }

            // 2) Végétation de la cascade (LOD0 alpha-test en C0 avec conifères, proxies opaques en C1-C2)
            const auto& slotMap    = (c == 0) ? chunkLod0Slot_ : chunkLod1Slot_;
            const bool  hasFoliage = (c == 0) ? !uniqueLod0_.empty() : !uniqueLod1_.empty();
            if (hasFoliage) {
                const bool useOpaqueHere = (c >= 1 && useOpaqueProxies);
                gpu::ShaderProgram* activeProg = useOpaqueHere ? foliageOpaqueProg_ : foliageProg_;
                const GLuint aPid       = activeProg->Id();
                const GLint  aLocMvp    = useOpaqueHere ? activeProg->UniformLocation("uLightViewProj") : fLocMvp;
                const GLint  aLocOffset = useOpaqueHere ? activeProg->UniformLocation("uChunkOffset") : fLocOffset;
                const GLint  aLocWind   = useOpaqueHere ? activeProg->UniformLocation("uWindStrength") : fLocWind;
                const GLint  aLocH      = useOpaqueHere ? activeProg->UniformLocation("uArchetypeHeights") : fLocHeights;
                const GLint  aLocFromA  = useOpaqueHere ? activeProg->UniformLocation("uArchetypeFromAsset") : fLocFromAsset;
                const GLint  aLocFade   = useOpaqueHere ? activeProg->UniformLocation("uFoliageFade") : fLocFade;
                const GLint  aLocSpec   = useOpaqueHere ? activeProg->UniformLocation("uSpeciesFilter") : fLocSpecies;

                glDisable(GL_CULL_FACE);
                glDisable(GL_POLYGON_OFFSET_FILL);
                activeProg->Use();
                if (aLocMvp >= 0) glProgramUniformMatrix4fv(aPid, aLocMvp, 1, GL_FALSE, &mvp[0][0]);
                if (aLocWind >= 0) glProgramUniform1f(aPid, aLocWind, (c < 2) ? sh.windStrength : 0.0f);
                if (aLocH >= 0) glProgramUniform4fv(aPid, aLocH, 1, &sh.foliageMeshes.archHeights.x);
                if (aLocFromA >= 0) glProgramUniform4uiv(aPid, aLocFromA, 1, &sh.foliageMeshes.fromAsset.x);
                if (aLocFade >= 0) glProgramUniform4fv(aPid, aLocFade, 1, &sh.foliageMeshes.fadeDistances.x);

                if (!useOpaqueHere && sh.foliageMeshes.albedoAtlasTex != 0) {
                    glBindTextureUnit(env::bind::tex::FoliageAlbedoAtlas, sh.foliageMeshes.albedoAtlasTex);
                }
                glBindVertexArray(sh.foliageMeshes.vao);
                foliagePatchedCmds_.Bind(GL_DRAW_INDIRECT_BUFFER);

                const bool        skipGrass = (c > 0 || !grassShadows_);
                const std::size_t firstArch = useOpaqueHere ? 2u : ((c >= 2) ? 2u : (skipGrass ? 1u : 0u));
                const GLsizei     drawCount = static_cast<GLsizei>(kFoliageArchetypeCount - firstArch);
                const std::uint32_t kMaxC   = static_cast<std::uint32_t>(kMaxFoliageChunksPerFrame);

                // Passe A : feuillus (+ buissons/rochers selon cascade)
                const bool splitSpecies = (c == 0 && hasConiferC0) || useOpaqueHere;
                if (aLocSpec >= 0) glProgramUniform1i(aPid, aLocSpec, splitSpecies ? 1 : -1);
                for (const std::uint32_t idx : list) {
                    const std::uint32_t slot = slotMap[idx];
                    if (slot == ~0u) continue;
                    const ChunkItem& item = chunks_[idx];
                    const auto*      res  = ctx.registry.try_get<ChunkGpuResources>(item.entity);
                    if (!res || res->foliageInstanceSSBO == 0) continue;
                    if (aLocOffset >= 0) glProgramUniform3fv(aPid, aLocOffset, 1, &item.offset.x);
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances,
                                     res->foliageInstanceSSBO);
                    const auto byteOffset = static_cast<std::uintptr_t>(
                        (static_cast<std::size_t>(slot) * kFoliageArchetypeCount + firstArch) *
                        sizeof(DrawElementsIndirectCommand));
                    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT,
                                                reinterpret_cast<const void*>(byteOffset), drawCount, 0);
                }

                // Passe B : conifères dédiés (archétype 2 seul)
                if (splitSpecies) {
                    if (aLocSpec >= 0) glProgramUniform1i(aPid, aLocSpec, 0);
                    for (const std::uint32_t idx : list) {
                        const std::uint32_t slot = slotMap[idx];
                        if (slot == ~0u) continue;
                        const ChunkItem& item = chunks_[idx];
                        const auto*      res  = ctx.registry.try_get<ChunkGpuResources>(item.entity);
                        if (!res || res->foliageInstanceSSBO == 0) continue;
                        if (aLocOffset >= 0) glProgramUniform3fv(aPid, aLocOffset, 1, &item.offset.x);
                        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances,
                                         res->foliageInstanceSSBO);
                        const auto byteOffset = static_cast<std::uintptr_t>(
                            (static_cast<std::size_t>(slot + kMaxC) * kFoliageArchetypeCount + 2u) *
                            sizeof(DrawElementsIndirectCommand));
                        glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT,
                                                    reinterpret_cast<const void*>(byteOffset), 1, 0);
                    }
                }
            }
        }

        // Restauration de l'état OpenGL (Reverse-Z)
        glDisable(GL_DEPTH_CLAMP);
        glDisable(GL_POLYGON_OFFSET_FILL);
        glDisable(GL_CULL_FACE);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthFunc(GL_GREATER);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
        glBindVertexArray(0);
        glViewport(0, 0, ctx.viewportSize.x, ctx.viewportSize.y);

        sh.csmValid = true;
    }

    void Shutdown(EngineContext&) override {
        for (GLuint& fbo : fbos_) {
            if (fbo != 0) {
                glDeleteFramebuffers(1, &fbo);
                fbo = 0;
            }
        }
        if (shadowArray_ != 0) {
            glDeleteTextures(1, &shadowArray_);
            shadowArray_ = 0;
        }
        for (TerrainGrid& g : terrainGrids_) g = TerrainGrid{};
        foliagePatchedCmds_.Destroy();
        terrainProg_ = foliageProg_ = foliageOpaqueProg_ = foliagePatchProg_ = nullptr;

        LightingShared& sh  = SharedLighting();
        sh.csmValid         = false;
        sh.csmShadowTex     = 0;
        allocatedShadowRes_ = 0;
        c2Valid_            = false;
    }

    void OnGui(EngineContext&) override {
        LightingShared& sh = SharedLighting();
        ImGui::Checkbox("Activer CSM", &sh.csmEnabled);
        static constexpr std::array<GLsizei, 3>     kResValues = {1024, 1536, 2048};
        static constexpr std::array<const char*, 3> kResLabels = {
            "1024x1024 (Rapide)",
            "1536x1536 (Equilibre)",
            "2048x2048 (Ultra)",
        };
        int resIdx = (shadowRes_ <= 1024) ? 0 : ((shadowRes_ >= 2048) ? 2 : 1);
        if (ImGui::Combo("Resolution CSM", &resIdx, kResLabels.data(), static_cast<int>(kResLabels.size()))) {
            shadowRes_ = kResValues[static_cast<std::size_t>(resIdx)];
        }
        ImGui::Checkbox("Ombres herbe (cascade 0)", &grassShadows_);
        ImGui::SetItemTooltip("L'herbe proche est geree par grass_ring.comp (DeferredGPassSystem) ; non dessinee dans la CSM.");
        ImGui::Checkbox("Proxies opaques CSM C1-C2", &opaqueProxies_);
        ImGui::Checkbox("Cache CSM C2 (1/2 frames)", &c2CacheEnabled_);
        ImGui::DragFloat3("Distances cascades (m)", &splits_.x, 2.0f, 10.0f, 1200.0f, "%.0f m");
        ImGui::SliderFloat("Douceur PCF", &softness_, 0.25f, 3.0f, "x%.2f");
        ImGui::SliderFloat("Force vent (ombres)", &sh.windStrength, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Slope bias", &slopeScaleBias_, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Const bias", &constantBias_, 0.0f, 8.0f, "%.2f");
        ImGui::SeparatorText("Statistiques CSM");
        for (int c = 0; c < kCascadeCount; ++c) {
            ImGui::Text("C%d (<= %.0f m) : %.1f cm/texel | %zu chunks", c, splits_[c],
                        sh.csmTexelSizes[c] * 100.0f, cascadeChunks_[static_cast<std::size_t>(c)].size());
        }
    }

private:
    void EnsureShadowTargets(GLsizei res) {
        res = std::clamp(res, static_cast<GLsizei>(512), static_cast<GLsizei>(4096));
        if (shadowArray_ != 0 && allocatedShadowRes_ == res) return;

        if (shadowArray_ != 0) {
            glDeleteTextures(1, &shadowArray_);
            shadowArray_ = 0;
        }
        glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &shadowArray_);
        glTextureStorage3D(shadowArray_, 1, GL_DEPTH_COMPONENT32F, res, res, kCascadeCount);
        glTextureParameteri(shadowArray_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTextureParameteri(shadowArray_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTextureParameteri(shadowArray_, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
        glTextureParameteri(shadowArray_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
        const float border[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        glTextureParameterfv(shadowArray_, GL_TEXTURE_BORDER_COLOR, border);
        glTextureParameteri(shadowArray_, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
        glTextureParameteri(shadowArray_, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
        glObjectLabel(GL_TEXTURE, shadowArray_, -1, "csm.shadowArray");

        if (fbos_[0] == 0) {
            glCreateFramebuffers(kCascadeCount, fbos_.data());
        }
        for (int c = 0; c < kCascadeCount; ++c) {
            const GLuint fbo = fbos_[static_cast<std::size_t>(c)];
            glNamedFramebufferTextureLayer(fbo, GL_DEPTH_ATTACHMENT, shadowArray_, 0, c);
            glNamedFramebufferDrawBuffer(fbo, GL_NONE);
            glNamedFramebufferReadBuffer(fbo, GL_NONE);
            const GLenum st = glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER);
            if (st != GL_FRAMEBUFFER_COMPLETE) {
                std::fprintf(stderr, "[CascadedShadowSystem] FBO cascade %d incomplet (0x%x)\n", c, st);
            }
        }
        allocatedShadowRes_           = res;
        c2Valid_                      = false;
        SharedLighting().csmShadowTex = shadowArray_;
    }

    struct ChunkItem {
        entt::entity entity = entt::null;
        glm::vec3    offset{0.0f};
        glm::vec3    boxCenter{0.0f};
        glm::vec3    boxHalf{0.0f};
        float        distSq     = 0.0f;
        bool         hasFoliage = false;
    };

    gpu::ShaderProgram*                   terrainProg_       = nullptr;
    gpu::ShaderProgram*                   foliageProg_       = nullptr;
    gpu::ShaderProgram*                   foliageOpaqueProg_ = nullptr;
    gpu::ShaderProgram*                   foliagePatchProg_  = nullptr;
    std::array<TerrainGrid, kCascadeCount> terrainGrids_;
    gpu::GpuBuffer                        foliagePatchedCmds_;
    GLuint                                shadowArray_        = 0;
    GLsizei                               shadowRes_          = 1536;
    GLsizei                               allocatedShadowRes_ = 0;
    std::array<GLuint, kCascadeCount>     fbos_{0, 0, 0};

    std::vector<ChunkItem>                            chunks_;
    std::array<std::vector<std::uint32_t>, kCascadeCount> cascadeChunks_;
    std::vector<std::uint32_t>                        chunkLod0Slot_;
    std::vector<std::uint32_t>                        chunkLod1Slot_;
    std::vector<std::uint32_t>                        uniqueLod0_;
    std::vector<std::uint32_t>                        uniqueLod1_;
    glm::vec3                                         lightDir_{0.0f, 1.0f, 0.0f};
    bool                                              lightActive_ = false;

    glm::vec3 splits_{40.0f, 160.0f, 500.0f};
    float     softness_       = 1.0f;
    float     slopeScaleBias_ = 1.25f;
    float     constantBias_   = 2.0f;
    bool      grassShadows_       = false;
    bool      opaqueProxies_      = true;
    bool      c2CacheEnabled_     = true;
    bool      c2Valid_            = false;
    bool      c2RebuiltThisFrame_ = true;
    std::uint64_t c2LastFrame_    = 0;
    glm::vec3     c2LastLightDir_{0.0f, 1.0f, 0.0f};
    glm::dvec3    c2LastCenterAbs_{0.0};
    glm::mat4     c2CachedViewProj_{1.0f};
    float         c2CachedTexelSize_ = 0.49f;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(CascadedShadowSystem, PassStage::LightingWater, -12);
}  // namespace env::render

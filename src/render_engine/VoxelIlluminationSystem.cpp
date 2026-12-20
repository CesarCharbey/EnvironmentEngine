// =============================================================================
//  src/render_engine/VoxelIlluminationSystem.cpp                    [DEV 2]
//  Stage : LightingWater (ordre -10, avant DeferredLightingSystem) — ADR-008
//
//  Rôle : Clipmap VXGI 2 niveaux centré caméra (terrain + volumes d'opacité de la végétation) :
//    * Niveau 0 (fin, canopée) : Texture3D RGBA16F 128 × 64 × 128, voxels de 2 m (256 × 128 × 256 m).
//    * Niveau 1 (macro, relief) : Texture3D RGBA16F 256 × 64 × 256, voxels de 8 m (2048 × 512 × 2048 m).
//  Les deux niveaux sont double-tamponnés, générés avec mips, et prennent en compte l'ombre macro du
//  relief (TerrainShadowSystem), l'ombre des nuages et le 2e rebond de la grille précédente.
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
#include <limits>
#include <string_view>
#include <vector>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "contracts/GpuBindings.hpp"
#include "core/SystemRegistry.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/Texture3D.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "render_engine/LightingShared.hpp"

namespace env::render {
namespace {

constexpr std::string_view kProducer = "VoxelIlluminationSystem";

// Niveau 1 : macro (8 m/voxel, 2048 × 512 × 2048 m)
constexpr int   kDimX            = 256;
constexpr int   kDimY            = 64;
constexpr int   kDimZ            = 256;
constexpr float kVoxelSize       = 8.0f;
constexpr int   kVoxelsPerChunk  = static_cast<int>(kChunkSizeMeters / kVoxelSize);  // 32
constexpr int   kColumnsPerChunk = kVoxelsPerChunk * kVoxelsPerChunk;
static_assert(static_cast<float>(kVoxelsPerChunk) * kVoxelSize == kChunkSizeMeters,
              "L1 voxel size must divide chunk size cleanly");

// Niveau 0 : fin canopée (2 m/voxel, 512 × 128 × 512 m)
constexpr int   kFineDimX            = 256;
constexpr int   kFineDimY            = 64;
constexpr int   kFineDimZ            = 256;
constexpr float kFineVoxelSize       = 2.0f;
constexpr int   kFineVoxelsPerChunk  = static_cast<int>(kChunkSizeMeters / kFineVoxelSize);  // 128
constexpr int   kFineColumnsPerChunk = kFineVoxelsPerChunk * kFineVoxelsPerChunk;
static_assert(static_cast<float>(kFineVoxelsPerChunk) * kFineVoxelSize == kChunkSizeMeters,
              "L0 fine voxel size must divide chunk size cleanly");

constexpr float       kMaxConeLod            = 5.0f;
constexpr std::size_t kMaxFoliageDispatchCmds = 256;
constexpr float       kMarginBelow           = 2.0f * kVoxelSize;
constexpr float       kMarginAbove           = 8.0f * kVoxelSize;
constexpr float       kMaxFoliageHeight      = kMarginAbove;

/// UBO_VoxelParams (std140) — miroir exact de VoxelParamsBlock (shaders/render/voxel_common.glsl).
struct alignas(16) VoxelParamsUBO {
    glm::vec4 gridMin{0.0f};
    glm::vec4 gridExtent{0.0f};
    glm::vec4 gridInvExtent{0.0f};
    glm::vec4 prevGridMin{0.0f};
    glm::vec4 fineGridMin{0.0f};
    glm::vec4 fineGridExtent{0.0f};
    glm::vec4 fineGridInvExtent{0.0f};
    glm::vec4 finePrevGridMin{0.0f};
};
static_assert(sizeof(VoxelParamsUBO) == 128, "VoxelParamsUBO: layout std140");

int FloorToVoxel(float meters, float voxelSize) { return static_cast<int>(std::floor(meters / voxelSize)); }

class VoxelIlluminationSystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        program_    = &ctx.shaders.LoadCompute("render.voxel_inject", "render/voxel_inject.comp");
        mipProgram_ = &ctx.shaders.LoadCompute("render.voxel_mip", "render/voxel_mip.comp");

        auto createGridPair = [](std::array<gpu::Texture3D, 2>& pair, int w, int h, int d,
                                 const char* nameA, const char* nameB) {
            gpu::Texture3D::Desc desc;
            desc.width             = w;
            desc.height            = h;
            desc.depth             = d;
            desc.internalFormat    = GL_RGBA16F;
            desc.levels            = 0;
            desc.sampler           = gpu::SamplerDesc{};
            desc.sampler.minFilter = GL_LINEAR_MIPMAP_LINEAR;
            const char* names[2]   = {nameA, nameB};
            for (int i = 0; i < 2; ++i) {
                desc.debugName = names[i];
                pair[i].Create(desc);
                pair[i].Clear(GL_RGBA, GL_FLOAT, nullptr);
            }
        };

        createGridPair(grids_, kDimX, kDimY, kDimZ, "voxel.gridA", "voxel.gridB");
        createGridPair(fineGrids_, kFineDimX, kFineDimY, kFineDimZ, "voxel.fineGridA", "voxel.fineGridB");

        ubo_.Create(sizeof(VoxelParamsUBO), GL_DYNAMIC_STORAGE_BIT, nullptr, "voxel.paramsUBO");
        foliageAccum_.Create(static_cast<GLsizeiptr>(kDimX) * kDimY * kDimZ * sizeof(std::uint32_t),
                             GL_DYNAMIC_STORAGE_BIT, nullptr, "voxel.foliageAccum");
        foliageAccum_.ClearZero();
        dispatchCmds_.Create(static_cast<GLsizeiptr>(kMaxFoliageDispatchCmds) * 16,
                             GL_DYNAMIC_STORAGE_BIT, nullptr, "voxel.foliageDispatchCmds");

        SharedLighting().voxelGridFineTex   = fineGrids_[0].Id();
        SharedLighting().voxelFineAvailable = false;
    }

    void Update(EngineContext& ctx) override {
        const core::RenderBlackboard& bb = ctx.blackboard;
        atmoAvailable_ = bb.IsPublished(env::bb::AtmoSkyViewLUT) && bb.IsPublished(env::bb::AtmoTransmittanceLUT);

        const glm::vec3 cam(ctx.environment.cameraPosition);
        const glm::ivec3 originVox1(ctx.renderOriginChunk.x * kVoxelsPerChunk, 0,
                                    ctx.renderOriginChunk.y * kVoxelsPerChunk);
        const glm::ivec3 originVox0(ctx.renderOriginChunk.x * kFineVoxelsPerChunk, 0,
                                    ctx.renderOriginChunk.y * kFineVoxelsPerChunk);

        // --- Niveau 1 (8 m) avec hystérésis XZ (évite le recentrage continu) ---
        const int rawAbsX1 = FloorToVoxel(cam.x, kVoxelSize) - kDimX / 2 + originVox1.x;
        const int rawAbsZ1 = FloorToVoxel(cam.z, kVoxelSize) - kDimZ / 2 + originVox1.z;
        int       absX1    = rawAbsX1;
        int       absZ1    = rawAbsZ1;
        if (prevValid_ && std::abs(rawAbsX1 - prevAbs_.x) < 8 && std::abs(rawAbsZ1 - prevAbs_.z) < 8) {
            absX1 = prevAbs_.x;
            absZ1 = prevAbs_.z;
        }
        const int   relX1 = absX1 - originVox1.x;
        const int   relZ1 = absZ1 - originVox1.z;
        const float minX1 = static_cast<float>(relX1) * kVoxelSize, maxX1 = minX1 + kDimX * kVoxelSize;
        const float minZ1 = static_cast<float>(relZ1) * kVoxelSize, maxZ1 = minZ1 + kDimZ * kVoxelSize;

        // --- Niveau 0 (2 m) aligné sur 8 m avec hystérésis XZ de 16 m ---
        constexpr int kFineAlign = 4;  // kVoxelSize / kFineVoxelSize
        const int     rawAbsX0   = FloorToVoxel(cam.x, kVoxelSize) * kFineAlign - kFineDimX / 2 + originVox0.x;
        const int     rawAbsZ0   = FloorToVoxel(cam.z, kVoxelSize) * kFineAlign - kFineDimZ / 2 + originVox0.z;
        int           absX0      = rawAbsX0;
        int           absZ0      = rawAbsZ0;
        if (finePrevValid_ && std::abs(rawAbsX0 - finePrevAbs_.x) < 8 && std::abs(rawAbsZ0 - finePrevAbs_.z) < 8) {
            absX0 = finePrevAbs_.x;
            absZ0 = finePrevAbs_.z;
        }
        const int   relX0 = absX0 - originVox0.x;
        const int   relZ0 = absZ0 - originVox0.z;
        const float minX0 = static_cast<float>(relX0) * kFineVoxelSize, maxX0 = minX0 + kFineDimX * kFineVoxelSize;
        const float minZ0 = static_cast<float>(relZ0) * kFineVoxelSize, maxZ0 = minZ0 + kFineDimZ * kFineVoxelSize;

        chunks_.clear();
        fineChunks_.clear();
        std::uint64_t chunksHash = 0;
        auto          mix64      = [](std::uint64_t x) {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        const bool skipMock = SharedLighting().hideMockWhenWorldReady && HasReadyWorldChunks(ctx.registry);
        float      hMin = std::numeric_limits<float>::max(), hMax = std::numeric_limits<float>::lowest();
        float      fhMin = std::numeric_limits<float>::max(), fhMax = std::numeric_limits<float>::lowest();

        auto view = ctx.registry.view<const ChunkCoordComponent, const ChunkStateComponent, const ChunkGpuResources>();
        for (const entt::entity e : view) {
            if (skipMock && ctx.registry.all_of<MockChunkTag>(e)) continue;
            const auto& [coord, state, res] = view.get(e);
            if (state.state == ChunkState::Evicting) continue;
            if ((state.readyMask & ChunkReady::HeightNormal) == 0 || res.heightNormalTex == 0) continue;

            const glm::vec3 offset = ChunkOriginRelative(coord.coord, ctx.renderOriginChunk);
            const bool inL1 = !(offset.x >= maxX1 || offset.x + kChunkSizeMeters <= minX1 || offset.z >= maxZ1 ||
                                offset.z + kChunkSizeMeters <= minZ1);
            const bool inL0 = !(offset.x >= maxX0 || offset.x + kChunkSizeMeters <= minX0 || offset.z >= maxZ0 ||
                                offset.z + kChunkSizeMeters <= minZ0);
            if (!inL1 && !inL0) continue;

            const bool known = res.heightRange.x != 0.0f || res.heightRange.y != 0.0f;
            if (inL1) {
                if (known) {
                    hMin = std::min(hMin, res.heightRange.x);
                    hMax = std::max(hMax, res.heightRange.y);
                }
                chunks_.push_back({e, offset, res.heightRange});
            }
            if (inL0) {
                if (known) {
                    fhMin = std::min(fhMin, res.heightRange.x);
                    fhMax = std::max(fhMax, res.heightRange.y);
                }
                fineChunks_.push_back({e, offset, res.heightRange});
            }

            const std::uint64_t key =
                mix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(coord.coord.x)) |
                      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(coord.coord.y)) << 32)) ^
                mix64(static_cast<std::uint64_t>(state.generation) |
                      (static_cast<std::uint64_t>(state.readyMask) << 32)) ^
                mix64(static_cast<std::uint64_t>(res.heightNormalTex) |
                      (static_cast<std::uint64_t>(res.biomeHydroTex) << 32)) ^
                mix64(static_cast<std::uint64_t>(res.foliageInstanceSSBO));
            chunksHash ^= key;
        }
        chunksHash ^= mix64(static_cast<std::uint64_t>(chunks_.size()) |
                            (static_cast<std::uint64_t>(fineChunks_.size()) << 32));

        // --- Y L1 (512 m) ---
        const float oceanY  = ctx.environment.waterTime.x;
        float       bottom1 = oceanY - kMarginBelow;
        if (hMin <= hMax) {
            const float relMin = (hMax > oceanY) ? std::max(hMin, oceanY - kMarginBelow) : hMin;
            bottom1            = relMin - kMarginBelow;
        }
        const int rawY1 = FloorToVoxel(bottom1, kVoxelSize);
        int       relY1 = rawY1;
        if (prevValid_ && rawY1 >= prevAbs_.y && (rawY1 - prevAbs_.y) < 2) {
            relY1 = prevAbs_.y;
        }

        // --- Y L0 (128 m) : suit le relief local + la caméra sur pentes abruptes ---
        constexpr float kFineExtentY = kFineDimY * kFineVoxelSize;  // 128 m
        float           bottom0      = cam.y - 96.0f;
        if (fhMin <= fhMax) {
            const float fLo  = std::max(fhMin, oceanY - 6.0f) - 12.0f;
            const float fTop = fhMax + 32.0f;
            if (fTop - fLo <= kFineExtentY) {
                bottom0 = fLo;
            } else {
                bottom0 = std::clamp(cam.y - 96.0f, fLo, fTop - kFineExtentY);
            }
        }
        const int rawY0 = FloorToVoxel(bottom0, kVoxelSize) * kFineAlign;
        int       relY0 = rawY0;
        if (finePrevValid_ && rawY0 >= finePrevAbs_.y && (rawY0 - finePrevAbs_.y) < kFineAlign) {
            relY0 = finePrevAbs_.y;
        }

        // Origines absolues en voxels
        currentAbs_     = glm::ivec3(absX1, relY1, absZ1);
        fineCurrentAbs_ = glm::ivec3(absX0, relY0, absZ0);

        // Détection de changement
        const glm::vec3       sunNow    = glm::vec3(ctx.environment.sunDirIlluminance);
        const glm::vec3       moonNow   = glm::vec3(ctx.environment.moonDirPhase);
        const float           sunLum    = ctx.environment.sunDirIlluminance.w;
        const float           moonLum   = ctx.environment.moonParams.x;
        const LightingShared& sh        = SharedLighting();
        const glm::vec4       weatherNow(ctx.environment.weather.x, ctx.environment.weather.y,
                                         ctx.environment.weatherExtra.x, ctx.environment.weatherExtra.w);
        const glm::vec3       surfaceWeatherNow(ctx.environment.weather.z, sh.snowAccumulation, sh.dustAccumulation);
        const std::uint32_t   progGen   = program_ ? program_->Generation() : 0u;
        const std::uint32_t   mipGen    = mipProgram_ ? mipProgram_->Generation() : 0u;
        const bool            tsAvail   = sh.terrainShadowEnabled && sh.terrainShadowValid && sh.terrainShadowTex != 0;
        const bool            csAvail   = sh.cloudShadowValid && bb.IsPublished(env::bb::CloudShadowMap);

        const float sunTol = (sunNow.y < 0.15f) ? 0.0010f : 0.0025f;
        if (prevValid_ && (glm::length(sunNow - lastSunDir_) > 0.045f || glm::length(moonNow - lastMoonDir_) > 0.045f)) {
            prevValid_     = false;
            finePrevValid_ = false;
        }
        const bool hardStructuralDirty =
            !cacheEnabled_ || !prevValid_ || forceRebuild_ ||
            fineEnabled_ != lastFineEnabled_ ||
            atmoAvailable_ != lastAtmoAvailable_ ||
            injectFoliage_ != lastInjectFoliage_ ||
            std::abs(foliageDensity_ - lastFoliageDensity_) > 1e-3f ||
            std::abs(multiBounce_ - lastMultiBounce_) > 1e-3f ||
            tsAvail != lastTsAvail_ || csAvail != lastCsAvail_ ||
            progGen != lastProgGen_ || mipGen != lastMipGen_ ||
            glm::any(glm::greaterThan(glm::abs(weatherNow - lastWeather_), glm::vec4(0.01f))) ||
            glm::any(glm::greaterThan(glm::abs(surfaceWeatherNow - lastSurfaceWeather_), glm::vec3(0.01f)));
        const bool clipmapShifted =
            prevValid_ && (currentAbs_ != prevAbs_ || (fineEnabled_ && fineCurrentAbs_ != finePrevAbs_));
        const bool hashOnlyDirty = prevValid_ && (chunksHash != lastChunksHash_);
        if (hashOnlyDirty && !hardStructuralDirty && !clipmapShifted) {
            pendingHashRebuild_ = true;
        }
        const bool throttledHashDirty =
            pendingHashRebuild_ && (ctx.time.frameIndex >= lastHashRebuildFrame_ + 12u);

        const bool lightDirty =
            glm::length(sunNow - lastSunDir_) > sunTol ||
            glm::length(moonNow - lastMoonDir_) > sunTol ||
            std::abs(sunLum - lastSunLum_) > 0.02f * std::max(1.0f, lastSunLum_) ||
            std::abs(moonLum - lastMoonLum_) > 0.02f * std::max(1e-3f, lastMoonLum_);
        if (hardStructuralDirty || clipmapShifted || throttledHashDirty || lightDirty) {
            if (hardStructuralDirty) {
                rebuildPasses_ = 3;
            } else if (clipmapShifted) {
                rebuildPasses_ = std::max(rebuildPasses_, 2);
            } else {
                rebuildPasses_ = std::max(rebuildPasses_, 1);
            }
            if (hardStructuralDirty || clipmapShifted || throttledHashDirty) {
                lastChunksHash_       = chunksHash;
                lastHashRebuildFrame_ = ctx.time.frameIndex;
                pendingHashRebuild_   = false;
            }
            forceRebuild_       = false;
            lastAtmoAvailable_  = atmoAvailable_;
            lastInjectFoliage_  = injectFoliage_;
            lastFoliageDensity_ = foliageDensity_;
            lastFineEnabled_    = fineEnabled_;
            lastMultiBounce_    = multiBounce_;
            lastTsAvail_        = tsAvail;
            lastCsAvail_        = csAvail;
            lastProgGen_        = progGen;
            lastMipGen_         = mipGen;
            lastSunDir_         = sunNow;
            lastMoonDir_        = moonNow;
            lastSunLum_         = sunLum;
            lastMoonLum_        = moonLum;
            lastWeather_        = weatherNow;
            lastSurfaceWeather_ = surfaceWeatherNow;
        }

        const bool       rebuilding = (rebuildPasses_ > 0 || !prevValid_);
        const glm::ivec3 activeAbs1 = rebuilding ? currentAbs_ : prevAbs_;
        const glm::ivec3 activeAbs0 = rebuilding ? fineCurrentAbs_ : finePrevAbs_;
        const glm::vec3  extent1(kDimX * kVoxelSize, kDimY * kVoxelSize, kDimZ * kVoxelSize);
        const glm::vec3  extent0(kFineDimX * kFineVoxelSize, kFineDimY * kFineVoxelSize, kFineDimZ * kFineVoxelSize);

        params_.gridMin       = glm::vec4(glm::vec3(activeAbs1 - originVox1) * kVoxelSize, kVoxelSize);
        params_.gridExtent    = glm::vec4(extent1, 1.0f);
        params_.gridInvExtent = glm::vec4(1.0f / extent1, kMaxConeLod);
        params_.prevGridMin   = glm::vec4(glm::vec3(prevAbs_ - originVox1) * kVoxelSize, prevValid_ ? 1.0f : 0.0f);

        params_.fineGridMin       = glm::vec4(glm::vec3(activeAbs0 - originVox0) * kFineVoxelSize, kFineVoxelSize);
        params_.fineGridExtent    = glm::vec4(extent0, fineEnabled_ ? 1.0f : 0.0f);
        params_.fineGridInvExtent = glm::vec4(1.0f / extent0, kMaxConeLod);
        params_.finePrevGridMin   = glm::vec4(glm::vec3(finePrevAbs_ - originVox0) * kFineVoxelSize,
                                              (fineEnabled_ && finePrevValid_) ? 1.0f : 0.0f);

        SharedLighting().voxelFineAvailable = fineEnabled_ && finePrevValid_;
    }

    void Render(EngineContext& ctx) override {
        if (!program_ || !program_->IsValid() || !mipProgram_ || !mipProgram_->IsValid()) {
            ctx.blackboard.UnpublishIfProducer(env::bb::VoxelGrid, kProducer);
            prevValid_                          = false;
            finePrevValid_                      = false;
            SharedLighting().voxelFineAvailable = false;
            return;
        }

        ubo_.UploadObject(params_);
        ubo_.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::VoxelParams);

        if (rebuildPasses_ <= 0 && prevValid_) {
            rebuiltThisFrame_ = false;
            return;
        }
        rebuiltThisFrame_ = true;

        gpu::Texture3D& prev     = grids_[current_ ^ 1];
        gpu::Texture3D& prevFine = fineGrids_[current_ ^ 1];
        gpu::Texture3D& dst      = grids_[current_];
        gpu::Texture3D& dstFine  = fineGrids_[current_];

        const LightingShared& sh = SharedLighting();
        const core::RenderBlackboard& bb = ctx.blackboard;
        const GLuint neutralBiome = bb.FallbackTexture(bb::Fallback::NeutralBiomeHydro).id;

        auto bindInjectionContext = [&]() {
            prev.BindUnit(env::bind::tex::VoxelGrid);
            prevFine.BindUnit(env::bind::tex::CloudDetailNoise);
            bb.BindTexture(env::bb::AtmoTransmittanceLUT, env::bind::tex::AtmoTransmittance);
            bb.BindTexture(env::bb::AtmoSkyViewLUT, env::bind::tex::AtmoSkyView);
            bb.BindTexture(env::bb::CloudShadowMap, env::bind::tex::CloudShadow);
            const GLuint tsTex = (sh.terrainShadowEnabled && sh.terrainShadowValid && sh.terrainShadowTex != 0)
                                   ? sh.terrainShadowTex
                                   : bb.FallbackTexture(bb::Fallback::Black).id;
            glBindTextureUnit(env::bind::tex::TerrainMaterialArray, tsTex);
        };

        const gpu::ShaderProgram& p = *program_;
        p.Set("uAtmoAvailable", atmoAvailable_);
        p.Set("uFoliageDensity", foliageDensity_);
        p.Set("uMultiBounceStrength", multiBounce_);

        const glm::vec2 tsOriginRel =
            glm::vec2(sh.terrainShadowOriginChunk - ctx.renderOriginChunk) * kChunkSizeMeters;
        const bool tsValid = sh.terrainShadowEnabled && sh.terrainShadowValid && sh.terrainShadowTex != 0 &&
                             sh.terrainShadowExtent > 0.0f;
        p.Set("uTerrainShadowOrigin", tsOriginRel);
        p.Set("uTerrainShadowExtent", sh.terrainShadowExtent);
        p.Set("uTerrainShadowTexel", sh.terrainShadowTexelSize);
        p.Set("uTerrainShadowLight", sh.terrainShadowLight);
        p.Set("uTerrainShadowValid", tsValid ? 1 : 0);

        const glm::vec2 csShift = glm::vec2(sh.cloudShadowOriginChunk - ctx.renderOriginChunk) * kChunkSizeMeters;
        const bool csValid = sh.cloudShadowValid && bb.IsPublished(env::bb::CloudShadowMap);
        p.Set("uCloudShadowOrigin", sh.cloudShadowOrigin + csShift);
        p.Set("uCloudLayerAltitude", sh.cloudLayerAltitude);
        p.Set("uCloudShadowExtent", sh.cloudShadowExtent);
        p.Set("uCloudShadowLight", sh.cloudShadowLight);
        p.Set("uCloudShadowValid", csValid ? 1 : 0);

        auto injectLevel = [&](int clipLevel, gpu::Texture3D& target, const std::vector<ChunkItem>& list,
                               float voxelSize, int dimY, float gridY0, int& outChunks,
                               std::uint32_t& outInst) {
            bindInjectionContext();
            target.Clear(GL_RGBA, GL_FLOAT, nullptr);
            target.BindImage(env::bind::image::AtmoLutOut, GL_READ_WRITE, 0, GL_TRUE, 0, GL_RGBA16F);

            const int    voxPerChunk = static_cast<int>(kChunkSizeMeters / voxelSize + 0.5f);
            const GLuint colsPerChunk = static_cast<GLuint>(voxPerChunk * voxPerChunk);

            p.Set("uClipLevel", clipLevel);
            p.Set("uPass", 0);
            const GLuint pid            = p.Id();
            const GLint  locChunkOffset = p.UniformLocation("uChunkOffset");
            outChunks = 0;
            for (const ChunkItem& item : list) {
                const ChunkGpuResources* res   = Resources(ctx, item);
                const auto*              state = ctx.registry.try_get<ChunkStateComponent>(item.entity);
                if (!res || !state) continue;
                const bool hasBiome = (state->readyMask & ChunkReady::BiomeHydro) != 0 && res->biomeHydroTex != 0;
                glBindTextureUnit(env::bind::tex::HeightNormal, res->heightNormalTex);
                glBindTextureUnit(env::bind::tex::BiomeHydro, hasBiome ? res->biomeHydroTex : neutralBiome);
                if (locChunkOffset >= 0) glProgramUniform3fv(pid, locChunkOffset, 1, &item.offset.x);
                p.Dispatch(gpu::ShaderProgram::GroupCount(colsPerChunk, 64));
                ++outChunks;
            }
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

            outInst = 0;
            foliageItems_.clear();
            if (injectFoliage_) {
                for (const ChunkItem& item : list) {
                    const ChunkGpuResources* res   = Resources(ctx, item);
                    const auto*              state = ctx.registry.try_get<ChunkStateComponent>(item.entity);
                    if (!res || !state || (state->readyMask & ChunkReady::Foliage) == 0) continue;
                    if (res->foliageInstanceSSBO == 0 || res->foliageIndirectCmdBuffer == 0 ||
                        res->foliageInstanceCapacity == 0 || res->foliageCommandCount == 0)
                        continue;
                    foliageItems_.push_back({res, item.offset, FoliageYRange(item.heightRange, voxelSize, dimY, gridY0)});
                }
            }
            if (!foliageItems_.empty()) {
                const std::size_t dispatchCount = std::min(foliageItems_.size(), kMaxFoliageDispatchCmds);

                dispatchCmds_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::Dev2Scratch);
                p.Set("uPass", 3);
                for (std::size_t i = 0; i < dispatchCount; ++i) {
                    const FoliageItem& f = foliageItems_[i];
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds,
                                     f.res->foliageIndirectCmdBuffer);
                    p.Set("uCommandCount", f.res->foliageCommandCount);
                    p.Set("uDispatchBase", static_cast<std::uint32_t>(i * 4u));
                    p.Dispatch(1, 1, 1);
                }
                glMemoryBarrier(GL_COMMAND_BARRIER_BIT);

                foliageAccum_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::Dev2Scratch);
                p.Set("uPass", 1);
                for (std::size_t i = 0; i < dispatchCount; ++i) {
                    const FoliageItem& f = foliageItems_[i];
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageInstances, f.res->foliageInstanceSSBO);
                    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::FoliageIndirectCmds,
                                     f.res->foliageIndirectCmdBuffer);
                    p.Set("uChunkOffset", f.offset);
                    p.Set("uFoliageYRange", f.yRange);
                    p.Set("uInstanceCapacity", f.res->foliageInstanceCapacity);
                    p.Set("uCommandCount", f.res->foliageCommandCount);
                    p.DispatchIndirect(dispatchCmds_.Id(), static_cast<GLintptr>(i) * 16);
                    outInst += f.res->foliageInstanceCapacity;
                }
                glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
                glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

                p.Set("uPass", 2);
                for (std::size_t i = 0; i < dispatchCount; ++i) {
                    const FoliageItem& f = foliageItems_[i];
                    p.Set("uChunkOffset", f.offset);
                    p.Set("uFoliageYRange", f.yRange);
                    const auto layers = static_cast<std::uint32_t>(f.yRange.y - f.yRange.x + 1);
                    p.Dispatch(gpu::ShaderProgram::GroupCount(colsPerChunk * layers, 64));
                }
            }

            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT |
                            GL_SHADER_STORAGE_BARRIER_BIT);
            GenerateMips(target);
        };

        // Niveau 1 (8 m)
        injectLevel(1, dst, chunks_, kVoxelSize, kDimY, params_.gridMin.y, chunksInjected_, instancesDispatched_);
        // Niveau 0 (2 m canopée proche)
        if (fineEnabled_) {
            injectLevel(0, dstFine, fineChunks_, kFineVoxelSize, kFineDimY, params_.fineGridMin.y,
                        fineChunksInjected_, fineInstancesDispatched_);
        } else {
            fineChunksInjected_      = 0;
            fineInstancesDispatched_ = 0;
        }

        ctx.blackboard.PublishTexture(env::bb::VoxelGrid, dst, kProducer);
        SharedLighting().voxelGridFineTex   = dstFine.Id();
        SharedLighting().voxelFineAvailable = fineEnabled_;
        prevAbs_                            = currentAbs_;
        finePrevAbs_                        = fineCurrentAbs_;
        prevValid_                          = true;
        finePrevValid_                      = fineEnabled_;
        current_ ^= 1;
        if (rebuildPasses_ > 0) --rebuildPasses_;
    }

    void Shutdown(EngineContext& ctx) override {
        ctx.blackboard.UnpublishIfProducer(env::bb::VoxelGrid, kProducer);
        grids_[0].Destroy();
        grids_[1].Destroy();
        fineGrids_[0].Destroy();
        fineGrids_[1].Destroy();
        ubo_.Destroy();
        foliageAccum_.Destroy();
        dispatchCmds_.Destroy();
        program_ = mipProgram_ = nullptr;
        SharedLighting().voxelGridFineTex   = 0;
        SharedLighting().voxelFineAvailable = false;
    }

    void OnGui(EngineContext& ctx) override {
        ImGui::SeparatorText("Clipmap Niveau 1 (Macro 8 m)");
        ImGui::Text("L1 : %dx%dx%d voxels de %.0f m (%.0f m)", kDimX, kDimY, kDimZ, kVoxelSize, kDimX * kVoxelSize);
        ImGui::Text("Altitudes L1 : %.0f m -> %.0f m | Chunks : %d | Inst : %u",
                    currentAbs_.y * kVoxelSize, (currentAbs_.y + kDimY) * kVoxelSize, chunksInjected_,
                    instancesDispatched_);

        ImGui::SeparatorText("Clipmap Niveau 0 (Canopee 2 m)");
        ImGui::Checkbox("Activer Clipmap fin L0 (2 m)", &fineEnabled_);
        ImGui::Text("L0 : %dx%dx%d voxels de %.0f m (%.0f m)", kFineDimX, kFineDimY, kFineDimZ, kFineVoxelSize,
                    kFineDimX * kFineVoxelSize);
        ImGui::Text("Altitudes L0 : %.0f m -> %.0f m | Chunks : %d | Inst : %u",
                    fineCurrentAbs_.y * kFineVoxelSize, (fineCurrentAbs_.y + kFineDimY) * kFineVoxelSize,
                    fineChunksInjected_, fineInstancesDispatched_);

        ImGui::SeparatorText("Cache & Eclairage");
        ImGui::Text("Etat : %s", rebuiltThisFrame_ ? "reconstruit" : "en cache");
        ImGui::Checkbox("Cache VXGI (recalcul si changement)", &cacheEnabled_);
        ImGui::SameLine();
        if (ImGui::SmallButton("Forcer recalcul")) forceRebuild_ = true;
        ImGui::SliderFloat("Rebond multi-bounce", &multiBounce_, 0.0f, 3.0f, "%.2f");
        ImGui::Checkbox("Injecter la vegetation", &injectFoliage_);
        ImGui::SliderFloat("Densite (opacite)", &foliageDensity_, 0.0f, 4.0f);
        if (ImGui::Button("Inspecter voxel.grid (L1)")) ctx.blackboard.Inspect(env::bb::VoxelGrid);
    }

private:
    struct ChunkItem {
        entt::entity entity = entt::null;
        glm::vec3    offset{0.0f};
        glm::vec2    heightRange{0.0f};
    };
    struct FoliageItem {
        const ChunkGpuResources* res = nullptr;
        glm::vec3                offset{0.0f};
        glm::ivec2               yRange{0};
    };

    static glm::ivec2 FoliageYRange(const glm::vec2& heightRange, float voxelSize, int dimY, float gridY0) {
        if (heightRange.x == 0.0f && heightRange.y == 0.0f) return {0, dimY - 1};
        const int lo = FloorToVoxel(heightRange.x - gridY0, voxelSize);
        const int hi = FloorToVoxel(heightRange.y + kMaxFoliageHeight - gridY0, voxelSize);
        return {std::clamp(lo, 0, dimY - 1), std::clamp(hi, 0, dimY - 1)};
    }

    void GenerateMips(gpu::Texture3D& grid) {
        grid.BindUnit(env::bind::tex::VoxelGrid);
        for (GLint level = 1; level < grid.Levels(); level += 2) {
            const bool writeSecond = (level + 1) < grid.Levels();
            grid.BindImage(env::bind::image::AtmoLutOut, GL_WRITE_ONLY, level, GL_TRUE, 0, GL_RGBA16F);
            grid.BindImage(env::bind::image::IblOut, GL_WRITE_ONLY, writeSecond ? level + 1 : level, GL_TRUE, 0,
                           GL_RGBA16F);
            mipProgram_->Set("uSrcLevel", static_cast<int>(level - 1));
            mipProgram_->Set("uWriteSecond", writeSecond);
            mipProgram_->Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(grid.LevelWidth(level)), 4),
                                  gpu::ShaderProgram::GroupCount(static_cast<GLuint>(grid.LevelHeight(level)), 4),
                                  gpu::ShaderProgram::GroupCount(static_cast<GLuint>(grid.LevelDepth(level)), 4));
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        }
    }

    static const ChunkGpuResources* Resources(EngineContext& ctx, const ChunkItem& item) {
        if (!ctx.registry.valid(item.entity)) return nullptr;
        return ctx.registry.try_get<ChunkGpuResources>(item.entity);
    }

    gpu::ShaderProgram*           program_    = nullptr;
    gpu::ShaderProgram*           mipProgram_ = nullptr;
    std::array<gpu::Texture3D, 2> grids_;
    std::array<gpu::Texture3D, 2> fineGrids_;
    gpu::GpuBuffer                ubo_;
    gpu::GpuBuffer                foliageAccum_;
    gpu::GpuBuffer                dispatchCmds_;
    int                           current_ = 0;

    std::vector<ChunkItem>   chunks_;
    std::vector<ChunkItem>   fineChunks_;
    std::vector<FoliageItem> foliageItems_;
    VoxelParamsUBO           params_{};
    glm::ivec3               currentAbs_{0};
    glm::ivec3               prevAbs_{0};
    glm::ivec3               fineCurrentAbs_{0};
    glm::ivec3               finePrevAbs_{0};
    bool                     prevValid_               = false;
    bool                     finePrevValid_           = false;
    bool                     atmoAvailable_           = false;
    bool                     rebuiltThisFrame_        = false;
    bool                     forceRebuild_            = false;
    int                      rebuildPasses_           = 2;
    std::uint64_t            lastChunksHash_          = 0;
    std::uint64_t            lastHashRebuildFrame_    = 0;
    bool                     pendingHashRebuild_      = false;
    bool                     lastAtmoAvailable_       = false;
    bool                     lastInjectFoliage_       = true;
    float                    lastFoliageDensity_      = -1.0f;
    bool                     lastFineEnabled_         = true;
    float                    lastMultiBounce_         = -1.0f;
    bool                     lastTsAvail_             = false;
    bool                     lastCsAvail_             = false;
    std::uint32_t            lastProgGen_             = 0;
    std::uint32_t            lastMipGen_              = 0;
    glm::vec3                lastSunDir_{0.0f};
    glm::vec3                lastMoonDir_{0.0f};
    float                    lastSunLum_              = -1.0f;
    float                    lastMoonLum_             = -1.0f;
    glm::vec4                lastWeather_{-1.0f};
    glm::vec3                lastSurfaceWeather_{0.0f};
    int                      chunksInjected_          = 0;
    std::uint32_t            instancesDispatched_     = 0;
    int                      fineChunksInjected_      = 0;
    std::uint32_t            fineInstancesDispatched_ = 0;

    // Paramètres (OnGui)
    bool  fineEnabled_    = true;
    bool  cacheEnabled_   = true;
    bool  injectFoliage_  = true;
    float foliageDensity_ = 1.0f;
    float multiBounce_    = 1.0f;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(VoxelIlluminationSystem, PassStage::LightingWater, -10);
}  // namespace env::render

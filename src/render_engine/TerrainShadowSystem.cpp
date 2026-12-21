// =============================================================================
//  src/render_engine/TerrainShadowSystem.cpp                           [DEV 2]
//  Stage : LightingWater (ordre -15, avant VoxelIlluminationSystem)
//
//  Rôle : carte d'ombre macro du relief en espace monde sur l'ensemble des
//  chunks résidents (jusqu'à 10–20 km, y compris hors champ caméra).
//    * Passe 0 (terrain_shadow_mosaic.comp) : assemble les hauteurs de tous les
//      chunks prêts dans une mosaïque 2D 1280×1280 (GL_R32F, 8 m ou 16 m/texel).
//      Recalculée uniquement si les chunks chargés ou la fenêtre changent.
//    * Passe 1 (terrain_shadow_sweep.comp)  : balayage directionnel exact le
//      long de -L en un seul dispatch (GL_RG16F : R = altitude d'ombre amont,
//      G = distance horizontale à la crête occultante). Recalculée uniquement si
//      la mosaïque ou la direction de l'astre dominant change.
//
//  RÈGLE : ce fichier n'inclut jamais src/world_engine/ (vérifié au build).
// =============================================================================
#include <imgui.h>
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <entt/entt.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "contracts/GpuBindings.hpp"
#include "core/SystemRegistry.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/Texture2D.hpp"
#include "render_engine/LightingShared.hpp"

namespace env::render {
namespace {

constexpr int   kMosaicSize  = 1280;
constexpr float kSentinelAlt = -10000.0f;

std::uint64_t Mix64(std::uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int FloorDiv(int a, int b) noexcept {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

class TerrainShadowSystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        mosaicProg_   = &ctx.shaders.LoadCompute("render.terrain_shadow_mosaic",   "render/terrain_shadow_mosaic.comp");
        sweepProg_    = &ctx.shaders.LoadCompute("render.terrain_shadow_sweep",    "render/terrain_shadow_sweep.comp");
        resampleProg_ = &ctx.shaders.LoadCompute("render.terrain_shadow_resample", "render/terrain_shadow_resample.comp");

        gpu::Texture2D::Desc hDesc;
        hDesc.width          = kMosaicSize;
        hDesc.height         = kMosaicSize;
        hDesc.internalFormat = GL_R32F;
        hDesc.levels         = 1;
        hDesc.sampler        = gpu::SamplerDesc::Nearest();
        hDesc.debugName      = "terrainShadow.heightMosaic";
        heightMosaic_.Create(hDesc);

        gpu::Texture2D::Desc sDesc;
        sDesc.width          = kMosaicSize;
        sDesc.height         = kMosaicSize;
        sDesc.internalFormat = GL_RG16F;
        sDesc.levels         = 1;
        sDesc.sampler        = gpu::SamplerDesc::Nearest();
        sDesc.debugName      = "terrainShadow.rawShadowMap";
        rawShadowMap_.Create(sDesc);

        sDesc.debugName      = "terrainShadow.shadowMap";
        shadowMap_.Create(sDesc);
    }

    void Update(EngineContext& ctx) override {
        LightingShared& sh = SharedLighting();
        sh.terrainShadowFrame = ctx.time.frameIndex;

        chunks_.clear();
        std::uint64_t chunksHash = 0;
        int minCx = std::numeric_limits<int>::max();
        int maxCx = std::numeric_limits<int>::lowest();
        int minCz = std::numeric_limits<int>::max();
        int maxCz = std::numeric_limits<int>::lowest();

        const bool skipMock = sh.hideMockWhenWorldReady && HasReadyWorldChunks(ctx.registry);
        auto view = ctx.registry.view<const ChunkCoordComponent, const ChunkStateComponent, const ChunkGpuResources>();
        for (const entt::entity e : view) {
            if (skipMock && ctx.registry.all_of<MockChunkTag>(e)) continue;
            const auto& [coord, state, res] = view.get(e);
            if (state.state == ChunkState::Evicting) continue;
            if ((state.readyMask & ChunkReady::HeightNormal) == 0 || res.heightNormalTex == 0) continue;

            minCx = std::min(minCx, coord.coord.x);
            maxCx = std::max(maxCx, coord.coord.x);
            minCz = std::min(minCz, coord.coord.y);
            maxCz = std::max(maxCz, coord.coord.y);

            const std::uint64_t key =
                Mix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(coord.coord.x)) |
                      (static_cast<std::uint64_t>(static_cast<std::uint32_t>(coord.coord.y)) << 32)) ^
                Mix64(static_cast<std::uint64_t>(state.generation) |
                      (static_cast<std::uint64_t>(state.readyMask) << 32)) ^
                Mix64(static_cast<std::uint64_t>(res.heightNormalTex));
            chunksHash ^= key;
            chunks_.push_back({coord.coord, res.heightNormalTex});
        }
        chunksHash ^= Mix64(static_cast<std::uint64_t>(chunks_.size()));

        if (chunks_.empty()) {
            mosaicValid_ = false;
            sweepValid_  = false;
            return;
        }

        const int spanX   = maxCx - minCx + 1;
        const int spanZ   = maxCz - minCz + 1;
        const int maxSpan = std::max(spanX, spanZ);

        texelsPerChunk_ = (maxSpan <= 40) ? 32 : 16;
        gridChunks_     = kMosaicSize / texelsPerChunk_;
        texelSize_      = kChunkSizeMeters / static_cast<float>(texelsPerChunk_);
        extent_         = static_cast<float>(gridChunks_) * kChunkSizeMeters;

        const glm::ivec2 camChunk = WorldToChunk(
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition));
        const bool needRecenter =
            !mosaicValid_ || texelsPerChunk_ != lastTexelsPerChunk_ ||
            (spanX <= gridChunks_ && (minCx < originChunk_.x || maxCx >= originChunk_.x + gridChunks_)) ||
            (spanZ <= gridChunks_ && (minCz < originChunk_.y || maxCz >= originChunk_.y + gridChunks_)) ||
            (spanX > gridChunks_ && std::abs(camChunk.x - (originChunk_.x + gridChunks_ / 2)) > 4) ||
            (spanZ > gridChunks_ && std::abs(camChunk.y - (originChunk_.y + gridChunks_ / 2)) > 4);

        if (needRecenter) {
            if (spanX <= gridChunks_) {
                originChunk_.x = FloorDiv(minCx + maxCx + 1 - gridChunks_, 2);
            } else {
                originChunk_.x = camChunk.x - gridChunks_ / 2;
            }
            if (spanZ <= gridChunks_) {
                originChunk_.y = FloorDiv(minCz + maxCz + 1 - gridChunks_, 2);
            } else {
                originChunk_.y = camChunk.y - gridChunks_ / 2;
            }
        }

        const glm::vec3 sunRaw(ctx.environment.sunDirIlluminance);
        const glm::vec3 moonRaw(ctx.environment.moonDirPhase);
        const glm::vec3 sunDir  = glm::length(sunRaw) > 1e-4f ? glm::normalize(sunRaw) : glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 moonDir = glm::length(moonRaw) > 1e-4f ? glm::normalize(moonRaw) : glm::vec3(0.0f, -1.0f, 0.0f);
        const bool      sunUp   = sunDir.y > -0.02f;
        lightDir_               = sunUp ? sunDir : moonDir;
        lightActive_            = sunUp || (moonDir.y > -0.02f);

        const std::uint32_t mosaicGen   = mosaicProg_   ? mosaicProg_->Generation()   : 0u;
        const std::uint32_t sweepGen    = sweepProg_    ? sweepProg_->Generation()    : 0u;
        const std::uint32_t resampleGen = resampleProg_ ? resampleProg_->Generation() : 0u;
        constexpr float     kLightTol   = 4e-4f;

        const bool immediateMosaic = !mosaicValid_ || forceRebuild_ ||
                                     originChunk_ != lastOriginChunk_ ||
                                     texelsPerChunk_ != lastTexelsPerChunk_ ||
                                     mosaicGen != lastMosaicGen_;
        const bool streamChanged = (chunksHash != lastChunksHash_);
        if (streamChanged && !immediateMosaic) {
            pendingMosaicRefresh_ = true;
        }
        const bool throttledRefresh =
            pendingMosaicRefresh_ && (ctx.time.frameIndex >= lastMosaicRebuildFrame_ + 8u);

        mosaicDirty_ = immediateMosaic || throttledRefresh;

        sweepDirty_ = mosaicDirty_ || !sweepValid_ ||
                      (lightActive_ && (!lastLightActive_ || glm::length(lightDir_ - lastLightDir_) > kLightTol)) ||
                      sweepGen != lastSweepGen_ || resampleGen != lastResampleGen_;

        if (mosaicDirty_) {
            lastChunksHash_         = chunksHash;
            lastOriginChunk_        = originChunk_;
            lastTexelsPerChunk_     = texelsPerChunk_;
            lastMosaicGen_          = mosaicGen;
            lastMosaicRebuildFrame_ = ctx.time.frameIndex;
            pendingMosaicRefresh_   = false;
            forceRebuild_           = false;
        }
        if (sweepDirty_) {
            lastLightActive_ = lightActive_;
            if (lightActive_) lastLightDir_ = lightDir_;
            lastSweepGen_    = sweepGen;
            lastResampleGen_ = resampleGen;
        }
    }

    void Render(EngineContext&) override {
        LightingShared& sh = SharedLighting();
        rebuiltMosaicThisFrame_ = false;
        rebuiltSweepThisFrame_  = false;

        if (!sh.terrainShadowEnabled || !mosaicProg_ || !mosaicProg_->IsValid() || !sweepProg_ ||
            !sweepProg_->IsValid() || !resampleProg_ || !resampleProg_->IsValid() || chunks_.empty() || !lightActive_) {
            sh.terrainShadowValid = false;
            return;
        }

        if (mosaicDirty_) {
            heightMosaic_.Clear(GL_RED, GL_FLOAT, &kSentinelAlt);
            heightMosaic_.BindImage(env::bind::image::AtmoLutOut, GL_WRITE_ONLY, 0, GL_R32F);

            const gpu::ShaderProgram& mp = *mosaicProg_;
            mp.Set("uTexelsPerChunk", texelsPerChunk_);
            mp.Set("uMosaicSize", kMosaicSize);
            const GLuint pid       = mp.Id();
            const GLint  locOffset = mp.UniformLocation("uDstOffset");
            const GLuint groups    = gpu::ShaderProgram::GroupCount(static_cast<std::uint32_t>(texelsPerChunk_), 8);

            chunksInjected_ = 0;
            for (const ChunkItem& item : chunks_) {
                const glm::ivec2 rel = item.coord - originChunk_;
                if (rel.x < 0 || rel.x >= gridChunks_ || rel.y < 0 || rel.y >= gridChunks_) continue;
                const glm::ivec2 dstOffset = rel * texelsPerChunk_;
                glBindTextureUnit(env::bind::tex::HeightNormal, item.heightNormalTex);
                if (locOffset >= 0) glProgramUniform2iv(pid, locOffset, 1, &dstOffset.x);
                mp.Dispatch(groups, groups, 1);
                ++chunksInjected_;
            }
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            mosaicValid_            = true;
            mosaicDirty_            = false;
            rebuiltMosaicThisFrame_ = true;
        }

        if (sweepDirty_) {
            const float hLen = glm::length(glm::vec2(lightDir_.x, lightDir_.z));
            if (hLen < 1e-4f || lightDir_.y > 0.999f) {
                const float clearShadow[2] = {kSentinelAlt, 0.0f};
                shadowMap_.Clear(GL_RG, GL_FLOAT, clearShadow);
            } else {
                heightMosaic_.BindUnit(env::bind::tex::HeightNormal);
                rawShadowMap_.BindImage(env::bind::image::AtmoLutOut, GL_WRITE_ONLY, 0, GL_RG16F);
                const gpu::ShaderProgram& sp = *sweepProg_;
                sp.Set("uLightDir", lightDir_);
                sp.Set("uTexelSize", texelSize_);
                sp.Set("uGridSize", kMosaicSize);
                sp.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<std::uint32_t>(2 * kMosaicSize + 4), 64), 1, 1);
                glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

                heightMosaic_.BindUnit(env::bind::tex::HeightNormal);
                rawShadowMap_.BindUnit(env::bind::tex::TerrainMaterialArray);
                shadowMap_.BindImage(env::bind::image::AtmoLutOut, GL_WRITE_ONLY, 0, GL_RG16F);
                const gpu::ShaderProgram& rp = *resampleProg_;
                rp.Set("uLightDir", lightDir_);
                rp.Set("uGridSize", kMosaicSize);
                const GLuint rGroups = gpu::ShaderProgram::GroupCount(static_cast<std::uint32_t>(kMosaicSize), 16);
                rp.Dispatch(rGroups, rGroups, 1);
                glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
            }
            sweepValid_            = true;
            sweepDirty_            = false;
            rebuiltSweepThisFrame_ = true;
        }

        sh.terrainShadowValid       = true;
        sh.terrainShadowTex         = shadowMap_.Id();
        sh.terrainShadowOriginChunk = originChunk_;
        sh.terrainShadowExtent      = extent_;
        sh.terrainShadowTexelSize   = texelSize_;
        sh.terrainShadowLight       = lastLightDir_;
    }

    void Shutdown(EngineContext&) override {
        heightMosaic_.Destroy();
        rawShadowMap_.Destroy();
        shadowMap_.Destroy();
        LightingShared& sh    = SharedLighting();
        sh.terrainShadowValid = false;
        sh.terrainShadowTex   = 0;
        mosaicProg_           = nullptr;
        sweepProg_            = nullptr;
        resampleProg_         = nullptr;
    }

    void OnGui(EngineContext&) override {
        LightingShared& sh = SharedLighting();
        ImGui::Checkbox("Activer ombre macro", &sh.terrainShadowEnabled);
        ImGui::Text("Emprise : %.2f km (%dx%d chunks, %.0f m/texel)", extent_ * 0.001f, gridChunks_, gridChunks_,
                    texelSize_);
        ImGui::Text("Chunks injectes : %d", chunksInjected_);
        ImGui::Text("Cache : mosaique=%s | balayage=%s",
                    rebuiltMosaicThisFrame_ ? "rebuild" : "cache",
                    rebuiltSweepThisFrame_  ? "rebuild" : "cache");
        if (ImGui::Button("Forcer recalcul")) forceRebuild_ = true;
    }

private:
    struct ChunkItem {
        glm::ivec2 coord{0};
        GLuint     heightNormalTex = 0;
    };

    gpu::ShaderProgram* mosaicProg_   = nullptr;
    gpu::ShaderProgram* sweepProg_    = nullptr;
    gpu::ShaderProgram* resampleProg_ = nullptr;
    gpu::Texture2D      heightMosaic_;
    gpu::Texture2D      rawShadowMap_;
    gpu::Texture2D      shadowMap_;

    std::vector<ChunkItem> chunks_;
    glm::ivec2             originChunk_{0};
    int                    texelsPerChunk_ = 32;
    int                    gridChunks_     = 40;
    float                  texelSize_      = 8.0f;
    float                  extent_         = 10240.0f;
    glm::vec3              lightDir_{0.0f, 1.0f, 0.0f};
    bool                   lightActive_    = false;

    std::uint64_t lastChunksHash_         = 0;
    std::uint64_t lastMosaicRebuildFrame_ = 0;
    bool          pendingMosaicRefresh_   = false;
    glm::ivec2    lastOriginChunk_{0};
    int           lastTexelsPerChunk_ = 0;
    std::uint32_t lastMosaicGen_      = 0;
    std::uint32_t lastSweepGen_       = 0;
    std::uint32_t lastResampleGen_    = 0;
    glm::vec3     lastLightDir_{0.0f, 1.0f, 0.0f};
    bool          lastLightActive_    = false;

    bool mosaicValid_            = false;
    bool sweepValid_             = false;
    bool mosaicDirty_            = true;
    bool sweepDirty_             = true;
    bool forceRebuild_           = false;
    bool rebuiltMosaicThisFrame_ = false;
    bool rebuiltSweepThisFrame_  = false;
    int  chunksInjected_         = 0;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(TerrainShadowSystem, PassStage::LightingWater, -15);
}  // namespace env::render

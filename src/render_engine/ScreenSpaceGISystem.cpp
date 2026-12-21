// =============================================================================
//  src/render_engine/ScreenSpaceGISystem.cpp                        [DEV 2]
//  Stage : LightingWater (ordre -5, après VXGI -10 et avant DeferredLighting 0)
//
//  Rôle : champ proche SSILVB (Screen-Space Indirect Lighting with Visibility
//  Bitmask, Therrien & Levesque 2023) couvrant l'occlusion de contact et les
//  rebonds rapprochés (sous-bois, troncs, herbe, micro-relief) :
//    1. Pyramide Hi-Z linéaire R32F (min-depth > 0) depuis gbuffer.depth ;
//    2. Tracé demi-résolution 32 bits + collecte radiance HDR N-1 (prevLitHdr_) ;
//    3. Reprojection temporelle demi-résolution avec rejet en profondeur + clamp 3x3 ;
//    4. Débruitage / upsample bilatéral conjoint (profondeur + normale) plein écran.
//
//  RÈGLE : aucune inclusion de world_engine/ et uniquement des appels OpenGL DSA.
// =============================================================================
#include <imgui.h>
#include <glad/glad.h>

#include <algorithm>
#include <cstdint>

#include "contracts/GpuBindings.hpp"
#include "contracts/ISystemModule.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/SystemRegistry.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/Texture2D.hpp"
#include "render_engine/LightingShared.hpp"

namespace env::render {
namespace {

class ScreenSpaceGISystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        hizProg_       = &ctx.shaders.LoadCompute("render.ssilvb_hiz", "render/ssilvb_hiz.comp");
        traceProg_     = &ctx.shaders.LoadCompute("render.ssilvb_trace", "render/ssilvb_trace.comp");
        temporalProg_  = &ctx.shaders.LoadCompute("render.ssilvb_temporal", "render/ssilvb_temporal.comp");
        bilateralProg_ = &ctx.shaders.LoadCompute("render.ssilvb_bilateral", "render/ssilvb_bilateral.comp");
        vxgiHalfProg_  = &ctx.shaders.LoadCompute("render.vxgi_half", "render/vxgi_half.comp");
        surfaceLightingUbo_.Create(sizeof(SurfaceLightingUbo), GL_DYNAMIC_STORAGE_BIT, nullptr,
                                   "ssilvb.surfaceLightingUbo");
    }

    void Update(EngineContext& ctx) override {
        LightingShared&               sh = SharedLighting();
        const core::RenderBlackboard& bb = ctx.blackboard;

        const bool gbufOk = bb.IsPublished(env::bb::GBufferDepth) &&
                            bb.IsPublished(env::bb::GBufferNormal) &&
                            bb.IsPublished(env::bb::GBufferVelocity);
        if (!gbufOk) {
            gbufferReady_       = false;
            sh.ssgiValid        = false;
            sh.ssgiPrevLitValid = false;
            sh.vxgiHalfValid    = false;
            return;
        }

        const core::TextureRef depthRef = bb.GetTexture(env::bb::GBufferDepth);
        gbufferReady_                   = true;
        EnsureTargets(depthRef.size.x, depthRef.size.y);

        sh.ssgiPrevLitTex    = prevLitHdr_.Id();
        sh.ssgiPrevLitWidth  = width_;
        sh.ssgiPrevLitHeight = height_;
        sh.ssgiTex           = finalFull_.Id();

        const std::uint64_t frame = ctx.time.frameIndex;
        if (sh.ssgiPrevLitFrame == ~std::uint64_t{0} || sh.ssgiPrevLitFrame + 1 < frame) {
            sh.ssgiPrevLitValid = false;
        }
        const glm::vec3 sunNow(ctx.environment.sunDirIlluminance);
        const glm::vec3 moonNow(ctx.environment.moonDirPhase);
        if (hasLastLight_ &&
            (glm::length(sunNow - lastSunDir_) > 0.045f || glm::length(moonNow - lastMoonDir_) > 0.045f)) {
            historyValid_       = false;
            sh.ssgiPrevLitValid = false;
        }
        lastSunDir_   = sunNow;
        lastMoonDir_  = moonNow;
        hasLastLight_ = true;
    }

    void Render(EngineContext& ctx) override {
        LightingShared& sh = SharedLighting();
        if (!sh.ssgiEnabled || !gbufferReady_ || !ShadersReady()) {
            sh.ssgiValid     = false;
            sh.vxgiHalfValid = false;
            return;
        }

        const core::RenderBlackboard& bb = ctx.blackboard;
        namespace tex                    = env::bind::tex;
        namespace img                    = env::bind::image;

        // 1. Pyramide Hi-Z (profondeur linéaire, min > 0)
        {
            const gpu::ShaderProgram& p = *hizProg_;
            bb.BindTexture(env::bb::GBufferDepth, tex::GBufferDepth);
            hizDepth_.BindImage(img::AtmoLutOut, GL_WRITE_ONLY, 0);
            p.Set("uPass", 0);
            p.Set("uSrcLevel", 0);
            p.Set("uSrcSize", glm::ivec2(width_, height_));
            p.Set("uDstSize", glm::ivec2(width_, height_));
            p.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(width_), 8),
                       gpu::ShaderProgram::GroupCount(static_cast<GLuint>(height_), 8));
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

            hizDepth_.BindUnit(tex::CloudDetailNoise);
            p.Set("uPass", 1);
            for (int lvl = 1; lvl < hizLevels_; ++lvl) {
                const GLsizei sw = hizDepth_.LevelWidth(lvl - 1);
                const GLsizei shLvl = hizDepth_.LevelHeight(lvl - 1);
                const GLsizei dw = hizDepth_.LevelWidth(lvl);
                const GLsizei dh = hizDepth_.LevelHeight(lvl);
                hizDepth_.BindImage(img::AtmoLutOut, GL_WRITE_ONLY, lvl);
                p.Set("uSrcLevel", lvl - 1);
                p.Set("uSrcSize", glm::ivec2(sw, shLvl));
                p.Set("uDstSize", glm::ivec2(dw, dh));
                p.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(dw), 8),
                           gpu::ShaderProgram::GroupCount(static_cast<GLuint>(dh), 8));
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            }
        }

        const int currIdx = histIndex_;
        const int prevIdx = currIdx ^ 1;

        // 2. Tracé SSILVB demi-résolution (bitmask 32 bits + bounce frame N-1)
        {
            const gpu::ShaderProgram& p = *traceProg_;
            bb.BindTexture(env::bb::GBufferNormal, tex::GBufferNormal);
            bb.BindTexture(env::bb::GBufferVelocity, tex::GBufferVelocity);
            hizDepth_.BindUnit(tex::CloudDetailNoise);
            glBindTextureUnit(tex::FoliageAlbedoAtlas,
                              sh.ssgiPrevLitValid ? prevLitHdr_.Id() : bb.FallbackTexture(bb::Fallback::Black).id);
            rawHalf_.BindImage(img::AtmoLutOut, GL_WRITE_ONLY, 0);
            depthHalf_[currIdx].BindImage(img::IblOut, GL_WRITE_ONLY, 0);

            p.Set("uFullSize", glm::ivec2(width_, height_));
            p.Set("uHalfSize", glm::ivec2(halfWidth_, halfHeight_));
            p.Set("uSliceCount", sliceCount_);
            p.Set("uStepCount", stepCount_);
            p.Set("uHizMaxMip", std::max(hizLevels_ - 1, 0));
            p.Set("uRadius", radius_);
            p.Set("uThickness", thickness_);
            p.Set("uMaxBounceLuma", maxBounceLuma_);
            p.Set("uPrevLitValid", sh.ssgiPrevLitValid ? 1 : 0);
            p.Set("uFrameIndex", static_cast<GLuint>(ctx.time.frameIndex));
            p.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(halfWidth_), 8),
                       gpu::ShaderProgram::GroupCount(static_cast<GLuint>(halfHeight_), 8));
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        }

        // 3. Reprojection temporelle demi-résolution
        {
            const gpu::ShaderProgram& p = *temporalProg_;
            bb.BindTexture(env::bb::GBufferVelocity, tex::GBufferVelocity);
            rawHalf_.BindUnit(tex::CloudDetailNoise);
            historyHalf_[prevIdx].BindUnit(tex::FoliageAlbedoAtlas);
            depthHalf_[currIdx].BindUnit(tex::TerrainMaterialArray);
            depthHalf_[prevIdx].BindUnit(tex::BlueNoise);
            historyHalf_[currIdx].BindImage(img::AtmoLutOut, GL_WRITE_ONLY, 0);

            p.Set("uFullSize", glm::ivec2(width_, height_));
            p.Set("uHalfSize", glm::ivec2(halfWidth_, halfHeight_));
            p.Set("uHistoryValid", historyValid_ ? 1 : 0);
            p.Set("uTemporalAlpha", temporalAlpha_);
            p.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(halfWidth_), 8),
                       gpu::ShaderProgram::GroupCount(static_cast<GLuint>(halfHeight_), 8));
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        }

        // 4. Upsample & débruitage bilatéral conjoint plein écran
        {
            const gpu::ShaderProgram& p = *bilateralProg_;
            bb.BindTexture(env::bb::GBufferNormal, tex::GBufferNormal);
            hizDepth_.BindUnit(tex::CloudDetailNoise);
            historyHalf_[currIdx].BindUnit(tex::FoliageAlbedoAtlas);
            depthHalf_[currIdx].BindUnit(tex::TerrainMaterialArray);
            finalFull_.BindImage(img::AtmoLutOut, GL_WRITE_ONLY, 0);

            p.Set("uFullSize", glm::ivec2(width_, height_));
            p.Set("uHalfSize", glm::ivec2(halfWidth_, halfHeight_));
            p.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(width_), 8),
                       gpu::ShaderProgram::GroupCount(static_cast<GLuint>(height_), 8));
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
        }

        // 5. VXGI demi-résolution + upsample bilatéral conjoint (réutilise ssilvb_bilateral.comp)
        sh.vxgiHalfValid = false;
        if (sh.voxelGI && sh.voxelAvailable && vxgiHalfProg_ && vxgiHalfProg_->IsValid() &&
            vxgiHalf_.IsValid() && vxgiFull_.IsValid()) {
            // flags1.z vaut 1 ici (sh.vxgiHalfValid == false) afin que vxgi_half.comp trace les 5 cônes.
            surfaceLightingUbo_.UploadObject(BuildSurfaceLightingUbo(ctx.renderOriginChunk));
            surfaceLightingUbo_.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::PostParams);
            BindSurfaceLightingResources(bb);
            bb.BindTexture(env::bb::GBufferNormal, tex::GBufferNormal);
            vxgiHalf_.BindImage(img::AtmoLutOut, GL_WRITE_ONLY, 0);

            const gpu::ShaderProgram& vp = *vxgiHalfProg_;
            vp.Set("uFullSize", glm::ivec2(width_, height_));
            vp.Set("uHalfSize", glm::ivec2(halfWidth_, halfHeight_));
            vp.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(halfWidth_), 8),
                        gpu::ShaderProgram::GroupCount(static_cast<GLuint>(halfHeight_), 8));
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

            const gpu::ShaderProgram& bp = *bilateralProg_;
            bb.BindTexture(env::bb::GBufferNormal, tex::GBufferNormal);
            hizDepth_.BindUnit(tex::CloudDetailNoise);
            vxgiHalf_.BindUnit(tex::FoliageAlbedoAtlas);
            depthHalf_[currIdx].BindUnit(tex::TerrainMaterialArray);
            vxgiFull_.BindImage(img::AtmoLutOut, GL_WRITE_ONLY, 0);

            bp.Set("uFullSize", glm::ivec2(width_, height_));
            bp.Set("uHalfSize", glm::ivec2(halfWidth_, halfHeight_));
            bp.Dispatch(gpu::ShaderProgram::GroupCount(static_cast<GLuint>(width_), 8),
                        gpu::ShaderProgram::GroupCount(static_cast<GLuint>(height_), 8));
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

            sh.vxgiHalfTex   = vxgiFull_.Id();
            sh.vxgiHalfValid = true;
            sh.vxgiHalfFrame = ctx.time.frameIndex;
        }

        historyValid_ = true;
        histIndex_ ^= 1;
        sh.ssgiTex   = finalFull_.Id();
        sh.ssgiValid = true;
        sh.ssgiFrame = ctx.time.frameIndex;
    }

    void Shutdown(EngineContext&) override {
        hizDepth_.Destroy();
        prevLitHdr_.Destroy();
        rawHalf_.Destroy();
        historyHalf_[0].Destroy();
        historyHalf_[1].Destroy();
        depthHalf_[0].Destroy();
        depthHalf_[1].Destroy();
        finalFull_.Destroy();
        vxgiHalf_.Destroy();
        vxgiFull_.Destroy();
        surfaceLightingUbo_.Destroy();
        hizProg_ = traceProg_ = temporalProg_ = bilateralProg_ = vxgiHalfProg_ = nullptr;

        LightingShared& sh = SharedLighting();
        sh.ssgiValid        = false;
        sh.ssgiTex          = 0;
        sh.ssgiPrevLitTex   = 0;
        sh.ssgiPrevLitValid = false;
        sh.vxgiHalfValid    = false;
        sh.vxgiHalfTex      = 0;
    }

    void OnGui(EngineContext&) override {
        LightingShared& sh = SharedLighting();
        ImGui::SeparatorText("Statut");
        ImGui::Text("Resolution : %dx%d (trace %dx%d)", width_, height_, halfWidth_, halfHeight_);
        ImGui::Text("Hi-Z mips : %d | Radiance N-1 : %s | Historique : %s", hizLevels_,
                    sh.ssgiPrevLitValid ? "ok" : "--", historyValid_ ? "ok" : "--");

        ImGui::SeparatorText("SSILVB Champ proche");
        ImGui::Checkbox("Activer SSILVB", &sh.ssgiEnabled);
        ImGui::SliderFloat("Rayon champ proche (m)", &radius_, 2.0f, 32.0f, "%.1f m");
        ImGui::SliderFloat("Epaisseur (m)", &thickness_, 0.1f, 2.0f, "%.2f m");
        ImGui::SliderInt("Slices", &sliceCount_, 1, 4);
        ImGui::SliderInt("Pas / cote", &stepCount_, 4, 12);
        ImGui::SliderFloat("Force AO", &sh.ssgiAoStrength, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Intensite rebond", &sh.ssgiBounceIntensity, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Distance max (m)", &sh.ssgiMaxDist, 40.0f, 300.0f, "%.0f m");
        ImGui::SliderFloat("Lissage temporel", &temporalAlpha_, 0.05f, 1.0f, "%.2f");
    }

private:
    bool ShadersReady() const noexcept {
        return hizProg_ && hizProg_->IsValid() && traceProg_ && traceProg_->IsValid() &&
               temporalProg_ && temporalProg_->IsValid() && bilateralProg_ && bilateralProg_->IsValid();
    }

    void EnsureTargets(int width, int height) {
        width  = std::max(width, 1);
        height = std::max(height, 1);
        if (width == width_ && height == height_ && finalFull_.IsValid()) return;

        width_      = width;
        height_     = height;
        halfWidth_  = std::max((width_ + 1) / 2, 1);
        halfHeight_ = std::max((height_ + 1) / 2, 1);
        hizLevels_  = std::min(6, gpu::MipLevelCount(width_, height_));

        gpu::SamplerDesc nearest = gpu::SamplerDesc::Nearest();
        gpu::SamplerDesc linear;
        linear.minFilter = GL_LINEAR;
        linear.magFilter = GL_LINEAR;

        gpu::SamplerDesc hizSampler = nearest;
        hizSampler.minFilter        = GL_NEAREST_MIPMAP_NEAREST;

        gpu::SamplerDesc litSampler = linear;
        litSampler.minFilter        = GL_LINEAR_MIPMAP_LINEAR;

        hizDepth_.Create({width_, height_, GL_R32F, hizLevels_, hizSampler, "ssilvb.hizDepth"});
        prevLitHdr_.Create({width_, height_, GL_RGBA16F, hizLevels_, litSampler, "ssilvb.prevLitHdr"});
        rawHalf_.Create({halfWidth_, halfHeight_, GL_RGBA16F, 1, linear, "ssilvb.rawHalf"});
        historyHalf_[0].Create({halfWidth_, halfHeight_, GL_RGBA16F, 1, linear, "ssilvb.history0"});
        historyHalf_[1].Create({halfWidth_, halfHeight_, GL_RGBA16F, 1, linear, "ssilvb.history1"});
        depthHalf_[0].Create({halfWidth_, halfHeight_, GL_R32F, 1, nearest, "ssilvb.depthHalf0"});
        depthHalf_[1].Create({halfWidth_, halfHeight_, GL_R32F, 1, nearest, "ssilvb.depthHalf1"});
        finalFull_.Create({width_, height_, GL_RGBA16F, 1, linear, "ssilvb.finalFull"});
        vxgiHalf_.Create({halfWidth_, halfHeight_, GL_RGBA16F, 1, linear, "vxgi.half"});
        vxgiFull_.Create({width_, height_, GL_RGBA16F, 1, linear, "vxgi.full"});

        prevLitHdr_.Clear(GL_RGBA, GL_FLOAT, nullptr);
        historyHalf_[0].Clear(GL_RGBA, GL_FLOAT, nullptr);
        historyHalf_[1].Clear(GL_RGBA, GL_FLOAT, nullptr);
        depthHalf_[0].Clear(GL_RED, GL_FLOAT, nullptr);
        depthHalf_[1].Clear(GL_RED, GL_FLOAT, nullptr);
        vxgiHalf_.Clear(GL_RGBA, GL_FLOAT, nullptr);
        vxgiFull_.Clear(GL_RGBA, GL_FLOAT, nullptr);

        historyValid_                       = false;
        SharedLighting().ssgiPrevLitValid   = false;
        SharedLighting().ssgiValid          = false;
        SharedLighting().vxgiHalfValid      = false;
    }

    gpu::ShaderProgram* hizProg_       = nullptr;
    gpu::ShaderProgram* traceProg_     = nullptr;
    gpu::ShaderProgram* temporalProg_  = nullptr;
    gpu::ShaderProgram* bilateralProg_ = nullptr;
    gpu::ShaderProgram* vxgiHalfProg_  = nullptr;

    gpu::GpuBuffer surfaceLightingUbo_;
    gpu::Texture2D hizDepth_;
    gpu::Texture2D prevLitHdr_;
    gpu::Texture2D rawHalf_;
    gpu::Texture2D historyHalf_[2];
    gpu::Texture2D depthHalf_[2];
    gpu::Texture2D finalFull_;
    gpu::Texture2D vxgiHalf_;
    gpu::Texture2D vxgiFull_;

    int  width_        = 0;
    int  height_       = 0;
    int  halfWidth_    = 0;
    int  halfHeight_   = 0;
    int  hizLevels_    = 1;
    int  histIndex_    = 0;
    bool historyValid_ = false;
    bool gbufferReady_ = false;
    glm::vec3 lastSunDir_{0.0f, 1.0f, 0.0f};
    glm::vec3 lastMoonDir_{0.0f, -1.0f, 0.0f};
    bool hasLastLight_ = false;

    float radius_        = 10.0f;
    float thickness_     = 0.45f;
    int   sliceCount_    = 2;
    int   stepCount_     = 6;
    float maxBounceLuma_ = 15000.0f;
    float temporalAlpha_ = 0.16f;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(ScreenSpaceGISystem, PassStage::LightingWater, -5);
}  // namespace env::render

// =============================================================================
//  src/render_engine/WeatherParticleSystem.cpp                        [DEV 2]
//  Stage : LightingWater (ordre 20, après WaterOceanRiverSystem) — Jalon 4
//
//  Rôle : simulation et rendu 100 % GPU des particules météo en fonction de
//  uEnv.weather (pluie + micro-splashes au sol, neige avec bascule altitude
//  snowLine, tempête de sable avec grains + volutes) dans deux volumes toriques
//  concentriques centrés sur la caméra.
//    * État persistant dans SSBO_Dev2Scratch (aucune réallocation).
//    * Rendu HDR pré-multiplié dans scene.color (bénéficie de l'exposition EV100
//      et du tonemapper de VolumetricGodRaysSystem).
//    * Coût nul (0,00 ms GPU) par temps sec.
//
//  RÈGLE : ce fichier n'inclut jamais src/world_engine/ (vérifié au build).
// =============================================================================
#include <imgui.h>
#include <glad/glad.h>
#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "contracts/GpuBindings.hpp"
#include "core/SystemRegistry.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "render_engine/LightingShared.hpp"

namespace env::render {
namespace {

constexpr std::uint32_t kMaxParticles = 200000u;

struct ParticleGpu {
    glm::vec4 posAge{0.0f};
    glm::vec4 velSeed{0.0f};
};
static_assert(sizeof(ParticleGpu) == 32, "WeatherParticle: 2 x vec4 (std430)");

class WeatherParticleSystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        simProg_  = &ctx.shaders.LoadCompute("render.weather_particles_sim", "render/weather_particles.comp");
        drawProg_ = &ctx.shaders.LoadGraphics("render.weather_particles_draw", "render/weather_particles.vert",
                                              "render/weather_particles.frag");

        particlesBuffer_.Create(static_cast<GLsizeiptr>(kMaxParticles) * sizeof(ParticleGpu),
                                GL_DYNAMIC_STORAGE_BIT, nullptr, "weather.particles");
        surfaceLightingUbo_.Create(sizeof(SurfaceLightingUbo), GL_DYNAMIC_STORAGE_BIT, nullptr,
                                   "weather.surfaceLightingUbo");
        emptyVao_.Create("weather.emptyVao");
        needsReset_ = true;
    }

    void Update(EngineContext& ctx) override {
        const glm::dvec3 camAbs =
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        if (!hasPrevCam_) {
            prevCamAbs_ = camAbs;
            prevOrigin_ = ctx.renderOriginChunk;
            hasPrevCam_ = true;
            needsReset_ = true;
        }
        const float dt = std::max(ctx.time.dt, 1e-4f);
        const glm::dvec3 deltaAbs = camAbs - prevCamAbs_;
        if (glm::length(deltaAbs) > 100.0) needsReset_ = true;
        const glm::vec3 rawVel = glm::vec3(deltaAbs / static_cast<double>(dt));
        const float rawSpd     = glm::length(rawVel);
        camVel_                = rawSpd > 60.0f ? (rawVel * (60.0f / rawSpd)) : rawVel;
        prevCamAbs_            = camAbs;

        if (ctx.renderOriginShifted) {
            originShift_ = glm::vec2(prevOrigin_ - ctx.renderOriginChunk) * kChunkSizeMeters;
        } else {
            originShift_ = glm::vec2(0.0f);
        }
        prevOrigin_ = ctx.renderOriginChunk;

        const float rain = std::clamp(ctx.environment.weather.x, 0.0f, 1.0f);
        const float snow = std::clamp(ctx.environment.weather.y, 0.0f, 1.0f);
        const float sand = std::clamp(ctx.environment.weather.z, 0.0f, 1.0f);
        const float peak = std::max({rain, snow, sand});
        const float sum  = std::min(1.0f, rain + snow + sand);

        if (!enabled_ || peak <= 0.005f) {
            activeCount_     = 0u;
            prevActiveCount_ = 0u;
            wasActive_       = false;
            return;
        }
        const float densityFactor = peak * 0.85f + sum * 0.15f;
        const auto  budget        = static_cast<std::uint32_t>(std::clamp(particleCount_, 1000, static_cast<int>(kMaxParticles)));
        activeCount_ = std::max(1u, static_cast<std::uint32_t>(static_cast<float>(budget) * densityFactor));
        if (!wasActive_) needsReset_ = true;
        wasActive_ = true;
    }

    void Render(EngineContext& ctx) override {
        if (!enabled_ || activeCount_ == 0u || !SceneColorIsHdr(ctx.time.frameIndex)) return;
        if (!simProg_ || !simProg_->IsValid() || !drawProg_ || !drawProg_->IsValid()) return;

        const core::RenderBlackboard& bb = ctx.blackboard;
        const LightingShared&         sh = SharedLighting();

        // --- 1. Simulation GPU (compute) ---
        particlesBuffer_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::Dev2Scratch);
        bb.BindTexture(env::bb::WorldFocusHeightNormal, env::bind::tex::HeightNormal);

        const gpu::ShaderProgram& sim = *simProg_;
        const std::uint32_t prevActive = needsReset_ ? 0u : prevActiveCount_;
        sim.Set("uActiveCount",      activeCount_);
        sim.Set("uPrevActiveCount",  prevActive);
        sim.Set("uDt",               ctx.time.dt);
        sim.Set("uReset",            needsReset_);
        sim.Set("uOriginShift",      originShift_);
        sim.Set("uBoxNear",          boxNear_);
        sim.Set("uBoxFar",           boxFar_);
        sim.Set("uFocusAvailable",   sh.focusAvailable);
        sim.Set("uFocusChunkOrigin", sh.focusChunkOrigin);
        sim.Set("uSplashesEnabled",  splashesEnabled_);
        sim.Set("uAltitudeSnow",     altitudeSnow_);
        sim.Dispatch((activeCount_ + 255u) / 256u, 1u, 1u);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        prevActiveCount_ = activeCount_;
        needsReset_      = false;

        // --- 2. Rendu HDR pré-multiplié dans scene.color ---
        BindSurfaceLightingResources(bb);
        bb.BindTexture(env::bb::SceneDepth,      env::bind::tex::SceneDepth);
        bb.BindTexture(env::bb::CloudWeatherMap, env::bind::tex::CloudWeatherMap);
        surfaceLightingUbo_.UploadObject(BuildSurfaceLightingUbo(ctx.renderOriginChunk));
        surfaceLightingUbo_.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::PostParams);

        const bool weatherMapValid = sh.clouds.valid && bb.IsPublished(env::bb::CloudWeatherMap);
        const glm::vec2 wShift     = glm::vec2(sh.clouds.originChunk - ctx.renderOriginChunk) * kChunkSizeMeters;
        const glm::vec4 wBounds(sh.clouds.weatherOriginRel + wShift, sh.clouds.weatherExtent,
                                weatherMapValid ? 1.0f : 0.0f);

        const gpu::ShaderProgram& draw = *drawProg_;
        draw.Set("uCamVel",           camVel_);
        draw.Set("uBoxNear",          boxNear_);
        draw.Set("uBoxFar",           boxFar_);
        draw.Set("uRainStreakScale",  rainStreakScale_);
        draw.Set("uParticleScale",    particleScale_);
        draw.Set("uOpacity",          opacity_);
        draw.Set("uAltitudeSnow",     altitudeSnow_);
        draw.Set("uWeatherMapBounds", wBounds);
        draw.Use();

        glEnable(GL_BLEND);
        // Stocke T_part dans scene.color.a pour composer les nuages derrière les particules dans tonemap.frag.
        glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glDisable(GL_CULL_FACE);

        emptyVao_.Bind();
        glDrawArraysInstanced(GL_TRIANGLES, 0, 6, static_cast<GLsizei>(activeCount_));

        glBindVertexArray(0);
        glDisable(GL_BLEND);
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_TRUE);
    }

    void Shutdown(EngineContext&) override {
        particlesBuffer_.Destroy();
        surfaceLightingUbo_.Destroy();
        emptyVao_.Destroy();
        simProg_  = nullptr;
        drawProg_ = nullptr;
    }

    void OnGui(EngineContext& ctx) override {
        const float rain = ctx.environment.weather.x;
        const float snow = ctx.environment.weather.y;
        const float sand = ctx.environment.weather.z;
        if (activeCount_ == 0u) {
            ImGui::TextDisabled("Inactif (pluie / neige / sable a 0 dans Celestial) - 0,00 ms GPU");
        } else {
            ImGui::Text("Particules actives : %u  (P=%.2f N=%.2f S=%.2f)", activeCount_, rain, snow, sand);
        }

        ImGui::Checkbox("Activer les particules", &enabled_);
        ImGui::SameLine();
        if (ImGui::SmallButton("Reinitialiser")) needsReset_ = true;

        ImGui::SliderInt("Budget max particules", &particleCount_, 5000, static_cast<int>(kMaxParticles));
        ImGui::DragFloat3("Boite proche (m)", &boxNear_.x, 0.5f, 10.0f, 80.0f, "%.1f m");
        ImGui::DragFloat3("Boite lointaine (m)", &boxFar_.x, 1.0f, 30.0f, 160.0f, "%.1f m");
        ImGui::SliderFloat("Motion blur pluie", &rainStreakScale_, 0.005f, 0.06f, "%.3f s");
        ImGui::SliderFloat("Echelle particules", &particleScale_, 0.3f, 3.0f);
        ImGui::SliderFloat("Opacite", &opacity_, 0.1f, 2.5f);
        ImGui::Checkbox("Micro-splashes (pluie)", &splashesEnabled_);
        ImGui::Checkbox("Neige en altitude (snowLine)", &altitudeSnow_);
    }

private:
    gpu::ShaderProgram* simProg_  = nullptr;
    gpu::ShaderProgram* drawProg_ = nullptr;
    gpu::GpuBuffer      particlesBuffer_;
    gpu::GpuBuffer      surfaceLightingUbo_;
    gpu::VertexArray    emptyVao_;

    glm::dvec3    prevCamAbs_{0.0};
    glm::ivec2    prevOrigin_{0};
    glm::vec3     camVel_{0.0f};
    glm::vec2     originShift_{0.0f};
    bool          hasPrevCam_  = false;
    bool          wasActive_   = false;
    bool          needsReset_      = true;
    std::uint32_t activeCount_     = 0u;
    std::uint32_t prevActiveCount_ = 0u;

    // Paramètres (OnGui)
    bool      enabled_         = true;
    int       particleCount_   = 120000;
    glm::vec3 boxNear_{34.0f, 24.0f, 34.0f};
    glm::vec3 boxFar_{86.0f, 44.0f, 86.0f};
    float     rainStreakScale_ = 0.018f;
    float     particleScale_   = 1.0f;
    float     opacity_         = 1.0f;
    bool      splashesEnabled_ = true;
    bool      altitudeSnow_    = true;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(WeatherParticleSystem, PassStage::LightingWater, 20);
}  // namespace env::render

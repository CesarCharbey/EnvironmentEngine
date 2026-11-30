// =============================================================================
//  src/world_engine/BiomeHydrologySystem.cpp                            [DEV 1]
//  Stage : WorldCompute (ordre 0)
//  Orchestres : UBO des paramètres, graphe hydrologique macro et génération GPU
//  des chunks (heightNormalTex + biomeHydroTex).
// =============================================================================
#include <cmath>
#include <cstdint>
#include <vector>

#include <imgui.h>
#include <glad/glad.h>
#include <entt/entt.hpp>
#include <glm/glm.hpp>

#include "contracts/GpuBindings.hpp"
#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/SystemRegistry.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "world_engine/MacroHydrologyGraph.hpp"
#include "world_engine/WorldGenParams.hpp"
#include "world_engine/WorldTerrainCpu.hpp"

namespace env::world {
namespace {

class BiomeHydrologySystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        computeTerrain_ = &ctx.shaders.LoadCompute("world.terrain_fbm", "world/terrain_fbm.comp");

        paramsUbo_.Create(sizeof(BiomeHydroParamsUbo), GL_DYNAMIC_STORAGE_BIT, nullptr, "world.biomeHydroParams");
        nodesBuffer_.Create(512 * sizeof(MacroNode), GL_DYNAMIC_STORAGE_BIT, nullptr, "hydro.macroNodes");
        edgesBuffer_.Create(1024 * sizeof(MacroEdge), GL_DYNAMIC_STORAGE_BIT, nullptr, "hydro.macroEdges");

        ctx.blackboard.PublishBuffer(bb::WorldHydroGraphNodes, nodesBuffer_, "Dev 1");
        ctx.blackboard.PublishBuffer(bb::WorldHydroGraphEdges, edgesBuffer_, "Dev 1");
    }

    void Update(EngineContext& ctx) override {
        ctx.environment.waterTime.x = params_.oceanLevel;
        ctx.environment.waterTime.y = params_.swampLevel;

        const glm::dvec3 absoluteCamPos =
            RenderOriginWorld(ctx.renderOriginChunk) + glm::dvec3(ctx.environment.cameraPosition);
        const glm::ivec2 currentMacroCell{
            static_cast<int>(std::floor(absoluteCamPos.x / params_.macroCellSize)),
            static_cast<int>(std::floor(absoluteCamPos.z / params_.macroCellSize))};

        if (currentMacroCell != lastMacroCell_) {
            lastMacroCell_ = currentMacroCell;
            macroDirty_    = true;
            targetGeneration_++;
        }
    }

    void Render(EngineContext& ctx) override {
        if (!computeTerrain_ || !computeTerrain_->IsValid()) return;

        if (macroDirty_) {
            BuildMacroHydrologyGraph(lastMacroCell_, params_, macroNodes_, macroEdges_);
            macroEdgeCount_ = static_cast<int>(macroEdges_.size());
            if (!macroNodes_.empty()) nodesBuffer_.Upload(macroNodes_.data(), macroNodes_.size() * sizeof(MacroNode));
            if (!macroEdges_.empty()) edgesBuffer_.Upload(macroEdges_.data(), macroEdges_.size() * sizeof(MacroEdge));
            macroDirty_ = false;
        }

        bool computeIssued   = false;
        int  chunksProcessed = 0;
        auto view            = ctx.registry.view<const ChunkCoordComponent, ChunkStateComponent, ChunkGpuResources>(
            entt::exclude<MockChunkTag>);

        for (auto entity : view) {
            if (chunksProcessed >= params_.maxChunksPerFrame) break;

            auto&       state  = view.get<ChunkStateComponent>(entity);
            auto&       gpuRes = view.get<ChunkGpuResources>(entity);
            const auto& coord  = view.get<const ChunkCoordComponent>(entity);
            if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0) continue;

            const bool needsGen =
                ((state.readyMask & ChunkReady::HeightNormal) == 0) || (state.generation < targetGeneration_);
            if (!needsGen) continue;

            if (!computeIssued) {
                paramsUbo_.UploadObject(BuildBiomeHydroParamsUbo(params_, macroEdgeCount_));
                paramsUbo_.BindBase(GL_UNIFORM_BUFFER, env::bind::ubo::BiomeHydroParams);
                edgesBuffer_.BindBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::HydroGraphEdges);
                computeTerrain_->Use();
            }

            computeTerrain_->Set("uChunkCoord", coord.coord);
            glBindImageTexture(env::bind::image::HeightNormalOut, gpuRes.heightNormalTex, 0, GL_FALSE, 0,
                               GL_WRITE_ONLY, GL_RGBA32F);
            glBindImageTexture(env::bind::image::BiomeHydroOut, gpuRes.biomeHydroTex, 0, GL_FALSE, 0,
                               GL_WRITE_ONLY, GL_RGBA16F);
            glDispatchCompute(kChunkTexResolution / 16, kChunkTexResolution / 16, 1);

            gpuRes.heightRange = EstimateChunkHeightRange(coord.coord, params_);
            state.readyMask |= (ChunkReady::HeightNormal | ChunkReady::BiomeHydro);
            state.generation = targetGeneration_;
            if (state.state == ChunkState::Requested) state.state = ChunkState::GpuReady;

            computeIssued = true;
            chunksProcessed++;
        }

        if (computeIssued) {
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        }
    }

    void Shutdown(EngineContext& ctx) override {
        ctx.blackboard.UnpublishIfProducer(bb::WorldHydroGraphNodes, "Dev 1");
        ctx.blackboard.UnpublishIfProducer(bb::WorldHydroGraphEdges, "Dev 1");
        paramsUbo_.Destroy();
        nodesBuffer_.Destroy();
        edgesBuffer_.Destroy();
    }

    void OnGui(EngineContext&) override {
        bool changed = false;

        ImGui::SeparatorText("Niveaux d'eau (GlobalEnvironmentUBO)");
        changed |= ImGui::SliderFloat("Niveau ocean (waterTime.x)", &params_.oceanLevel, -50.0f, 100.0f, "%.2f m");
        changed |= ImGui::SliderFloat("Niveau marais (waterTime.y)", &params_.swampLevel, -20.0f, 100.0f, "%.2f m");

        ImGui::SeparatorText("Socle continental & montagnes");
        changed |= ImGui::InputInt("Seed", &params_.seed);
        changed |= ImGui::SliderFloat("Echelle continentale", &params_.continentScale, 500.0f, 50000.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Echelle montagnes", &params_.mountainScale, 50.0f, 8000.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Amplitude verticale", &params_.heightAmplitude, 10.0f, 4500.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderInt("Octaves", &params_.octaves, 1, 10);
        changed |= ImGui::SliderFloat("Lacunarite", &params_.lacunarity, 1.5f, 3.0f);
        changed |= ImGui::SliderFloat("Gain", &params_.gain, 0.2f, 0.8f);
        changed |= ImGui::SliderFloat("Domain warp", &params_.domainWarp, 0.0f, 800.0f, "%.0f m");

        ImGui::SeparatorText("Hydrologie macro (Graphe de drainage)");
        changed |= ImGui::SliderFloat("Taille cellule macro", &params_.macroCellSize, 256.0f, 4096.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Debit minimal affluent", &params_.minRiverFlow, 1.0f, 40.0f, "%.1f");
        changed |= ImGui::SliderFloat("Amplitude meandres", &params_.meanderStrength, 0.0f, 200.0f, "%.0f m");
        ImGui::Text("Segments riviere actifs : %d", macroEdgeCount_);

        ImGui::SeparatorText("Hydrologie meso");
        changed |= ImGui::DragFloatRange2("Largeur riviere", &params_.riverWidthMin, &params_.riverWidthMax, 0.5f,
                                          1.0f, 200.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Profondeur du lit", &params_.riverDepth, 0.5f, 30.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Largeur des berges", &params_.bankWidth, 1.0f, 100.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Seuil de marais (pente)", &params_.marshSlopeThreshold, 0.0f, 0.2f, "%.3f");

        ImGui::SeparatorText("Biomes");
        changed |= ImGui::SliderFloat("Echelle humidite", &params_.moistureScale, 1000.0f, 100000.0f, "%.0f m",
                                      ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Hauteur plage max", &params_.beachMaxHeight, 0.0f, 20.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Hauteur haute montagne", &params_.highMountainHeight, 100.0f, 3000.0f, "%.0f m");

        ImGui::SeparatorText("Budget");
        ImGui::SliderInt("Chunks generes max / frame", &params_.maxChunksPerFrame, 1, 32);

        if (changed || ImGui::Button("Forcer regeneration")) {
            targetGeneration_++;
            macroDirty_ = true;
        }
    }

private:
    gpu::ShaderProgram*    computeTerrain_   = nullptr;
    WorldGenParams         params_;
    std::uint32_t          targetGeneration_ = 1;
    glm::ivec2             lastMacroCell_{999999, 999999};
    int                    macroEdgeCount_   = 0;
    bool                   macroDirty_       = true;
    gpu::GpuBuffer         paramsUbo_;
    gpu::GpuBuffer         nodesBuffer_;
    gpu::GpuBuffer         edgesBuffer_;
    std::vector<MacroNode> macroNodes_;
    std::vector<MacroEdge> macroEdges_;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(BiomeHydrologySystem, PassStage::WorldCompute, 0);
}  // namespace env::world

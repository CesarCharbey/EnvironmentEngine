// src/world_engine/BiomeHydrologySystem.cpp
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>
#include <queue>

#include <imgui.h>
#include <glad/glad.h>
#include <entt/entt.hpp>
#include <glm/glm.hpp>

#include "contracts/ISystemModule.hpp"
#include "contracts/WorldContracts.hpp"
#include "contracts/GpuBindings.hpp"
#include "core/SystemRegistry.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "core/gpu/GpuBuffer.hpp"

namespace env::world {
namespace {

struct alignas(16) MacroNode {
    glm::vec2 position;
    float     altitude;
    float     waterFlow;
};

struct alignas(16) MacroEdge {
    glm::vec2 p0; // Amont
    glm::vec2 p1; // Aval
    float     h0; // Altitude amont
    float     h1; // Altitude aval
    float     w0; // Demi-largeur amont (0.0 à la source)
    float     w1; // Demi-largeur aval
};

// Miroir CPU léger du bruit du shader pour heightRange et le graphe macro
glm::vec2 Hash22Cpu(glm::vec2 p, int seed) {
    p += static_cast<float>(seed) * 0.1337f;
    glm::vec3 p3 = glm::fract(glm::vec3(p.x, p.y, p.x) * glm::vec3(0.1031f, 0.1030f, 0.0973f));
    p3 += glm::dot(p3, glm::vec3(p3.y, p3.z, p3.x) + 33.33f);
    return glm::fract(glm::vec2(p3.x + p3.y, p3.x + p3.z) * glm::vec2(p3.z, p3.y)) * 2.0f - 1.0f;
}

float PerlinCpu(glm::vec2 p, int seed) {
    glm::vec2 i = glm::floor(p);
    glm::vec2 f = glm::fract(p);
    glm::vec2 u = f * f * (3.0f - 2.0f * f);
    float a = glm::dot(Hash22Cpu(i + glm::vec2(0.0f, 0.0f), seed), f - glm::vec2(0.0f, 0.0f));
    float b = glm::dot(Hash22Cpu(i + glm::vec2(1.0f, 0.0f), seed), f - glm::vec2(1.0f, 0.0f));
    float c = glm::dot(Hash22Cpu(i + glm::vec2(0.0f, 1.0f), seed), f - glm::vec2(0.0f, 1.0f));
    float d = glm::dot(Hash22Cpu(i + glm::vec2(1.0f, 1.0f), seed), f - glm::vec2(1.0f, 1.0f));
    return glm::mix(glm::mix(a, b, u.x), glm::mix(c, d, u.x), u.y);
}

glm::vec3 PerlinGradCpu(glm::vec2 p, int seed) {
    glm::vec2 i  = glm::floor(p);
    glm::vec2 f  = glm::fract(p);
    glm::vec2 u  = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    glm::vec2 du = 30.0f * f * f * (f * (f - 2.0f) + 1.0f);

    glm::vec2 g00 = Hash22Cpu(i + glm::vec2(0.0f, 0.0f), seed);
    glm::vec2 g10 = Hash22Cpu(i + glm::vec2(1.0f, 0.0f), seed);
    glm::vec2 g01 = Hash22Cpu(i + glm::vec2(0.0f, 1.0f), seed);
    glm::vec2 g11 = Hash22Cpu(i + glm::vec2(1.0f, 1.0f), seed);

    float a = glm::dot(g00, f - glm::vec2(0.0f, 0.0f));
    float b = glm::dot(g10, f - glm::vec2(1.0f, 0.0f));
    float c = glm::dot(g01, f - glm::vec2(0.0f, 1.0f));
    float d = glm::dot(g11, f - glm::vec2(1.0f, 1.0f));

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    glm::vec2 grad = g00 + (g10 - g00) * u.x + (g01 - g00) * u.y
                   + (g00 - g10 - g01 + g11) * (u.x * u.y)
                   + glm::vec2(k1 + k3 * u.y, k2 + k3 * u.x) * du;
    return glm::vec3(val, grad.x, grad.y);
}

class BiomeHydrologySystem final : public ISystemModule {
public:
    void Init(EngineContext& ctx) override {
        computeTerrain_ = &ctx.shaders.LoadCompute("world.terrain_fbm", "world/terrain_fbm.comp");

        // Grille 17x17 = 289 nœuds -> capacité confortable de 512
        nodesBuffer_.Create(512 * sizeof(MacroNode), GL_DYNAMIC_STORAGE_BIT, nullptr, "hydro.macroNodes");
        edgesBuffer_.Create(1024 * sizeof(MacroEdge), GL_DYNAMIC_STORAGE_BIT, nullptr, "hydro.macroEdges");

        ctx.blackboard.PublishBuffer(bb::WorldHydroGraphNodes, nodesBuffer_, "Dev 1");
        ctx.blackboard.PublishBuffer(bb::WorldHydroGraphEdges, edgesBuffer_, "Dev 1");
    }

    void Update(EngineContext& ctx) override {
        ctx.environment.waterTime.x = oceanLevel_;
        ctx.environment.waterTime.y = swampLevel_;

        // Détection de la cellule macro sous la caméra (CPU-only)
        const glm::dvec3 absoluteCamPos = RenderOriginWorld(ctx.renderOriginChunk)
                                        + glm::dvec3(ctx.environment.cameraPosition);
        const glm::ivec2 currentMacroCell = {
            static_cast<int>(std::floor(absoluteCamPos.x / macroCellSize_)),
            static_cast<int>(std::floor(absoluteCamPos.z / macroCellSize_))
        };

        if (currentMacroCell != lastMacroCell_) {
            lastMacroCell_ = currentMacroCell;
            macroDirty_ = true;
            targetGeneration_++; // Resynchronise tous les chunks avec le nouveau graphe
        }
    }

    void Render(EngineContext& ctx) override {
        if (!computeTerrain_ || !computeTerrain_->IsValid()) return;

        // Upload SSBO du graphe macro côté GPU uniquement dans Render()
        if (macroDirty_) {
            GenerateMacroGraph(lastMacroCell_);
            macroDirty_ = false;
        }

        bool computeIssued = false;
        auto view = ctx.registry.view<const ChunkCoordComponent, ChunkStateComponent, ChunkGpuResources>(
            entt::exclude<MockChunkTag>);

        int chunksProcessed = 0;

        for (auto entity : view) {
            if (chunksProcessed >= maxChunksPerFrame_) break;

            auto& state  = view.get<ChunkStateComponent>(entity);
            auto& gpuRes = view.get<ChunkGpuResources>(entity);
            const auto& coord = view.get<const ChunkCoordComponent>(entity);

            if (state.state == ChunkState::Evicting || gpuRes.heightNormalTex == 0) continue;

            const bool needsGen = ((state.readyMask & ChunkReady::HeightNormal) == 0)
                               || (state.generation < targetGeneration_);

            if (needsGen) {
                computeTerrain_->Use();

                const GLuint id = computeTerrain_->Id();
                glProgramUniform2i(id, 0,  coord.coord.x, coord.coord.y);
                glProgramUniform1f(id, 1,  continentScale_);
                glProgramUniform1f(id, 2,  mountainScale_);
                glProgramUniform1f(id, 3,  heightAmplitude_);
                glProgramUniform1i(id, 4,  octaves_);
                glProgramUniform1f(id, 5,  lacunarity_);
                glProgramUniform1f(id, 6,  gain_);
                glProgramUniform1f(id, 7,  domainWarp_);
                glProgramUniform1i(id, 8,  seed_);
                glProgramUniform1f(id, 9,  moistureScale_);
                glProgramUniform1f(id, 10, oceanLevel_);
                glProgramUniform1f(id, 11, swampLevel_);
                glProgramUniform1f(id, 12, beachMaxHeight_);
                glProgramUniform1f(id, 13, highMountainHeight_);
                glProgramUniform1f(id, 14, riverWidthMax_ * 0.5f);
                glProgramUniform1f(id, 15, riverDepth_);
                glProgramUniform1f(id, 16, bankWidth_);
                glProgramUniform1f(id, 17, marshSlopeThreshold_);
                glProgramUniform1i(id, 18, macroEdgeCount_);
                glProgramUniform1f(id, 19, meanderStrength_);

                glBindImageTexture(env::bind::image::HeightNormalOut, gpuRes.heightNormalTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
                glBindImageTexture(env::bind::image::BiomeHydroOut,   gpuRes.biomeHydroTex,   0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, env::bind::ssbo::HydroGraphEdges, edgesBuffer_.Id());

                glDispatchCompute(kChunkTexResolution / 16, kChunkTexResolution / 16, 1);

                gpuRes.heightRange = EstimateChunkHeightRange(coord.coord);

                state.readyMask |= (ChunkReady::HeightNormal | ChunkReady::BiomeHydro);
                state.generation = targetGeneration_;
                if (state.state == ChunkState::Requested) {
                    state.state = ChunkState::GpuReady;
                }

                computeIssued = true;
                chunksProcessed++;
            }
        }

        if (computeIssued) {
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        }
    }

    void Shutdown(EngineContext& ctx) override {
        ctx.blackboard.UnpublishIfProducer(bb::WorldHydroGraphNodes, "Dev 1");
        ctx.blackboard.UnpublishIfProducer(bb::WorldHydroGraphEdges, "Dev 1");
        nodesBuffer_.Destroy();
        edgesBuffer_.Destroy();
    }

    void OnGui(EngineContext&) override {
        bool changed = false;

        ImGui::SeparatorText("Niveaux d'eau (GlobalEnvironmentUBO)");
        changed |= ImGui::SliderFloat("Niveau ocean (waterTime.x)", &oceanLevel_, -50.0f, 100.0f, "%.2f m");
        changed |= ImGui::SliderFloat("Niveau marais (waterTime.y)", &swampLevel_, -20.0f, 100.0f, "%.2f m");

        ImGui::SeparatorText("Terrain (Biome-First + Infinigen Warp/Voronoi)");
        changed |= ImGui::InputInt("Seed", &seed_);
        changed |= ImGui::SliderFloat("Echelle continentale", &continentScale_, 500.0f, 50000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Echelle montagnes", &mountainScale_, 50.0f, 8000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Amplitude verticale", &heightAmplitude_, 10.0f, 4500.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderInt("Octaves", &octaves_, 1, 10);
        changed |= ImGui::SliderFloat("Lacunarite", &lacunarity_, 1.5f, 3.0f);
        changed |= ImGui::SliderFloat("Gain", &gain_, 0.2f, 0.8f);
        changed |= ImGui::SliderFloat("Domain warp", &domainWarp_, 0.0f, 800.0f, "%.0f m");

        ImGui::SeparatorText("Hydrologie macro (Graphe de drainage)");
        changed |= ImGui::SliderFloat("Taille cellule macro", &macroCellSize_, 256.0f, 4096.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Debit minimal riviere", &minRiverFlow_, 1.0f, 40.0f, "%.1f");
        changed |= ImGui::SliderFloat("Amplitude meandres", &meanderStrength_, 0.0f, 200.0f, "%.0f m");
        ImGui::Text("Segments riviere actifs : %d", macroEdgeCount_);

        ImGui::SeparatorText("Hydrologie meso");
        changed |= ImGui::DragFloatRange2("Largeur riviere", &riverWidthMin_, &riverWidthMax_, 0.5f, 1.0f, 200.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Profondeur du lit", &riverDepth_, 0.5f, 30.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Largeur des berges", &bankWidth_, 1.0f, 100.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Seuil de marais (pente)", &marshSlopeThreshold_, 0.0f, 0.2f, "%.3f");

        ImGui::SeparatorText("Biomes");
        changed |= ImGui::SliderFloat("Echelle humidite", &moistureScale_, 1000.0f, 100000.0f, "%.0f m", ImGuiSliderFlags_Logarithmic);
        changed |= ImGui::SliderFloat("Hauteur plage max", &beachMaxHeight_, 0.0f, 20.0f, "%.1f m");
        changed |= ImGui::SliderFloat("Hauteur haute montagne", &highMountainHeight_, 100.0f, 3000.0f, "%.0f m");

        ImGui::SeparatorText("Budget");
        ImGui::SliderInt("Chunks generes max / frame", &maxChunksPerFrame_, 1, 32);

        if (changed || ImGui::Button("Forcer regeneration")) {
            targetGeneration_++;
            macroDirty_ = true;
        }
    }

private:
    float FbmSmoothCpu(glm::vec2 p, int octs) const {
        float sum = 0.0f;
        float amp = 0.5f;
        float norm = 0.0f;
        const glm::mat2 rot(0.7986f, -0.6018f, 0.6018f, 0.7986f);
        for (int i = 0; i < octs; ++i) {
            sum += PerlinCpu(p, seed_) * amp;
            norm += amp;
            p = (rot * p) * lacunarity_;
            amp *= gain_;
        }
        return sum / std::max(norm, 0.0001f);
    }

    float EvalBaseHeightCpu(glm::vec2 worldPos) const {
        auto smoothTerrace = [](float x, float sharpness) {
            float f = std::floor(x);
            float r = x - f;
            return f + glm::smoothstep(0.5f - sharpness, 0.5f + sharpness, r);
        };

        // 1. Climat & Géographie Macro (miroir exact de evalClimate)
        glm::vec2 warpQ = worldPos / (continentScale_ * 0.45f);
        glm::vec2 climatePos = worldPos + glm::vec2(
            PerlinCpu(warpQ + glm::vec2(17.1f, 3.7f), seed_),
            PerlinCpu(warpQ + glm::vec2(9.4f, 23.2f), seed_)
        ) * (continentScale_ * 0.06f);

        float contRaw = PerlinCpu(climatePos / continentScale_, seed_) * 0.72f
                      + PerlinCpu(climatePos / (continentScale_ * 0.42f) + glm::vec2(13.7f, 4.1f), seed_) * 0.28f;
        float cont = glm::clamp(contRaw * 1.15f + 0.48f, 0.0f, 1.0f);

        float moistRaw = PerlinCpu(climatePos / moistureScale_, seed_) * 0.70f
                       + PerlinCpu(climatePos / (moistureScale_ * 0.48f) + glm::vec2(31.4f, 17.2f), seed_) * 0.30f;
        float moist = glm::clamp(moistRaw * 1.18f + 0.5f, 0.0f, 1.0f);

        float tempRaw = PerlinCpu(climatePos / (moistureScale_ * 1.3f) + glm::vec2(71.3f, 29.8f), seed_);
        float temp = glm::clamp(tempRaw * 1.15f + 0.5f, 0.0f, 1.0f);

        float coastStyle = glm::clamp(PerlinCpu(worldPos / (continentScale_ * 0.25f) + glm::vec2(4.2f, 8.9f), seed_) * 1.4f + 0.5f, 0.0f, 1.0f);
        float beachAllow = glm::smoothstep(0.35f, 0.65f, coastStyle);

        float tectRaw = PerlinCpu(climatePos / (continentScale_ * 0.50f) + glm::vec2(53.1f, 12.4f), seed_) * 0.75f
                      + PerlinCpu(climatePos / (continentScale_ * 0.24f) + glm::vec2(19.3f, 81.2f), seed_) * 0.25f;
        float tectonic = glm::clamp(tectRaw * 1.35f + 0.5f, 0.0f, 1.0f);

        float beltN    = PerlinCpu(climatePos / (continentScale_ * 0.62f) + glm::vec2(7.3f, 41.9f), seed_);
        float beltMask = glm::smoothstep(0.68f, 0.98f, 1.0f - glm::clamp(beltN * beltN * 3.0f, 0.0f, 1.0f));

        float inlandMask  = glm::smoothstep(0.35f, 0.65f, cont);
        float plateauMask = inlandMask * glm::smoothstep(0.42f, 0.14f, tectonic) * (1.0f - 0.65f * beltMask);
        float alpineBlob  = glm::smoothstep(0.62f, 0.94f, tectonic);
        float alpineMask  = inlandMask * std::max(alpineBlob, beltMask * 0.72f);

        float lowBasin = glm::smoothstep(0.36f, 0.42f, cont) * (1.0f - glm::smoothstep(0.46f, 0.52f, cont));
        float swamp    = lowBasin * glm::smoothstep(0.64f, 0.80f, moist) * (1.0f - std::max(plateauMask, alpineMask));

        float desert = glm::smoothstep(0.42f, 0.24f, moist) * glm::smoothstep(0.42f, 0.62f, temp);
        float jungle = glm::smoothstep(0.62f, 0.78f, moist) * glm::smoothstep(0.52f, 0.72f, temp);
        float forest = glm::smoothstep(0.44f, 0.62f, moist) * (1.0f - jungle);
        float plains = std::max(0.0f, 1.0f - desert - jungle - forest);

        float invVeg = 1.0f / std::max(desert + jungle + forest + plains, 0.0001f);
        desert *= invVeg; jungle *= invVeg; forest *= invVeg; plains *= invVeg;

        // 2. Couche 1 : Socle Continental Continu (plateaux "à la française" + vallées)
        float coastWidth = glm::mix(0.025f, 0.085f, beachAllow);
        float landMask   = glm::smoothstep(0.30f - coastWidth * 0.5f, 0.30f + coastWidth * 0.5f, cont);

        float oceanDepth = glm::mix(80.0f, 4.0f, glm::smoothstep(0.05f, 0.30f, cont));
        float hOcean     = oceanLevel_ - oceanDepth;

        glm::vec2 regWarp = glm::vec2(
            PerlinCpu(worldPos / (continentScale_ * 0.22f) + glm::vec2(4.3f, 18.7f), seed_),
            PerlinCpu(worldPos / (continentScale_ * 0.22f) + glm::vec2(27.1f, 6.2f), seed_)
        ) * (continentScale_ * 0.05f);
        glm::vec2 regPos = worldPos + regWarp;

        float inlandRise = glm::smoothstep(0.30f, 0.72f, cont);
        float regionRaw  = PerlinCpu(regPos / (continentScale_ * 0.42f) + glm::vec2(11.4f, 27.8f), seed_) * 0.70f
                         + PerlinCpu(regPos / (continentScale_ * 0.18f) + glm::vec2(61.2f, 13.5f), seed_) * 0.30f;
        float regionNorm = glm::clamp(regionRaw * 1.25f + 0.5f, 0.0f, 1.0f);

        float tiers        = 3.0f;
        float tierInput    = regionNorm * inlandRise * tiers;
        float terraced     = smoothTerrace(tierInput, 0.24f) / tiers;
        float plateauShape = glm::mix(regionNorm * inlandRise, terraced, 0.68f);

        float valleyRaw   = std::abs(PerlinCpu(regPos / (continentScale_ * 0.26f) + glm::vec2(39.1f, 82.4f), seed_));
        float valleyCut   = 1.0f - glm::smoothstep(0.0f, 0.18f, valleyRaw);
        float valleyDepth = valleyCut * glm::smoothstep(0.18f, 0.55f, plateauShape) * 110.0f;

        float hBaseLand = oceanLevel_ + 4.0f
                        + plateauShape * 380.0f
                        - valleyDepth
                        + (1.0f - beachAllow) * glm::smoothstep(0.30f, 0.36f, cont) * 35.0f;
        hBaseLand = std::max(hBaseLand, oceanLevel_ + 2.0f);

        float h = glm::mix(hOcean, hBaseLand, landMask);

        // 3. Couche 2A : Micro-relief de surface
        float landFactor = glm::smoothstep(0.32f, 0.40f, cont);
        if (landFactor > 0.001f) {
            float surfaceRelief = 0.0f;
            if (plains > 0.01f) {
                float n = glm::clamp(FbmSmoothCpu(worldPos / (mountainScale_ * 0.65f), 3) * 1.3f + 0.5f, 0.0f, 1.0f);
                surfaceRelief += plains * (n * 28.0f);
            }
            if (desert > 0.01f) {
                surfaceRelief += desert * 30.0f;
            }
            if (forest + jungle > 0.01f) {
                float n = glm::clamp(FbmSmoothCpu(worldPos / (mountainScale_ * 0.50f), 3) * 1.4f + 0.5f, 0.0f, 1.0f);
                surfaceRelief += (forest + jungle) * (n * 85.0f);
            }
            h += surfaceRelief * landFactor;
        }

        // Domain Warp partagé pour les reliefs montagneux
        glm::vec2 warpedPos = worldPos;
        if (domainWarp_ > 0.001f && landFactor > 0.001f) {
            glm::vec2 q = worldPos / mountainScale_;
            warpedPos += glm::vec2(
                FbmSmoothCpu(q + glm::vec2(5.2f, 1.3f), 3),
                FbmSmoothCpu(q + glm::vec2(1.7f, 9.2f), 3)
            ) * domainWarp_;
        }

        // 4. Couche 2B : Petits monts isolés
        float hillInland = glm::smoothstep(0.38f, 0.50f, cont) * (1.0f - std::max(plateauMask, alpineMask));
        if (hillInland > 0.001f) {
            float spotNoise = PerlinCpu(warpedPos / (mountainScale_ * 1.1f) + glm::vec2(83.2f, 14.6f), seed_);
            float hillMask  = glm::smoothstep(0.28f, 0.72f, spotNoise);
            if (hillMask > 0.001f) {
                float shape = glm::clamp(1.0f - std::abs(PerlinCpu(warpedPos / (mountainScale_ * 0.45f) + glm::vec2(3.1f, 7.7f), seed_) * 1.2f), 0.0f, 1.0f);
                h += (hillMask * hillMask) * (180.0f + std::pow(shape, 1.4f) * 380.0f) * hillInland;
            }
        }

        // 5. Couche 2C : Massifs de Plateaux additifs
        if (plateauMask > 0.001f) {
            float blend     = glm::smoothstep(0.0f, 0.90f, plateauMask);
            blend           = glm::mix(blend, blend * blend, 0.80f);
            float baseShape = glm::clamp(FbmSmoothCpu(warpedPos / (mountainScale_ * 1.55f), 3) * 1.35f + 0.5f, 0.0f, 1.0f);
            float pTiers    = 3.0f;
            float pTerraced = smoothTerrace(baseShape * pTiers, 0.30f) / pTiers;
            float profile   = glm::mix(baseShape, pTerraced, 0.65f);
            float platAmp   = std::min(heightAmplitude_ * 0.24f, 620.0f);
            h += std::max(0.0f, profile * platAmp) * blend;
        }

        // 6. Couche 2D : Montagnes par niveaux (piémonts -> plateaux d'altitude -> sommets)
        if (alpineMask > 0.001f) {
            float safeAmp = std::min(heightAmplitude_, mountainScale_ * 0.82f);
            float env     = glm::smoothstep(0.0f, 1.0f, alpineMask);

            float foothillNoise = glm::clamp(FbmSmoothCpu(warpedPos / (mountainScale_ * 1.45f), 3) * 1.20f + 0.5f, 0.0f, 1.0f);
            float tier1         = (0.04f + 0.15f * foothillNoise) * safeAmp * glm::smoothstep(0.0f, 0.65f, env);

            float platNoise    = glm::clamp(FbmSmoothCpu(warpedPos / (mountainScale_ * 0.95f) + glm::vec2(14.2f, 8.7f), 3) * 1.25f + 0.5f, 0.0f, 1.0f);
            float edgeBreak    = FbmSmoothCpu(warpedPos / (mountainScale_ * 0.34f) + glm::vec2(3.1f, 19.4f), 2) * 0.14f;
            float platPhase    = platNoise * 2.0f + edgeBreak;
            float platTerraced = smoothTerrace(platPhase, 0.35f) / 2.0f;
            float platProfile  = glm::mix(platNoise, platTerraced, 0.55f);
            float tier2        = (0.06f + 0.22f * platProfile) * safeAmp * glm::smoothstep(0.22f, 0.78f, env);

            float summitCluster = glm::clamp(FbmSmoothCpu(warpedPos / (mountainScale_ * 0.85f) + glm::vec2(41.3f, 27.9f), 3) * 1.30f + 0.5f, 0.0f, 1.0f);
            float tier3Blend    = glm::smoothstep(0.45f, 0.92f, env) * glm::smoothstep(0.28f, 0.75f, summitCluster);

            glm::vec2 tectonicPos(
                (0.866f * warpedPos.x + 0.5f * warpedPos.y) * 1.0f,
                (-0.5f  * warpedPos.x + 0.866f * warpedPos.y) * 0.82f
            );
            glm::vec2 freq    = tectonicPos / (mountainScale_ * 1.15f);
            float ridgeGain   = std::min(gain_ * 0.80f, 0.42f);
            float amp         = safeAmp * 0.40f;
            float ridgedSum   = 0.0f;
            float weight      = 1.0f;
            glm::vec2 gradAcc(0.0f);
            glm::mat2 rotStep(0.7986f, -0.6018f, 0.6018f, 0.7986f);
            glm::mat2 rotAcc(1.0f);
            const int sampleOcts = std::min(octaves_, 4);

            for (int i = 0; i < sampleOcts; ++i) {
                glm::vec3 pg = PerlinGradCpu(freq, seed_);
                float p      = pg.x;
                float s      = std::sqrt(p * p + 0.055f);
                float raw    = 1.0f - s * 1.12f;
                float n      = glm::clamp(raw, 0.0f, 1.0f);
                float dn     = (n > 0.0f) ? (-1.12f * (p / s)) : 0.0f;

                gradAcc     += glm::transpose(rotAcc) * (dn * glm::vec2(pg.y, pg.z));
                float damp   = 1.0f / (1.0f + 0.16f * glm::dot(gradAcc, gradAcc));

                float signal = n * weight * damp;
                weight       = glm::clamp(signal * 1.25f, 0.25f, 1.0f);
                ridgedSum   += signal * amp;
                freq         = (rotStep * freq) * lacunarity_;
                rotAcc       = rotStep * rotAcc;
                amp         *= ridgeGain;
            }
            float domeNoise = glm::clamp(FbmSmoothCpu(warpedPos / (mountainScale_ * 0.72f) + glm::vec2(63.4f, 18.2f), 3) * 1.25f + 0.5f, 0.0f, 1.0f);
            float tier3     = glm::mix(domeNoise * (safeAmp * 0.42f), ridgedSum * 0.78f, 0.62f) * tier3Blend;

            h += std::max(0.0f, tier1 + tier2 + tier3);
        }

        // 7. Cuvette de marais
        if (swamp > 0.001f) {
            float basinBlend = glm::smoothstep(0.25f, 0.60f, swamp);
            float hSwamp     = std::max(swampLevel_ - 2.0f, oceanLevel_ + 0.5f);
            h = glm::mix(h, hSwamp, basinBlend);
        }

        return h;
    }

    glm::vec2 EstimateChunkHeightRange(glm::ivec2 chunkCoord) const {
        float minH = std::numeric_limits<float>::max();
        float maxH = std::numeric_limits<float>::lowest();

        const glm::vec2 origin = glm::vec2(chunkCoord) * kChunkSizeMeters;
        constexpr int kGrid = 5;
        for (int y = 0; y < kGrid; ++y) {
            for (int x = 0; x < kGrid; ++x) {
                glm::vec2 p = origin + glm::vec2(x, y) * (kChunkSizeMeters / float(kGrid - 1));
                float h = EvalBaseHeightCpu(p);
                minH = std::min(minH, h);
                maxH = std::max(maxH, h);
            }
        }

        // Marge généreuse pour couvrir les pics fins entre les 5x5 échantillons
        const float detailMargin = heightAmplitude_ * 0.25f + 30.0f;
        return glm::vec2(minH - detailMargin - riverDepth_, maxH + detailMargin);
    }

    void GenerateMacroGraph(glm::ivec2 centerCell) {
        constexpr int kRadius   = 8; // 17x17 = 289 nœuds
        constexpr int kSide     = kRadius * 2 + 1;
        constexpr int kCount    = kSide * kSide;
        constexpr int kSubdivs  = 3;    // Sous-segments par courbe de Bézier
        constexpr int kMaxEdges = 1024; // Capacité du SSBO

        std::vector<MacroNode> nodes(kCount);
        std::vector<float>     filledAlt(kCount);
        std::vector<int>       downstream(kCount, -1);
        std::vector<bool>      visited(kCount, false);

        // 1. Échantillonnage des nœuds
        for (int gy = 0; gy < kSide; ++gy) {
            for (int gx = 0; gx < kSide; ++gx) {
                const int idx = gy * kSide + gx;
                glm::ivec2 cell(centerCell.x + gx - kRadius, centerCell.y + gy - kRadius);

                glm::vec2 jitter = Hash22Cpu(glm::vec2(cell), seed_ + 97) * 0.35f;
                glm::vec2 pos = (glm::vec2(cell) + 0.5f + jitter) * macroCellSize_;

                float alt = EvalBaseHeightCpu(pos);
                nodes[idx].position  = pos;
                nodes[idx].altitude  = alt;
                float elevFactor = glm::smoothstep(oceanLevel_ + 15.0f, highMountainHeight_ * 0.5f, alt);
                nodes[idx].waterFlow = 0.25f + 1.5f * elevFactor;
                filledAlt[idx]       = alt;
            }
        }

        // 2. Priority-Flood : routage garanti sans cuvette bloquante
        using QueueItem = std::pair<float, int>;
        std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> pq;

        for (int gy = 0; gy < kSide; ++gy) {
            for (int gx = 0; gx < kSide; ++gx) {
                const int idx = gy * kSide + gx;
                const bool isBorder = (gx == 0 || gx == kSide - 1 || gy == 0 || gy == kSide - 1);
                const bool isOcean  = (nodes[idx].altitude <= oceanLevel_);
                if (isBorder || isOcean) {
                    visited[idx] = true;
                    pq.push({filledAlt[idx], idx});
                }
            }
        }

        while (!pq.empty()) {
            auto [altU, u] = pq.top();
            pq.pop();

            const int gx = u % kSide;
            const int gy = u / kSide;

            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const int nx = gx + dx;
                    const int ny = gy + dy;
                    if (nx < 0 || nx >= kSide || ny < 0 || ny >= kSide) continue;

                    const int v = ny * kSide + nx;
                    if (visited[v]) continue;

                    visited[v] = true;
                    downstream[v] = u;

                    if (filledAlt[v] <= altU) {
                        filledAlt[v] = altU + 0.05f;
                    }
                    pq.push({filledAlt[v], v});
                }
            }
        }

        // 3. Accumulation des débits
        std::vector<int> order(kCount);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return filledAlt[a] > filledAlt[b];
        });

        for (int u : order) {
            int v = downstream[u];
            if (v != -1) {
                nodes[v].waterFlow += nodes[u].waterFlow;
            }
        }

        auto calcHalfWidth = [&](float flow) {
            return glm::clamp(riverWidthMin_ + std::sqrt(flow) * 4.5f, riverWidthMin_, riverWidthMax_) * 0.5f;
        };

        auto isActiveEdge = [&](int u) {
            int v = downstream[u];
            if (v == -1) return false;
            if (nodes[u].waterFlow < minRiverFlow_) return false;
            if (nodes[u].altitude > highMountainHeight_ * 0.7f) return false;
            return true;
        };

        std::vector<bool> hasActiveUpstream(kCount, false);
        for (int u = 0; u < kCount; ++u) {
            if (isActiveEdge(u)) {
                hasActiveUpstream[downstream[u]] = true;
            }
        }

        // 4. Subdivision & lissage par courbes de Bézier quadratiques
        std::vector<MacroEdge> edges;
        edges.reserve(kMaxEdges);

        auto pushEdge = [&](glm::vec2 p0, glm::vec2 p1, float h0, float h1, float w0, float w1) {
            if (static_cast<int>(edges.size()) >= kMaxEdges) return;
            MacroEdge e{};
            e.p0 = p0;
            e.p1 = p1;
            e.h0 = h0;
            e.h1 = h1;
            e.w0 = w0;
            e.w1 = w1;
            edges.push_back(e);
        };

        for (int u = 0; u < kCount; ++u) {
            if (!isActiveEdge(u)) continue;

            const int v = downstream[u];
            const glm::vec2 midUV = 0.5f * (nodes[u].position + nodes[v].position);
            const float     altUV = 0.5f * (filledAlt[u] + filledAlt[v]);
            const float     wU    = calcHalfWidth(nodes[u].waterFlow);
            const float     wV    = calcHalfWidth(nodes[v].waterFlow);
            const float     wMidU = 0.5f * (wU + wV);

            if (!hasActiveUpstream[u]) {
                pushEdge(nodes[u].position, midUV, filledAlt[u], altUV, 0.0f, wMidU);
            }

            if (isActiveEdge(v)) {
                const int w = downstream[v];
                const glm::vec2 midVW = 0.5f * (nodes[v].position + nodes[w].position);
                const float     altVW = 0.5f * (filledAlt[v] + filledAlt[w]);
                const float     wW    = calcHalfWidth(nodes[w].waterFlow);
                const float     wMidV = 0.5f * (wV + wW);

                glm::vec2 prevP = midUV;
                float     prevH = altUV;
                float     prevW = wMidU;

                for (int s = 1; s <= kSubdivs; ++s) {
                    const float t  = static_cast<float>(s) / static_cast<float>(kSubdivs);
                    const float it = 1.0f - t;

                    glm::vec2 curP = (it * it) * midUV + (2.0f * it * t) * nodes[v].position + (t * t) * midVW;
                    float     curH = (it * it) * altUV + (2.0f * it * t) * filledAlt[v] + (t * t) * altVW;
                    float     curW = glm::mix(wMidU, wMidV, t);

                    pushEdge(prevP, curP, prevH, curH, prevW, curW);
                    prevP = curP;
                    prevH = curH;
                    prevW = curW;
                }
            } else {
                pushEdge(midUV, nodes[v].position, altUV, filledAlt[v], wMidU, wV * 1.25f);
            }
        }

        macroEdgeCount_ = static_cast<int>(edges.size());
        nodesBuffer_.Upload(nodes.data(), nodes.size() * sizeof(MacroNode));
        if (!edges.empty()) {
            edgesBuffer_.Upload(edges.data(), edges.size() * sizeof(MacroEdge));
        }
    }

    gpu::ShaderProgram* computeTerrain_   = nullptr;
    std::uint32_t       targetGeneration_ = 1;

    float oceanLevel_          = 0.0f;
    float swampLevel_          = 12.0f;
    int   seed_                = 1337;

    // Échelles macro & relief (calibrées Alpes / Pyrénées / Plateaux)
    float continentScale_      = 12000.0f;
    float mountainScale_       = 3600.0f;
    float heightAmplitude_     = 2800.0f;
    int   octaves_             = 7;
    float lacunarity_          = 2.05f;
    float gain_                = 0.5f;
    float domainWarp_          = 280.0f;

    // Hydrologie
    float riverWidthMin_       = 4.0f;
    float riverWidthMax_       = 45.0f;
    float riverDepth_          = 8.0f;
    float bankWidth_           = 45.0f;
    float marshSlopeThreshold_ = 0.04f;

    // Climat & seuils d'altitude
    float moistureScale_       = 4500.0f;
    float beachMaxHeight_      = 10.0f;
    float highMountainHeight_  = 1100.0f;

    // Streaming & graphe macro
    int   maxChunksPerFrame_   = 32;
    float macroCellSize_       = 768.0f;
    float minRiverFlow_        = 16.0f;
    float meanderStrength_     = 65.0f;

    glm::ivec2     lastMacroCell_  = { 999999, 999999 };
    int            macroEdgeCount_ = 0;
    bool           macroDirty_     = true;
    gpu::GpuBuffer nodesBuffer_;
    gpu::GpuBuffer edgesBuffer_;
};

}  // namespace
REGISTER_SYSTEM_ORDERED(BiomeHydrologySystem, PassStage::WorldCompute, 0);
}  // namespace env::world
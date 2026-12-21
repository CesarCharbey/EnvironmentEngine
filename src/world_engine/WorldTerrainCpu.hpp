#pragma once
// =============================================================================
//  src/world_engine/WorldTerrainCpu.hpp                                 [DEV 1]
//  Évaluation CPU du climat, des masques montagneux et du relief (miroir des
//  shaders world_climate.glsl / world_relief.glsl pour heightRange & hydro).
// =============================================================================
#include <glm/glm.hpp>

#include "world_engine/WorldGenParams.hpp"

namespace env::world {

struct ClimateSample {
    float continentalness = 0.0f;
    float moisture        = 0.0f;
    float temp            = 0.0f;
    float tectonic        = 0.0f;
    float beachAllow      = 0.0f;
    float swamp           = 0.0f;
    float desert          = 0.0f;
    float plains          = 0.0f;
    float forest          = 0.0f;
    float jungle          = 0.0f;
    float plateauMask     = 0.0f;
    float alpineMask      = 0.0f;
    float mountainStrength = 0.0f;  ///< max(alpineMask, plateauMask * 0.9)
};

glm::vec2 Hash22Cpu(glm::vec2 p, int seed);
float     PerlinCpu(glm::vec2 p, int seed);

/// Taille d'une plaque tectonique (m) et position monde de la graine de la cellule `plateCell`.
float      PlateSizeMeters(const WorldGenParams& p) noexcept;
glm::vec2  PlateSeedWorldPos(glm::ivec2 plateCell, const WorldGenParams& p);
glm::ivec2 WorldPosToPlateCell(glm::vec2 worldPos, const WorldGenParams& p);

ClimateSample EvalClimateCpu(glm::vec2 worldPos, const WorldGenParams& p);
float         EvalMacroBaseHeightCpu(glm::vec2 worldPos, const WorldGenParams& p, ClimateSample* outClimate = nullptr);
float         EvalTerrainHeightFromMacroCpu(glm::vec2 worldPos, float hMacro, const ClimateSample& c,
                                            const WorldGenParams& p, bool applySwamp = true);
float         EvalTerrainHeightCpu(glm::vec2 worldPos, const WorldGenParams& p, ClimateSample* outClimate = nullptr);
glm::vec2     EstimateChunkHeightRange(glm::ivec2 chunkCoord, const WorldGenParams& p);

}  // namespace env::world

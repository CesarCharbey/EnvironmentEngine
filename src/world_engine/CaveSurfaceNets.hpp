#pragma once
// =============================================================================
//  src/world_engine/CaveSurfaceNets.hpp                                 [DEV 1]
//  Génération de segments de cavernes fluviales sous montagne + extracteur
//  3D Surface Nets (CPU pur, thread-safe, sans dépendance OpenGL).
// =============================================================================
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "contracts/WorldContracts.hpp"
#include "world_engine/HydrologyBridge.hpp"

namespace env::world {

struct CaveMeshData {
    std::vector<CaveVertex>    vertices;
    std::vector<std::uint32_t> indices;
    std::vector<CaveVertex>    waterVertices;
    std::vector<std::uint32_t> waterIndices;
    float                      minY = 0.0f;
    float                      maxY = 0.0f;
};

/// Marque `tunnel0/1` et `vaultH0/1` directement sur les `MacroEdge` avant upload GPU,
/// calcule la distance aux bouches de portails, et retourne la liste des `CaveSegment`.
std::vector<CaveSegment> TagTunnelEdgesAndBuildCaves(std::vector<MacroEdge>& edges, const WorldGenParams& p);

/// Version lecture seule (ne modifie pas le vecteur appelant).
std::vector<CaveSegment> BuildCaveSegments(const std::vector<MacroEdge>& edges, const WorldGenParams& p);

/// Test rapide O(N_segments) : vrai si une caverne peut toucher le chunk (avec marge de couture).
bool ChunkMayHaveCaves(glm::ivec2 chunkCoord, const std::vector<CaveSegment>& segments);

/// Évalue directement la SDF de caverne au point monde `worldPos` (< 0 = roche, > 0 = air).
float EvalCaveSdfAt(glm::vec3 worldPos, const HydrologySnapshot& hydro);

/// Extrait le maillage Surface Nets 3D d'un chunk (coordonnées locales dans `CaveVertex`, normales monde).
CaveMeshData ExtractChunkCaveMesh(glm::ivec2 chunkCoord, const HydrologySnapshot& hydro, float cellSize = 2.0f);

}  // namespace env::world

#pragma once
// =============================================================================
//  src/world_engine/MacroHydrologyGraph.hpp                             [DEV 1]
//  Construction du graphe de drainage macro : des centres de biomes montagneux
//  jusqu'à l'océan, avec routage Priority-Flood et lissage Bézier quadratique.
// =============================================================================
#include <vector>

#include <glm/glm.hpp>

#include "world_engine/WorldGenParams.hpp"

namespace env::world {

/// Construit les nœuds et les arêtes lissées autour de `centerCell` (max 512 nœuds, 1024 arêtes).
void BuildMacroHydrologyGraph(glm::ivec2 centerCell, const WorldGenParams& p,
                              std::vector<MacroNode>& outNodes, std::vector<MacroEdge>& outEdges);

}  // namespace env::world

#pragma once
// =============================================================================
//  src/world_engine/MacroHydrologyGraph.hpp                             [DEV 1]
//  Génération fluviale locale par plaque tectonique (arXiv:2610.00301v1) :
//   * chaque plaque Voronoi (plateCell) est calculée de façon 100 % indépendante
//     et déterministe, puis mise en cache paresseusement (LRU) ;
//   * grille basse résolution 48x48 couvrant la plaque + Priority-Flood amorcé
//     uniquement par les côtes/océans de cette plaque ;
//   * ajustement monotone (h1 <= h0), recalage thalweg en montagne, lissage Bézier
//     quadratique et embouchures prolongées jusque dans la mer.
// =============================================================================
#include <vector>

#include <glm/glm.hpp>

#include "world_engine/WorldGenParams.hpp"
#include "world_engine/WorldTerrainCpu.hpp"

namespace env::world {

/// Capacités GPU des buffers agrégés (ensemble des plaques actives autour de la caméra).
inline constexpr int kMacroGraphMaxNodes = 4096;  // aperçu debug des nœuds
inline constexpr int kMacroGraphMaxEdges = 24576; // segments Bézier des plaques actives (3x3)

/// Buffers de travail réutilisés entre deux calculs de plaque.
struct MacroGraphScratch {
    std::vector<ClimateSample> climates;
    std::vector<float>         filledAlt;
    std::vector<float>         riverAlt;
    std::vector<int>           downstream;
    std::vector<int>           inDegree;
    std::vector<bool>          visited;
    std::vector<bool>          inPlate;
    std::vector<int>           sources;
    std::vector<bool>          onMainPath;
    std::vector<int>           order;
    std::vector<bool>          hasActiveUpstream;
};

/// Construit le réseau fluvial complet et autonome de la plaque `plateCell`.
/// Fonction pure (aucun état global) : peut s'exécuter sur un thread de travail.
void BuildPlateHydrology(glm::ivec2 plateCell, const WorldGenParams& p,
                         std::vector<MacroNode>& outNodes, std::vector<MacroEdge>& outEdges,
                         MacroGraphScratch& scratch);

/// Variante de confort (alloue ses buffers de travail).
void BuildPlateHydrology(glm::ivec2 plateCell, const WorldGenParams& p,
                         std::vector<MacroNode>& outNodes, std::vector<MacroEdge>& outEdges);

}  // namespace env::world

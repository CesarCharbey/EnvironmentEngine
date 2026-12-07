#pragma once
// =============================================================================
//  src/world_engine/HydrologyBridge.hpp                                 [DEV 1]
//  Snapshot immuable du réseau fluvial + segments de tunnels/cavernes produit
//  par BiomeHydrologySystem et consommé en lecture seule (sur thread de fond)
//  par CaveMeshSystem via ctx.registry.ctx().
// =============================================================================
#include <cstdint>
#include <memory>
#include <vector>

#include <glm/glm.hpp>

#include "world_engine/WorldGenParams.hpp"

namespace env::world {

/// Segment de tunnel / voûte de rivière sous un massif montagneux.
struct CaveSegment {
    glm::vec2 p0{0.0f};        ///< amont (m monde)
    glm::vec2 p1{0.0f};        ///< aval (m monde)
    float     h0          = 0.0f; ///< altitude rivière amont (m)
    float     h1          = 0.0f; ///< altitude rivière aval (m)
    float     w0          = 0.0f; ///< demi-largeur rivière amont (m)
    float     w1          = 0.0f; ///< demi-largeur rivière aval (m)
    float     vaultH0     = 16.0f;///< hauteur de voûte au-dessus de la rivière amont (m)
    float     vaultH1     = 16.0f;///< hauteur de voûte au-dessus de la rivière aval (m)
    float     portal0     = 1.0f; ///< facteur d'enfoncement [0 = entrée/sortie, 1 = cœur]
    float     portal1     = 1.0f; ///< facteur d'enfoncement [0 = entrée/sortie, 1 = cœur]
    float     portalDist0 = 0.0f; ///< distance curviligne (m) depuis la bouche ouverte la plus proche (amont)
    float     portalDist1 = 0.0f; ///< distance curviligne (m) depuis la bouche ouverte la plus proche (aval)
};

/// Instantané cohérent (immutable après création) pour extraction asynchrone de cavernes.
struct HydrologySnapshot {
    std::uint32_t            paramsEpoch = 0;
    std::uint32_t            graphEpoch  = 0;
    WorldGenParams           params;
    std::vector<MacroEdge>   edges;
    std::vector<CaveSegment> caveSegments;
};

/// Contexte ECS stocké dans ctx.registry.ctx().
struct ActiveHydrologyContext {
    std::shared_ptr<const HydrologySnapshot> snapshot;
};

}  // namespace env::world

#pragma once
// =============================================================================
//  src/world_engine/WorldGenParams.hpp                                  [DEV 1]
//  Paramètres de génération du monde, miroir std140 UBO_BiomeHydroParams et
//  structures du graphe hydrologique macro.
// =============================================================================
#include <cstdint>
#include <glm/glm.hpp>

namespace env::world {

struct alignas(16) MacroNode {
    glm::vec2 position{0.0f};
    float     altitude  = 0.0f;
    float     waterFlow = 0.0f;
};

struct alignas(16) MacroEdge {
    glm::vec2 p0{0.0f};     ///< amont
    glm::vec2 p1{0.0f};     ///< aval
    float     h0      = 0.0f; ///< altitude amont
    float     h1      = 0.0f; ///< altitude aval
    float     w0      = 0.0f; ///< demi-largeur amont (0 à la source)
    float     w1      = 0.0f; ///< demi-largeur aval
    float     tunnel0 = 0.0f; ///< facteur tunnel amont [0 = ciel ouvert, 1 = cœur sous montagne]
    float     tunnel1 = 0.0f; ///< facteur tunnel aval [0 = ciel ouvert, 1 = cœur sous montagne]
    float     vaultH0 = 0.0f; ///< hauteur de voûte amont (m)
    float     vaultH1 = 0.0f; ///< hauteur de voûte aval (m)
};
static_assert(sizeof(MacroEdge) == 48, "MacroEdge: 3 x vec4 (std430)");

struct WorldGenParams {
    // Niveaux d'eau (écrits dans GlobalEnvironmentUBO)
    float oceanLevel = 0.0f;
    float swampLevel = 2.0f;
    int   seed       = 1339;

    // Échelles macro & relief
    float continentScale  = 4000.0f;
    float mountainScale   = 500.0f;
    float heightAmplitude = 600.0f;
    int   octaves         = 4;
    float lacunarity      = 2.05f;
    float gain            = 0.5f;
    float domainWarp      = 260.0f;

    // Hydrologie
    float riverWidthMin       = 4.0f;
    float riverWidthMax       = 42.0f;
    float riverDepth          = 4.0f;
    float bankWidth           = 6.0f;
    float marshSlopeThreshold = 0.04f;

    // Érosion & géomorphologie (détails analytiques)
    float erosionStrength     = 1.0f;
    float ridgeSharpness      = 1.0f;
    float strataStrength      = 1.0f;
    float microReliefStrength = 1.0f;

    // Climat & seuils d'altitude
    float moistureScale      = 4500.0f;
    float beachMaxHeight     = 17.0f;
    float highMountainHeight = 1350.0f;

    // Graphe hydrologique macro
    float macroCellSize   = 320.0f;
    float minRiverFlow    = 5.0f;
    float meanderStrength = 45.0f;

    // Budget GPU
    int maxChunksPerFrame = 32;
};

/// Miroir std140 de BiomeHydroParamsBlock (shaders/world/world_params.glsl), UBO_BiomeHydroParams.
struct alignas(16) BiomeHydroParamsUbo {
    glm::vec4  scales0{0.0f};
    glm::vec4  fbmParams{0.0f};
    glm::vec4  levels0{0.0f};
    glm::vec4  hydro0{0.0f};
    glm::vec4  erosion0{1.0f};
    glm::ivec4 counts0{0};
};
static_assert(sizeof(BiomeHydroParamsUbo) == 6 * 16, "BiomeHydroParamsUbo: layout std140");

inline BiomeHydroParamsUbo BuildBiomeHydroParamsUbo(const WorldGenParams& p, int macroEdgeCount) noexcept {
    BiomeHydroParamsUbo u;
    u.scales0   = {p.continentScale, p.mountainScale, p.heightAmplitude, p.domainWarp};
    u.fbmParams = {p.lacunarity, p.gain, p.moistureScale, p.meanderStrength};
    u.levels0   = {p.oceanLevel, p.swampLevel, p.beachMaxHeight, p.highMountainHeight};
    u.hydro0    = {p.riverWidthMax * 0.5f, p.riverDepth, p.bankWidth, p.marshSlopeThreshold};
    u.erosion0  = {p.erosionStrength, p.ridgeSharpness, p.strataStrength, p.microReliefStrength};
    u.counts0   = {p.octaves, p.seed, macroEdgeCount, 0};
    return u;
}

}  // namespace env::world

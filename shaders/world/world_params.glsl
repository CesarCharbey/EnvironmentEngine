// shaders/world/world_params.glsl                                      [DEV 1]
// Constantes, structures, UBO et SSBO partagés par les shaders de génération du monde.
#ifndef ENV_WORLD_PARAMS_GLSL
#define ENV_WORLD_PARAMS_GLSL

const int B_OCEAN        = 0;
const int B_BEACH        = 1;
const int B_DESERT       = 2;
const int B_PLAINS       = 3;
const int B_FOREST       = 4;
const int B_JUNGLE       = 5;
const int B_SWAMP        = 6;
const int B_HIGHMOUNTAIN = 7;

struct MacroEdge {
    vec2  p0;
    vec2  p1;
    float h0;
    float h1;
    float w0;
    float w1;
    float tunnel0;
    float tunnel1;
    float vaultH0;
    float vaultH1;
};

layout(std430, binding = SSBO_HydroGraphEdges) readonly buffer HydroEdgesSSBO {
    MacroEdge uMacroEdges[];
};

layout(std140, binding = UBO_BiomeHydroParams) uniform BiomeHydroParamsBlock {
    vec4  scales0;    // x=continentScale, y=mountainScale, z=heightAmplitude, w=domainWarp
    vec4  fbmParams;  // x=lacunarity, y=gain, z=moistureScale, w=meanderStrength
    vec4  levels0;    // x=oceanLevel, y=swampLevel, z=beachMaxHeight, w=highMountainHeight
    vec4  hydro0;     // x=riverHalfWidth, y=riverDepth, z=bankWidth, w=marshSlopeThreshold
    vec4  erosion0;   // x=erosionStrength, y=ridgeSharpness, z=strataStrength, w=microReliefStrength
    ivec4 counts0;    // x=octaves, y=seed, z=macroEdgeCount, w=0
} uWorld;

#define uContinentScale      (uWorld.scales0.x)
#define uMountainScale       (uWorld.scales0.y)
#define uHeightAmplitude     (uWorld.scales0.z)
#define uDomainWarp          (uWorld.scales0.w)
#define uLacunarity          (uWorld.fbmParams.x)
#define uGain                (uWorld.fbmParams.y)
#define uMoistureScale       (uWorld.fbmParams.z)
#define uMeanderStrength     (uWorld.fbmParams.w)
#define uOceanLevel          (uWorld.levels0.x)
#define uSwampLevel          (uWorld.levels0.y)
#define uBeachMaxHeight      (uWorld.levels0.z)
#define uHighMountainHeight  (uWorld.levels0.w)
#define uRiverHalfWidth      (uWorld.hydro0.x)
#define uRiverDepth          (uWorld.hydro0.y)
#define uBankWidth           (uWorld.hydro0.z)
#define uMarshSlopeThreshold (uWorld.hydro0.w)
#define uErosionStrength     (uWorld.erosion0.x)
#define uRidgeSharpness      (uWorld.erosion0.y)
#define uStrataStrength      (uWorld.erosion0.z)
#define uMicroReliefStrength (uWorld.erosion0.w)
#define uOctaves             (uWorld.counts0.x)
#define uSeed                (uWorld.counts0.y)
#define uMacroEdgeCount      (uWorld.counts0.z)  // total du graphe (info) ; le shader itère sur uChunkEdgeCount

struct ClimateData {
    float continentalness;
    float moisture;
    float temp;
    float tectonic;       // < 0.42 : Plateaux | milieu : Basses terres | > 0.58 : Alpes
    float beachAllow;     // 0 : falaise côtière, 1 : plage douce
    float swamp;          // Masque de cuvette humide côtière
    float desert;
    float plains;
    float forest;
    float jungle;
    float plateauMask;    // Masque additif des massifs de plateaux
    float alpineMask;     // Masque additif des chaînes alpines
};

// Uniforms par chunk (posés avant chaque dispatch)
uniform ivec2 uChunkCoord;
uniform int   uChunkResolution;  // texels par côté : 256 (LOD 0), 128 (LOD 1), 64 (LOD 2)
uniform int   uLodLevel;         // 0 = proche ... kChunkLodCount-1 = lointain
uniform int   uChunkEdgeOffset;  // premier segment de rivière du chunk dans uMacroEdges[]
uniform int   uChunkEdgeCount;   // 0 = aucune rivière à proximité : carving sauté

// Taille d'un texel (m) : pilote le band-limiting anti-aliasing selon le LOD
float chunkTexelSize() {
    return CHUNK_SIZE_METERS / float(uChunkResolution);
}

vec2 texelToWorld(ivec2 texel) {
    return vec2(uChunkCoord) * CHUNK_SIZE_METERS + (vec2(texel) + 0.5) * chunkTexelSize();
}

#endif  // ENV_WORLD_PARAMS_GLSL

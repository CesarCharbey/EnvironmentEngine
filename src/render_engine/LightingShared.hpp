#pragma once
// =============================================================================
//  src/render_engine/LightingShared.hpp                             [DEV 2]
//
//  Réglages et état d'éclairage partagés entre les passes du Render Engine qui
//  éclairent des surfaces avec la même physique (shaders/render/surface_lighting.glsl) :
//    * DeferredLightingSystem : propriétaire des réglages (son panneau) et de l'état de la frame ;
//    * WaterOceanRiverSystem  : éclaire l'eau en forward avec exactement les mêmes paramètres ;
//    * VolumetricGodRaysSystem : exposition + tonemap vers scene.display (réglages d'exposition).
//
//  Interne au territoire Dev 2 (aucun contrat) : jamais inclus hors de src/render_engine/.
// =============================================================================
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <entt/entt.hpp>

#include "contracts/GpuBindings.hpp"
#include "contracts/WorldContracts.hpp"
#include "core/RenderBlackboard.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "core/gpu/ShaderManager.hpp"
#include "render_engine/WeatherField.hpp"

namespace env::render {

/// Producteur de scene.display (passe de tonemap).
inline constexpr std::string_view kTonemapProducer = "VolumetricGodRaysSystem";

/// Paramètres des nuages tels qu'ils ont servi à la frame de calcul de la carte météo (VolumetricGodRaysSystem),
/// relus par la capture de l'IBL (DynamicIBLSystem) à la frame suivante : uniforms de cloud_density.glsl et
/// cloud_march.glsl. Les positions sont relatives à `originChunk` (recalées par SetCloudUniforms).
struct CloudParams {
    bool       valid = false;            ///< nuages actifs, bruits et carte météo publiés
    float      bottom = 1500.0f, top = 4500.0f;
    float      shapeScale = 6500.0f, detailScale = 600.0f, detailStrength = 0.48f, curl = 0.35f;
    glm::vec3  shapeOffset{0.0f}, detailOffset{0.0f};
    glm::vec2  macroOffsetUV{0.0f};
    glm::vec2  weatherOriginRel{0.0f};
    float      weatherExtent = 40000.0f;
    glm::vec2  skew{0.0f};
    float      extinction = 0.04f, hgForward = 0.6f, hgBackward = -0.3f, silver = 1.5f, powder = 2.0f;
    float      maxDistance = 60000.0f, fadeDistance = 45000.0f;
    // Cirrus 2.5D (Nubis Evolved 2022)
    float      cirrusAltitude = 7500.0f;
    float      cirrusCoverage = 0.35f;
    float      cirrusType     = 0.5f;    ///< 0 = streaky, 0.5 = wispy, 1 = round (cirrocumulus)
    float      cirrusScale    = 24000.0f;
    glm::vec2  cirrusOffset{0.0f};
    glm::vec2  cirrusStretchOffsetUV{0.0f};
    glm::vec2  cirrusWindDir{1.0f, 0.0f};
    // Éclairs internes (Nubis Evolved 2022)
    glm::vec3  lightningPosRel{0.0f};
    float      lightningIntensity = 0.0f;
    glm::ivec2 originChunk{0};
};

/// État de l'éclair courant (intra-nuageux ou arc nuage-sol), publié par VolumetricGodRaysSystem (Update).
struct LightningState {
    glm::vec3  startPosRel{0.0f};      ///< sommet de l'éclair (dans le nuage), relatif à originChunk
    glm::vec3  endPosRel{0.0f};        ///< pied de l'éclair (sol / océan), relatif à originChunk
    float      intensity = 0.0f;       ///< enveloppe courante [0, ~2] (0 = inactif)
    float      branchIntensity = 0.0f; ///< enveloppe des branches secondaires
    float      progress = 1.0f;        ///< progression du traceur [0, 1]
    bool       hasBolt = false;        ///< true = arc nuage-sol, false = intra-nuageux
    glm::ivec2 originChunk{0};         ///< origine de rendu associée
};

struct LightingShared {
    // --- Réglages (panneau de DeferredLightingSystem) ---
    float sunScale               = 1.0f;
    float moonScale              = 1.0f;
    float iblScale               = 1.0f;
    bool  specularOcclusion      = true;
    bool  terrainShadows         = true;
    bool  contactShadows         = true;
    float shadowPenumbraDeg      = 1.0f;
    bool  voxelShadows           = true;
    bool  voxelGI                = true;
    float giIntensity            = 1.0f;
    float voxelShadowSoftnessDeg = 2.3f;     // tan ≈ 0,04
    float fogHeightFalloff       = 0.0018f;  // hauteur d'échelle ~555 m
    bool  fogShadows             = true;     // ombre volumétrique du brouillard (VXGI)
    float windStrength           = 1.0f;     // vent végétation partagé (G-Buffer, herbe, CSM)

    // --- Ombre des nuages : écrit par VolumetricGodRaysSystem avec la carte (lue à la frame suivante) ---
    bool       cloudShadowValid    = false;            ///< carte calculée (nuages et ombres actifs)
    float      cloudLayerAltitude  = 1500.0f;          ///< m : base de la couche (plan de projection)
    float      cloudShadowExtent   = 20000.0f;         ///< m
    glm::vec2  cloudShadowOrigin{0.0f};                ///< m : centre, relatif à cloudShadowOriginChunk
    glm::ivec2 cloudShadowOriginChunk{0};              ///< origine de rendu de la frame de calcul
    glm::vec3  cloudShadowLight{0.0f, 1.0f, 0.0f};     ///< astre pour lequel la carte a été calculée

    // --- God rays : distance de marche (0 = inactifs), écrite par VolumetricGodRaysSystem (Update) ---
    float godRayDistance = 0.0f;

    // --- Nuages : écrit par VolumetricGodRaysSystem avec la carte météo, lu par la capture de l'IBL ---
    CloudParams clouds;

    // --- Éclairage dynamique d'orage : écrit par VolumetricGodRaysSystem (Update), lu par surfaces/eau/pluie ---
    LightningState lightning;

    // --- Carte météo spatiale : partagée entre CelestialAtmosphereSystem et VolumetricGodRaysSystem ---
    WeatherFieldState weatherField;
    float             snowAccumulation = 0.0f; ///< neige accumulée au sol [0, 1] (machine à états Celestial)
    float             dustAccumulation = 0.0f; ///< dépôt de poussière/sable au sol [0, 1] (machine à états Celestial)

    // --- Réglages d'exposition (panneau de VolumetricGodRaysSystem) ---
    float exposureCompensationEv = 0.15f;
    float nightAdaptation        = 0.38f;
    bool  moonlightShift         = true;

    // --- État de la frame (DeferredLightingSystem::Update / Render) ---
    bool      gbufferAvailable     = false;
    bool      atmoAvailable        = false;
    bool      iblAvailable         = false;
    bool      cloudShadowAvailable = false;
    bool      voxelAvailable       = false;
    bool      voxelFineAvailable   = false;
    GLuint    voxelGridFineTex     = 0;
    bool      focusAvailable       = false;
    glm::vec3 focusChunkOrigin{0.0f};
    bool      dataView             = false;  ///< vue de debug « données brutes » : pas d'exposition
    bool      hideMockWhenWorldReady = true; ///< masque le chunk mock (0,0) dès que Dev 1 fournit de vrais chunks

    // --- Ombre macro du relief (TerrainShadowSystem : mosaïque 2D + balayage directionnel) ---
    bool          terrainShadowEnabled     = true;
    bool          terrainShadowValid       = false;
    GLuint        terrainShadowTex         = 0;
    glm::ivec2    terrainShadowOriginChunk{0};
    float         terrainShadowExtent      = 0.0f;
    float         terrainShadowTexelSize   = 8.0f;
    glm::vec3     terrainShadowLight{0.0f, 1.0f, 0.0f};
    std::uint64_t terrainShadowFrame       = ~std::uint64_t{0};

    // --- Shadow maps en cascades (CascadedShadowSystem : terrain + végétation 0..500 m) ---
    bool                        csmEnabled = true;
    bool                        csmValid   = false;
    GLuint                      csmShadowTex = 0;  ///< GL_TEXTURE_2D_ARRAY DEPTH32F compare
    std::array<glm::mat4, 3>    csmViewProj{glm::mat4(1.0f), glm::mat4(1.0f), glm::mat4(1.0f)};
    glm::vec3                   csmSplits{40.0f, 160.0f, 500.0f};
    glm::vec3                   csmTexelSizes{0.04f, 0.16f, 0.49f};
    float                       csmSoftness = 1.0f;
    glm::vec3                   csmLightDir{0.0f, 1.0f, 0.0f};
    std::uint64_t               csmFrame = ~std::uint64_t{0};

    // --- GI champ proche SSILVB (ScreenSpaceGISystem : Hi-Z + bitmask + bounce N-1) ---
    bool          ssgiEnabled         = true;
    bool          ssgiValid           = false;
    GLuint        ssgiTex             = 0;
    std::uint64_t ssgiFrame           = ~std::uint64_t{0};
    float         ssgiAoStrength      = 1.0f;
    float         ssgiBounceIntensity = 1.0f;
    float         ssgiMaxDist         = 180.0f;
    GLuint        ssgiPrevLitTex      = 0;
    int           ssgiPrevLitWidth    = 0;
    int           ssgiPrevLitHeight   = 0;
    bool          ssgiPrevLitValid    = false;
    std::uint64_t ssgiPrevLitFrame    = ~std::uint64_t{0};

    // --- VXGI demi-résolution + upsample bilatéral (ScreenSpaceGISystem) ---
    bool          vxgiHalfValid       = false;
    GLuint        vxgiHalfTex         = 0;
    std::uint64_t vxgiHalfFrame       = ~std::uint64_t{0};

    // --- Synchronisation éclairage HDR <-> tonemap (index de frame) ---
    /// Dernière frame où la passe de tonemap a tourné (son Render).
    std::uint64_t tonemapFrame = ~std::uint64_t{0};
    /// Dernière frame où l'éclairage a écrit scene.color en HDR (sinon : repli LDR encodé).
    std::uint64_t hdrFrame     = ~std::uint64_t{0};

    // --- Meshes 3D de végétation publiés par DeferredGPassSystem pour CascadedShadowSystem ---
    struct FoliageMeshInfo {
        GLuint     vao = 0;
        GLuint     albedoAtlasTex = 0;
        glm::uvec4 indexCounts{0u};
        glm::uvec4 firstIndices{0u};
        glm::ivec4 baseVertices{0};
        glm::uvec4 indexCountsLod1{0u};
        glm::uvec4 firstIndicesLod1{0u};
        glm::ivec4 baseVerticesLod1{0};
        glm::uvec4 indexCountsLod2{0u};
        glm::uvec4 firstIndicesLod2{0u};
        glm::ivec4 baseVerticesLod2{0};
        std::uint32_t coniferLod0IndexCount  = 0;
        std::uint32_t coniferLod0FirstIndex  = 0;
        std::int32_t  coniferLod0BaseVertex  = 0;
        std::uint32_t coniferLod1IndexCount  = 0;
        std::uint32_t coniferLod1FirstIndex  = 0;
        std::int32_t  coniferLod1BaseVertex  = 0;
        std::uint32_t coniferProxyIndexCount = 0;
        std::uint32_t coniferProxyFirstIndex = 0;
        std::int32_t  coniferProxyBaseVertex = 0;
        std::uint32_t broadProxyIndexCount   = 0;
        std::uint32_t broadProxyFirstIndex   = 0;
        std::int32_t  broadProxyBaseVertex   = 0;
        glm::vec4  archHeights{1.0f};
        glm::vec4  fadeDistances{130.0f, 202.0f, 2350.0f, 2800.0f};
        glm::uvec4 fromAsset{0u};
        bool       valid = false;
    };
    FoliageMeshInfo foliageMeshes;
};

/// Instance unique, partagée par les systèmes du Render Engine.
inline LightingShared& SharedLighting() {
    static LightingShared shared;
    return shared;
}

/// true si au moins un vrai chunk (hors MockChunkTag) est prêt pour le rendu (HeightNormal valide).
inline bool HasReadyWorldChunks(const entt::registry& registry) {
    auto view = registry.view<const ChunkCoordComponent, const ChunkStateComponent, const ChunkGpuResources>(
        entt::exclude<MockChunkTag>);
    for (const entt::entity e : view) {
        const auto& state = view.get<const ChunkStateComponent>(e);
        const auto& res   = view.get<const ChunkGpuResources>(e);
        if (state.state != ChunkState::Evicting && (state.readyMask & ChunkReady::HeightNormal) != 0 &&
            res.heightNormalTex != 0) {
            return true;
        }
    }
    return false;
}

/// true si l'éclairage a écrit scene.color en HDR linéaire pendant la frame `frame`.
inline bool SceneColorIsHdr(std::uint64_t frame) { return SharedLighting().hdrFrame == frame; }

/// Lie les ressources lues par surface_lighting.glsl (blackboard -> slots du contrat).
inline void BindSurfaceLightingResources(const core::RenderBlackboard& bb) {
    namespace tex = env::bind::tex;
    bb.BindTexture(env::bb::GBufferDepth,           tex::GBufferDepth);
    bb.BindTexture(env::bb::AtmoTransmittanceLUT,   tex::AtmoTransmittance);
    bb.BindTexture(env::bb::AtmoMultiScatteringLUT, tex::AtmoMultiScattering);
    bb.BindTexture(env::bb::AtmoSkyViewLUT,         tex::AtmoSkyView);
    bb.BindTexture(env::bb::IblIrradiance,          tex::IblIrradiance);
    bb.BindTexture(env::bb::IblPrefiltered,         tex::IblPrefiltered);
    bb.BindTexture(env::bb::IblBrdfLUT,             tex::IblBrdfLut);
    bb.BindTexture(env::bb::CloudShadowMap,         tex::CloudShadow);
    // Lecture seule de la carte de hauteur du chunk focus (slot Dev 1 existant) : ombres du relief.
    bb.BindTexture(env::bb::WorldFocusHeightNormal, tex::HeightNormal);
    // VXGI : grilles publiées (L1 = 8 m via blackboard, L0 fin = 2 m sur slot Dev 2 libre).
    bb.BindTexture(env::bb::VoxelGrid,              tex::VoxelGrid);
    const LightingShared& sh = SharedLighting();
    const GLuint fineVoxTex = (sh.voxelFineAvailable && sh.voxelGridFineTex != 0)
                                ? sh.voxelGridFineTex
                                : bb.FallbackTexture(bb::Fallback::Black3D).id;
    glBindTextureUnit(tex::CloudDetailNoise, fineVoxTex);
    // Ombre macro du relief (TerrainShadowSystem) sur slot Dev 2 libre :
    const GLuint tsTex = (sh.terrainShadowEnabled && sh.terrainShadowValid && sh.terrainShadowTex != 0)
                           ? sh.terrainShadowTex
                           : bb.FallbackTexture(bb::Fallback::Black).id;
    glBindTextureUnit(tex::TerrainMaterialArray, tsTex);
    // CSM 2D_ARRAY shadow map (CascadedShadowSystem) sur slot Dev 2 libre :
    if (sh.csmShadowTex != 0) {
        glBindTextureUnit(tex::BlueNoise, sh.csmShadowTex);
    }
    // SSILVB champ proche (ScreenSpaceGISystem) sur slot Dev 2 libre :
    const GLuint ssgiTex = (sh.ssgiEnabled && sh.ssgiValid && sh.ssgiTex != 0)
                             ? sh.ssgiTex
                             : bb.FallbackTexture(bb::Fallback::Black).id;
    glBindTextureUnit(tex::FoliageAlbedoAtlas, ssgiTex);
    // VXGI pré-calculé en demi-résolution + upsample bilatéral sur slot TEX_GodRays (libre hors passes nuages/tonemap) :
    const GLuint vxgiHalfTex = (sh.vxgiHalfValid && sh.vxgiHalfTex != 0)
                                 ? sh.vxgiHalfTex
                                 : bb.FallbackTexture(bb::Fallback::Black).id;
    glBindTextureUnit(tex::GodRays, vxgiHalfTex);
}

/// Miroir std140 de SurfaceLightingBlock (shaders/render/surface_lighting.glsl), UBO_PostParams.
struct alignas(16) SurfaceLightingUbo {
    glm::ivec4 flags0{0};            ///< x=gbufferAvailable, y=iblAvailable, z=cloudShadowAvailable, w=specularOcclusion
    glm::ivec4 flags1{0};            ///< x=voxelAvailable, y=voxelShadows, z=voxelGI, w=terrainShadows
    glm::ivec4 flags2{0};            ///< x=contactShadows, y=focusAvailable, z=fogShadows, w=atmoAvailable
    glm::vec4  scales{0.0f};         ///< x=sunScale, y=moonScale, z=iblScale, w=giIntensity
    glm::vec4  shadowParams{0.0f};   ///< x=voxelShadowSoftness, y=shadowPenumbra, z=fogHeightFalloff, w=godRayDistance
    glm::vec4  focusChunkOrigin{0.0f};  ///< xyz=focusChunkOrigin, w=0
    glm::vec4  cloudShadow0{0.0f};   ///< xy=cloudShadowOrigin + shift, z=cloudLayerAltitude, w=cloudShadowExtent
    glm::vec4  cloudShadow1{0.0f};   ///< xyz=cloudShadowLight, w=0
    glm::vec4  lightning0{0.0f};     ///< xyz=startPos + shift, w=intensity
    glm::vec4  lightning1{0.0f};     ///< xyz=endPos + shift,   w=hasBolt ? 1.0f : 0.0f
    glm::vec4  terrainShadow0{0.0f}; ///< xy=originRel, z=extent, w=texelSize
    glm::vec4  terrainShadow1{0.0f}; ///< xyz=lightDir, w=valid ? 1.0f : 0.0f
    glm::mat4  csmViewProj[3]{glm::mat4(1.0f), glm::mat4(1.0f), glm::mat4(1.0f)};
    glm::vec4  csmSplits{0.0f};      ///< xyz=splits (m), w=valid ? 1.0f : 0.0f
    glm::vec4  csmTexelSizes{0.0f};  ///< xyz=texel size (m) per cascade, w=softness
    glm::vec4  csmLightDir{0.0f};    ///< xyz=lightDir, w=enabled ? 1.0f : 0.0f
    glm::vec4  ssgiParams{0.0f};     ///< x=available, y=aoStrength, z=bounceScale, w=maxDist
};
static_assert(sizeof(SurfaceLightingUbo) == 28 * 16, "SurfaceLightingUbo: layout std140");

/// Construit l'UBO d'éclairage de surface pour la frame courante.
inline SurfaceLightingUbo BuildSurfaceLightingUbo(glm::ivec2 renderOriginChunk) {
    const LightingShared& s      = SharedLighting();
    const glm::vec2       shift  = glm::vec2(s.cloudShadowOriginChunk - renderOriginChunk) * kChunkSizeMeters;
    const glm::vec2       lShift = glm::vec2(s.lightning.originChunk - renderOriginChunk) * kChunkSizeMeters;
    const glm::vec2       tsOriginRel =
        glm::vec2(s.terrainShadowOriginChunk - renderOriginChunk) * kChunkSizeMeters;
    const bool tsValid = s.terrainShadowEnabled && s.terrainShadowValid && s.terrainShadowTex != 0 &&
                         s.terrainShadowExtent > 0.0f;
    const bool csmOk  = s.csmEnabled && s.csmValid && s.csmShadowTex != 0;
    const bool ssgiOk = s.ssgiEnabled && s.ssgiValid && s.ssgiTex != 0;
    const bool vxgiPrecompOk = s.vxgiHalfValid && s.vxgiHalfTex != 0;

    SurfaceLightingUbo u;
    u.flags0 = {s.gbufferAvailable ? 1 : 0, s.iblAvailable ? 1 : 0, s.cloudShadowAvailable ? 1 : 0,
                s.specularOcclusion ? 1 : 0};
    u.flags1 = {s.voxelAvailable ? 1 : 0, s.voxelShadows ? 1 : 0,
                !s.voxelGI ? 0 : (vxgiPrecompOk ? 2 : 1), s.terrainShadows ? 1 : 0};
    u.flags2 = {s.contactShadows ? 1 : 0, s.focusAvailable ? 1 : 0, s.fogShadows ? 1 : 0, s.atmoAvailable ? 1 : 0};
    u.scales = {s.sunScale, s.moonScale, s.iblScale, s.giIntensity};
    u.shadowParams = {std::tan(glm::radians(s.voxelShadowSoftnessDeg)), glm::radians(s.shadowPenumbraDeg),
                      s.fogHeightFalloff, s.godRayDistance};
    u.focusChunkOrigin = glm::vec4(s.focusChunkOrigin, 0.0f);
    u.cloudShadow0     = glm::vec4(s.cloudShadowOrigin + shift, s.cloudLayerAltitude, s.cloudShadowExtent);
    u.cloudShadow1     = glm::vec4(s.cloudShadowLight, 0.0f);
    u.lightning0       = glm::vec4(s.lightning.startPosRel + glm::vec3(lShift.x, 0.0f, lShift.y),
                                   s.lightning.intensity);
    u.lightning1       = glm::vec4(s.lightning.endPosRel + glm::vec3(lShift.x, 0.0f, lShift.y),
                                   s.lightning.hasBolt ? 1.0f : 0.0f);
    u.terrainShadow0   = glm::vec4(tsOriginRel, s.terrainShadowExtent, s.terrainShadowTexelSize);
    u.terrainShadow1   = glm::vec4(s.terrainShadowLight, tsValid ? 1.0f : 0.0f);
    for (int i = 0; i < 3; ++i) u.csmViewProj[i] = s.csmViewProj[static_cast<std::size_t>(i)];
    u.csmSplits     = glm::vec4(s.csmSplits, csmOk ? 1.0f : 0.0f);
    u.csmTexelSizes = glm::vec4(s.csmTexelSizes, s.csmSoftness);
    u.csmLightDir   = glm::vec4(s.csmLightDir, s.csmEnabled ? 1.0f : 0.0f);
    u.ssgiParams    = glm::vec4(ssgiOk ? 1.0f : 0.0f, s.ssgiAoStrength, s.ssgiBounceIntensity, s.ssgiMaxDist);
    return u;
}

/// Miroir std140 de CloudParamsBlock (shaders/render/cloud_density.glsl), UBO_VolumetricParams.
struct alignas(16) CloudParamsUbo {
    glm::vec4 layerAndScales{0.0f};      ///< x=bottom, y=top, z=shapeScale, w=detailScale
    glm::vec4 detailAndSkew{0.0f};       ///< x=detailStrength, y=curl, z=skew.x, w=skew.y
    glm::vec4 shapeOffset{0.0f};         ///< xyz=shapeOffset - shift, w=extinction
    glm::vec4 detailOffset{0.0f};        ///< xyz=detailOffset - shift, w=weatherExtent
    glm::vec4 weatherAndPhase{0.0f};     ///< xy=weatherOriginRel + shift, z=hgForward, w=hgBackward
    glm::vec4 lightingAndDist{0.0f};     ///< x=silver, y=powder, z=maxDistance, w=fadeDistance
    glm::vec4 cirrus0{0.0f};             ///< x=cirrusAltitude, y=cirrusCoverage, z=cirrusType, w=cirrusScale
    glm::vec4 cirrusAndLightning{0.0f};  ///< xy=cirrusOffset - shift, z=lightningIntensity, w=0
    glm::vec4 lightningPos{0.0f};        ///< xyz=lightningPosRel + shift, w=0
    glm::vec4 macroAndCirrusUV{0.0f};    ///< xy=macroOffsetUV, zw=cirrusStretchOffsetUV
};
static_assert(sizeof(CloudParamsUbo) == 10 * 16, "CloudParamsUbo: layout std140");

/// Construit l'UBO des nuages, recalé sur l'origine de rendu `renderOriginChunk`.
inline CloudParamsUbo BuildCloudParamsUbo(const CloudParams& c, glm::ivec2 renderOriginChunk) {
    const glm::vec2 shift = glm::vec2(c.originChunk - renderOriginChunk) * kChunkSizeMeters;
    // Rotation identique à kMacroRot dans cloud_density.glsl (mat2 colonne-major)
    constexpr float kCos37 = 0.7986355f;
    constexpr float kSin37 = 0.6018150f;
    const glm::vec2 shiftMacroUV = shift / std::max(c.shapeScale * 2.37f, 1.0f);
    const glm::vec2 macroUV(
        c.macroOffsetUV.x - (kCos37 * shiftMacroUV.x + kSin37 * shiftMacroUV.y),
        c.macroOffsetUV.y - (-kSin37 * shiftMacroUV.x + kCos37 * shiftMacroUV.y));
    const glm::vec2 windDir = glm::length(c.cirrusWindDir) > 1e-3f ? glm::normalize(c.cirrusWindDir) : glm::vec2(1.0f, 0.0f);
    const glm::vec2 windPerp(-windDir.y, windDir.x);
    const glm::vec2 shiftCirrusUV(
        glm::dot(shift, windDir) * 0.35f / std::max(c.cirrusScale, 1.0f),
        glm::dot(shift, windPerp) * 2.2f / std::max(c.cirrusScale, 1.0f));
    const glm::vec2 cirrusUV = c.cirrusStretchOffsetUV - shiftCirrusUV;

    CloudParamsUbo u;
    u.layerAndScales     = {c.bottom, c.top, c.shapeScale, c.detailScale};
    u.detailAndSkew      = {c.detailStrength, c.curl, c.skew.x, c.skew.y};
    u.shapeOffset        = glm::vec4(c.shapeOffset - glm::vec3(shift.x, 0.0f, shift.y), c.extinction);
    u.detailOffset       = glm::vec4(c.detailOffset - glm::vec3(shift.x, 0.0f, shift.y), c.weatherExtent);
    u.weatherAndPhase    = {c.weatherOriginRel.x + shift.x, c.weatherOriginRel.y + shift.y, c.hgForward, c.hgBackward};
    u.lightingAndDist    = {c.silver, c.powder, c.maxDistance, c.fadeDistance};
    u.cirrus0            = {c.cirrusAltitude, c.cirrusCoverage, c.cirrusType, c.cirrusScale};
    u.cirrusAndLightning = {c.cirrusOffset.x - shift.x, c.cirrusOffset.y - shift.y, c.lightningIntensity, 0.0f};
    u.lightningPos       = glm::vec4(c.lightningPosRel + glm::vec3(shift.x, 0.0f, shift.y), 0.0f);
    u.macroAndCirrusUV   = {macroUV.x, macroUV.y, cirrusUV.x, cirrusUV.y};
    return u;
}

/// Renseigne les uniforms d'exposure.glsl.
inline void SetExposureUniforms(const gpu::ShaderProgram& p) {
    const LightingShared& s = SharedLighting();
    p.Set("uExposureCompensation", s.exposureCompensationEv);
    p.Set("uNightAdaptation",      s.nightAdaptation);
    p.Set("uMoonlightShift",       s.moonlightShift);
}

}  // namespace env::render

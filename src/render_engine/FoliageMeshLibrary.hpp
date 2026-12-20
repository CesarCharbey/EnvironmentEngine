#pragma once
// =============================================================================
//  src/render_engine/FoliageMeshLibrary.hpp                           [DEV 2]
//  Bibliothèque de meshes 3D pour la végétation (ADR-001) :
//    * Charge automatiquement les assets Wavefront .obj/.mtl (+ atlas .tga)
//      depuis assets/foliage/{grass,shrub,tree,rock}.obj s'ils existent.
//    * Fournit des meshes 3D procéduraux riches en repli (herbe multi-brins,
//      buissons feuillus, arbres avec tronc + houppier, rochers facettés).
//    * Empaquette tous les archétypes dans un VBO/IBO/VAO unique (OpenGL 4.6 DSA).
//
//  RÈGLE : ne dépend jamais de src/world_engine/ (Dev 1).
// =============================================================================
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <glad/glad.h>
#include <glm/glm.hpp>

#include "contracts/WorldContracts.hpp"
#include "core/gpu/GpuBuffer.hpp"
#include "core/gpu/Texture2D.hpp"

namespace env::render {

struct FoliageMeshVertex {
    glm::vec3 position{0.0f};            ///< location 0 : espace local du mesh (m, Y = 0 au sol)
    glm::vec3 normal{0.0f, 1.0f, 0.0f};  ///< location 1 : normale unitaire locale
    glm::vec2 uv{0.0f};                  ///< location 2 : coordonnées UV [0, 1]
    glm::vec4 colorWind{1.0f};           ///< location 3 : rgb = couleur linéaire, a = poids du vent [0..1]
    glm::vec2 foliageMeta{0.0f};         ///< location 4 : x = leafMask [0 bois/roche, 1 feuillage], y = AO [0..1]
};
static_assert(sizeof(FoliageMeshVertex) == 56, "FoliageMeshVertex: packed vertex layout");

struct FoliageMeshData {
    std::vector<FoliageMeshVertex> vertices;
    std::vector<std::uint32_t>     indices;
    float                          meshHeight = 1.0f;
    bool                           fromAsset  = false;
    std::string                    sourceLabel;
};

struct FoliageMeshRange {
    std::uint32_t indexCount  = 0;
    std::uint32_t firstIndex  = 0;
    std::int32_t  baseVertex  = 0;
    std::uint32_t vertexCount = 0;
    float         meshHeight  = 1.0f;
    bool          fromAsset   = false;
    std::string   sourceLabel;
};

/// Constructeurs CPU purs (utilisables hors contexte GL pour validation).
FoliageMeshData BuildProceduralFoliageMesh(FoliageArchetype archetype);
FoliageMeshData BuildProceduralFoliageMeshLod1(FoliageArchetype archetype);
bool            LoadWavefrontObjFoliage(const std::filesystem::path& objPath, FoliageArchetype archetype,
                                        FoliageMeshData& outMesh, std::string* outError = nullptr);

class FoliageMeshLibrary {
public:
    void Init(const std::filesystem::path& assetDir);
    bool Reload();
    void Destroy();

    const gpu::VertexArray& Vao() const noexcept { return vao_; }
    void BindAlbedoAtlas(GLuint texUnit) const { albedoAtlas_.BindUnit(texUnit); }
    void BindImpostorAtlas(GLuint texUnit) const { impostorAtlas_.BindUnit(texUnit); }
    void BindImpostorNormalAtlas(GLuint texUnit) const { impostorNormalAtlas_.BindUnit(texUnit); }
    GLuint AlbedoAtlasId() const noexcept { return albedoAtlas_.Id(); }

    const FoliageMeshRange& Range(FoliageArchetype archetype) const noexcept {
        return ranges_[static_cast<std::size_t>(archetype)];
    }
    const FoliageMeshRange& RangeLod1(FoliageArchetype archetype) const noexcept {
        return rangesLod1_[static_cast<std::size_t>(archetype)];
    }
    const FoliageMeshRange& RangeLod2(FoliageArchetype archetype) const noexcept {
        return rangesLod2_[static_cast<std::size_t>(archetype)];
    }
    static constexpr std::size_t kGrassRingSpeciesCount = 4;
    static constexpr std::size_t kGrassRingBucketCount  = 5;  ///< 4 espèces LOD0 + 1 LOD1

    const FoliageMeshRange& ConiferLod0() const noexcept { return coniferLod0_; }
    const FoliageMeshRange& ConiferLod1() const noexcept { return coniferLod1_; }
    const FoliageMeshRange& ConiferShadowProxy() const noexcept { return coniferShadowProxy_; }
    const FoliageMeshRange& BroadShadowProxy() const noexcept { return broadShadowProxy_; }
    const FoliageMeshRange& GrassRingBucket(std::size_t idx) const noexcept { return grassRingBuckets_[idx]; }
    const FoliageMeshRange& GrassRingLod0() const noexcept { return grassRingBuckets_[0]; }
    const FoliageMeshRange& GrassRingLod1() const noexcept { return grassRingBuckets_[4]; }

    const std::filesystem::path& AssetDir() const noexcept { return assetDir_; }
    bool                         HasCustomAtlas() const noexcept { return hasCustomAtlas_; }
    bool                         HasImpostorAtlas() const noexcept { return hasImpostorAtlas_; }
    bool                         HasOctahedralImpostor() const noexcept { return hasOctahedralImpostor_; }
    int                          ImpostorGridSize() const noexcept { return impostorGridSize_; }
    const std::array<glm::vec4, 4>&  ImpostorBounds() const noexcept { return impostorBounds_; }
    const std::array<glm::vec2, 32>& ImpostorHulls() const noexcept { return impostorHulls_; }
    const std::string&           LastStatusMessage() const noexcept { return statusMessage_; }

private:
    std::filesystem::path                                    assetDir_;
    std::array<FoliageMeshRange, kFoliageArchetypeCount>     ranges_{};
    std::array<FoliageMeshRange, kFoliageArchetypeCount>     rangesLod1_{};
    std::array<FoliageMeshRange, kFoliageArchetypeCount>     rangesLod2_{};
    FoliageMeshRange                                         coniferLod0_{};
    FoliageMeshRange                                         coniferLod1_{};
    FoliageMeshRange                                         coniferShadowProxy_{};
    FoliageMeshRange                                         broadShadowProxy_{};
    std::array<FoliageMeshRange, kGrassRingBucketCount>      grassRingBuckets_{};
    gpu::GpuBuffer                                           vbo_;
    gpu::GpuBuffer                                           ibo_;
    gpu::VertexArray                                         vao_;
    gpu::Texture2D                                           albedoAtlas_;
    gpu::Texture2D                                           impostorAtlas_;
    gpu::Texture2D                                           impostorNormalAtlas_;
    std::array<glm::vec4, 4>                                 impostorBounds_{};
    std::array<glm::vec2, 32>                                impostorHulls_{};
    int                                                      impostorGridSize_       = 8;
    bool                                                     hasCustomAtlas_         = false;
    bool                                                     hasImpostorAtlas_       = false;
    bool                                                     hasImpostorNormalAtlas_ = false;
    bool                                                     hasOctahedralImpostor_  = false;
    std::string                                              statusMessage_;
};

}  // namespace env::render

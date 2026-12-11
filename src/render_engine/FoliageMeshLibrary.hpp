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

    const FoliageMeshRange& Range(FoliageArchetype archetype) const noexcept {
        return ranges_[static_cast<std::size_t>(archetype)];
    }
    const FoliageMeshRange& RangeLod1(FoliageArchetype archetype) const noexcept {
        return rangesLod1_[static_cast<std::size_t>(archetype)];
    }

    const std::filesystem::path& AssetDir() const noexcept { return assetDir_; }
    bool                         HasCustomAtlas() const noexcept { return hasCustomAtlas_; }
    const std::string&           LastStatusMessage() const noexcept { return statusMessage_; }

private:
    std::filesystem::path                                    assetDir_;
    std::array<FoliageMeshRange, kFoliageArchetypeCount>     ranges_{};
    std::array<FoliageMeshRange, kFoliageArchetypeCount>     rangesLod1_{};
    gpu::GpuBuffer                                           vbo_;
    gpu::GpuBuffer                                           ibo_;
    gpu::VertexArray                                         vao_;
    gpu::Texture2D                                           albedoAtlas_;
    bool                                                     hasCustomAtlas_ = false;
    std::string                                              statusMessage_;
};

}  // namespace env::render

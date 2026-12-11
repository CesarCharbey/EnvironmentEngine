#pragma once
// =============================================================================
//  src/render_engine/TerrainMaterialLibrary.hpp                       [DEV 2]
//  Charge les 9 matériaux PBR de terrain (2048x2048 empaquetés dans
//  assets/terrain/packed/*.tga) dans un GL_TEXTURE_2D_ARRAY unique de 18 couches :
//    * couche 2*i     : RGB = Albédo (sRGB), A = Height (displacement)
//    * couche 2*i + 1 : RG  = Normale tangentielle OpenGL XY, B = Roughness, A = AO
//  Lié sur le slot réservé TEX_TerrainMaterialArray (30) via OpenGL 4.6 DSA.
//
//  RÈGLE : ne dépend jamais de src/world_engine/ (Dev 1).
// =============================================================================
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <glad/glad.h>

namespace env::render {

inline constexpr std::size_t kTerrainMaterialCount = 9;
inline constexpr std::size_t kTerrainArrayLayers   = kTerrainMaterialCount * 2;

inline constexpr std::array<std::string_view, kTerrainMaterialCount> kTerrainMaterialPrefixes = {
    "00_grass",
    "01_forest",
    "02_leaves",
    "03_mud",
    "04_sand",
    "05_rock_cliff",
    "06_rock_scree",
    "07_rocky_soil",
    "08_snow",
};

/// Chargeur CPU pur d'une image TGA non compressée (24 ou 32 bits) au format RGBA8 (top-to-bottom).
bool LoadUncompressedTgaRgba(const std::filesystem::path& path, int& outWidth, int& outHeight,
                             std::vector<std::uint8_t>& outRgba, std::string* outError = nullptr);

class TerrainMaterialLibrary {
public:
    ~TerrainMaterialLibrary() { Destroy(); }

    void Init(const std::filesystem::path& packedDir);
    bool Reload();
    void Destroy() noexcept;

    void SetMaxResolution(int maxRes) noexcept { maxResolution_ = maxRes > 256 ? maxRes : 256; }
    int  MaxResolution() const noexcept { return maxResolution_; }

    void Bind(GLuint texUnit) const;

    bool               IsLoaded() const noexcept { return hasLoadedTextures_; }
    GLuint             TextureId() const noexcept { return arrayTexId_; }
    int                Width() const noexcept { return width_; }
    int                Height() const noexcept { return height_; }
    int                LoadedMaterialCount() const noexcept { return loadedMaterials_; }
    const std::string& StatusMessage() const noexcept { return statusMessage_; }

private:
    void CreateFallbackArray();

    std::filesystem::path packedDir_;
    GLuint                arrayTexId_        = 0;
    int                   maxResolution_     = 1024;
    int                   width_             = 0;
    int                   height_            = 0;
    int                   loadedMaterials_   = 0;
    bool                  hasLoadedTextures_ = false;
    std::string           statusMessage_;
};

}  // namespace env::render

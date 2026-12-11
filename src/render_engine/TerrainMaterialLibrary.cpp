// =============================================================================
//  src/render_engine/TerrainMaterialLibrary.cpp                       [DEV 2]
//  Chargeur TGA 32-bit + GL_TEXTURE_2D_ARRAY OpenGL 4.6 DSA pour les matériaux
//  PBR du terrain (TEX_TerrainMaterialArray).
// =============================================================================
#include "render_engine/TerrainMaterialLibrary.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "core/gpu/Texture2D.hpp"

namespace env::render {
namespace {

bool ReadTgaHeader(std::ifstream& f, int& outW, int& outH, int& outBpp, int& outIdLen, bool& outTopOrigin) {
    std::uint8_t hdr[18]{};
    f.read(reinterpret_cast<char*>(hdr), 18);
    if (!f || hdr[2] != 2) return false;  // TrueColor non compressé uniquement

    outIdLen     = hdr[0];
    outW         = static_cast<int>(hdr[12]) | (static_cast<int>(hdr[13]) << 8);
    outH         = static_cast<int>(hdr[14]) | (static_cast<int>(hdr[15]) << 8);
    outBpp       = hdr[16];
    outTopOrigin = (hdr[17] & 0x20) != 0;
    return outW > 0 && outH > 0 && outW <= 4096 && outH <= 4096 && (outBpp == 24 || outBpp == 32);
}

}  // namespace

bool LoadUncompressedTgaRgba(const std::filesystem::path& path, int& outWidth, int& outHeight,
                             std::vector<std::uint8_t>& outRgba, std::string* outError) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (outError) *outError = "Fichier introuvable: " + path.string();
        return false;
    }

    int  w = 0, h = 0, bpp = 0, idLen = 0;
    bool topOrigin = false;
    if (!ReadTgaHeader(f, w, h, bpp, idLen, topOrigin)) {
        if (outError) *outError = "En-tete TGA non supporte (attendu RGB/RGBA 24/32 bits non compresse): " + path.string();
        return false;
    }

    if (idLen > 0) f.seekg(idLen, std::ios::cur);
    const std::size_t pxCount = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    const std::size_t pxBytes = static_cast<std::size_t>(bpp / 8);

    std::vector<std::uint8_t> raw(pxCount * pxBytes);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!f) {
        if (outError) *outError = "Lecture incomplete du fichier TGA: " + path.string();
        return false;
    }

    outWidth  = w;
    outHeight = h;
    outRgba.resize(pxCount * 4u);

    if (bpp == 32 && topOrigin) {
        // Chemin rapide pour nos textures packées (32-bit BGRA, origine haut-gauche)
        for (std::size_t i = 0; i < pxCount; ++i) {
            const std::size_t k = i * 4u;
            outRgba[k + 0]      = raw[k + 2];
            outRgba[k + 1]      = raw[k + 1];
            outRgba[k + 2]      = raw[k + 0];
            outRgba[k + 3]      = raw[k + 3];
        }
        return true;
    }

    for (int y = 0; y < h; ++y) {
        const int srcY = topOrigin ? y : (h - 1 - y);
        for (int x = 0; x < w; ++x) {
            const std::size_t si =
                (static_cast<std::size_t>(srcY) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)) * pxBytes;
            const std::size_t di =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)) * 4u;
            outRgba[di + 0] = raw[si + 2];
            outRgba[di + 1] = raw[si + 1];
            outRgba[di + 2] = raw[si + 0];
            outRgba[di + 3] = (bpp == 32) ? raw[si + 3] : 255u;
        }
    }
    return true;
}

void DownsampleRgbaToMax(std::vector<std::uint8_t>& rgba, int& w, int& h, int maxRes) {
    while ((w > maxRes || h > maxRes) && w >= 4 && h >= 4) {
        const int                 nw = std::max(1, w / 2);
        const int                 nh = std::max(1, h / 2);
        std::vector<std::uint8_t> dst(static_cast<std::size_t>(nw) * static_cast<std::size_t>(nh) * 4u);
        for (int y = 0; y < nh; ++y) {
            const std::size_t sy = static_cast<std::size_t>(y * 2);
            for (int x = 0; x < nw; ++x) {
                const std::size_t sx  = static_cast<std::size_t>(x * 2);
                const std::size_t p00 = (sy * static_cast<std::size_t>(w) + sx) * 4u;
                const std::size_t p10 = p00 + 4u;
                const std::size_t p01 = p00 + static_cast<std::size_t>(w) * 4u;
                const std::size_t p11 = p01 + 4u;
                const std::size_t di =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(nw) + static_cast<std::size_t>(x)) * 4u;
                for (std::size_t c = 0; c < 4u; ++c) {
                    const unsigned sum = static_cast<unsigned>(rgba[p00 + c]) + rgba[p10 + c] +
                                         rgba[p01 + c] + rgba[p11 + c] + 2u;
                    dst[di + c] = static_cast<std::uint8_t>(sum >> 2u);
                }
            }
        }
        rgba = std::move(dst);
        w    = nw;
        h    = nh;
    }
}

void TerrainMaterialLibrary::Init(const std::filesystem::path& packedDir) {
    packedDir_ = packedDir;
    Reload();
}

void TerrainMaterialLibrary::CreateFallbackArray() {
    Destroy();
    width_             = 4;
    height_            = 4;
    loadedMaterials_   = 0;
    hasLoadedTextures_ = false;

    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &arrayTexId_);
    glTextureStorage3D(arrayTexId_, 1, GL_RGBA8, width_, height_, static_cast<GLsizei>(kTerrainArrayLayers));
    glTextureParameteri(arrayTexId_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(arrayTexId_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(arrayTexId_, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(arrayTexId_, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glObjectLabel(GL_TEXTURE, arrayTexId_, -1, "gpass.terrainMaterialArrayFallback");

    std::vector<std::uint8_t> albedoLayer(16u * 4u);
    std::vector<std::uint8_t> nrmLayer(16u * 4u);
    for (std::size_t i = 0; i < 16; ++i) {
        albedoLayer[i * 4 + 0] = 200u;
        albedoLayer[i * 4 + 1] = 200u;
        albedoLayer[i * 4 + 2] = 200u;
        albedoLayer[i * 4 + 3] = 128u;

        nrmLayer[i * 4 + 0] = 128u;
        nrmLayer[i * 4 + 1] = 128u;
        nrmLayer[i * 4 + 2] = 215u;
        nrmLayer[i * 4 + 3] = 255u;
    }

    for (std::size_t m = 0; m < kTerrainMaterialCount; ++m) {
        glTextureSubImage3D(arrayTexId_, 0, 0, 0, static_cast<GLint>(m * 2), width_, height_, 1, GL_RGBA,
                            GL_UNSIGNED_BYTE, albedoLayer.data());
        glTextureSubImage3D(arrayTexId_, 0, 0, 0, static_cast<GLint>(m * 2 + 1), width_, height_, 1, GL_RGBA,
                            GL_UNSIGNED_BYTE, nrmLayer.data());
    }
    statusMessage_ = "Repli procedural (aucune texture dans assets/terrain/packed/)";
}

bool TerrainMaterialLibrary::Reload() {
    if (packedDir_.empty() || !std::filesystem::exists(packedDir_)) {
        CreateFallbackArray();
        return false;
    }

    // Vérifie la résolution cible à partir du premier matériau présent
    int                       rawBaseW = 0, rawBaseH = 0;
    std::vector<std::uint8_t> firstPixels;
    std::string               err;
    const auto                firstPath = packedDir_ / (std::string(kTerrainMaterialPrefixes[0]) + "_albedo_h.tga");
    if (!LoadUncompressedTgaRgba(firstPath, rawBaseW, rawBaseH, firstPixels, &err)) {
        CreateFallbackArray();
        statusMessage_ = "Repli (" + err + ")";
        return false;
    }

    Destroy();
    int baseW = rawBaseW, baseH = rawBaseH;
    DownsampleRgbaToMax(firstPixels, baseW, baseH, maxResolution_);
    width_             = baseW;
    height_            = baseH;
    loadedMaterials_   = 0;
    hasLoadedTextures_ = false;

    const GLsizei levels = gpu::MipLevelCount(width_, height_);
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &arrayTexId_);
    glTextureStorage3D(arrayTexId_, levels, GL_RGBA8, width_, height_, static_cast<GLsizei>(kTerrainArrayLayers));
    glTextureParameteri(arrayTexId_, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(arrayTexId_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(arrayTexId_, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(arrayTexId_, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTextureParameterf(arrayTexId_, GL_TEXTURE_MAX_ANISOTROPY, 4.0f);
    glObjectLabel(GL_TEXTURE, arrayTexId_, -1, "gpass.terrainMaterialArray");

    std::vector<std::uint8_t> pixels;
    for (std::size_t m = 0; m < kTerrainMaterialCount; ++m) {
        const std::string prefix(kTerrainMaterialPrefixes[m]);
        const auto        albedoPath = packedDir_ / (prefix + "_albedo_h.tga");
        const auto        nrmPath    = packedDir_ / (prefix + "_nrm_r_ao.tga");

        int w0 = 0, h0 = 0, w1 = 0, h1 = 0;
        if (m == 0) {
            w0     = width_;
            h0     = height_;
            pixels = std::move(firstPixels);
        } else {
            if (!LoadUncompressedTgaRgba(albedoPath, w0, h0, pixels) || w0 != rawBaseW || h0 != rawBaseH) {
                CreateFallbackArray();
                statusMessage_ = "Erreur taille/lecture sur " + albedoPath.filename().string();
                return false;
            }
            DownsampleRgbaToMax(pixels, w0, h0, maxResolution_);
        }
        glTextureSubImage3D(arrayTexId_, 0, 0, 0, static_cast<GLint>(m * 2), width_, height_, 1, GL_RGBA,
                            GL_UNSIGNED_BYTE, pixels.data());

        if (!LoadUncompressedTgaRgba(nrmPath, w1, h1, pixels) || w1 != rawBaseW || h1 != rawBaseH) {
            CreateFallbackArray();
            statusMessage_ = "Erreur taille/lecture sur " + nrmPath.filename().string();
            return false;
        }
        DownsampleRgbaToMax(pixels, w1, h1, maxResolution_);
        glTextureSubImage3D(arrayTexId_, 0, 0, 0, static_cast<GLint>(m * 2 + 1), width_, height_, 1, GL_RGBA,
                            GL_UNSIGNED_BYTE, pixels.data());
        ++loadedMaterials_;
    }

    glGenerateTextureMipmap(arrayTexId_);
    hasLoadedTextures_ = true;
    statusMessage_     = std::to_string(loadedMaterials_) + " materiaux PBR charges (" + std::to_string(width_) + "x" +
                     std::to_string(height_) + ", 18 couches)";
    return true;
}

void TerrainMaterialLibrary::Destroy() noexcept {
    if (arrayTexId_ != 0) {
        glDeleteTextures(1, &arrayTexId_);
        arrayTexId_ = 0;
    }
    width_             = 0;
    height_            = 0;
    loadedMaterials_   = 0;
    hasLoadedTextures_ = false;
}

void TerrainMaterialLibrary::Bind(GLuint texUnit) const {
    if (arrayTexId_ != 0) glBindTextureUnit(texUnit, arrayTexId_);
}

}  // namespace env::render

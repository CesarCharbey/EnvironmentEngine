#pragma once
// =============================================================================
//  src/world_engine/ChunkEdgeCulling.hpp                                [DEV 1]
//  Culling spatial des segments de rivière (MacroEdge) par chunk : grille de
//  hachage + test d'AABB étendue. Sert à ne parcourir dans le compute shader que
//  les segments qui peuvent influencer un chunk, et à détecter (hash) les chunks
//  dont les rivières ont réellement changé après une reconstruction du graphe.
// =============================================================================
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>

#include "world_engine/WorldGenParams.hpp"

namespace env::world {

class ChunkEdgeCuller {
public:
    /// Indexe les segments. L'influence d'un segment s'étend de max(w0, w1) (demi-largeur)
    /// + marge de vallée/berges + déplacement maximal des méandres (le shader décale la position
    /// d'évaluation de meanderStrength * perlin).
    void Build(const std::vector<MacroEdge>& edges, const WorldGenParams& p);

    /// Indices (croissants) des segments pouvant influencer `chunk` (halo de 1 texel inclus).
    void Query(glm::ivec2 chunk, std::vector<std::uint32_t>& outIndices) const;

    /// Indices (croissants) des segments pouvant influencer la boîte monde [mn, mx].
    void QueryBox(glm::vec2 mn, glm::vec2 mx, std::vector<std::uint32_t>& outIndices) const;

    /// Hash FNV-1a des segments sélectionnés (0 si la liste est vide) : stable d'une reconstruction à l'autre.
    std::uint64_t HashSelection(const std::vector<std::uint32_t>& indices) const;

    std::size_t EdgeCount() const noexcept { return edges_ ? edges_->size() : 0; }

private:
    struct Box {
        glm::vec2 mn{0.0f};
        glm::vec2 mx{0.0f};
    };

    static constexpr float kCellSize = 512.0f;

    static std::uint64_t CellKey(int cx, int cy) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(cx)) << 32) | static_cast<std::uint32_t>(cy);
    }

    const std::vector<MacroEdge>*                                 edges_ = nullptr;
    std::vector<Box>                                              boxes_;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> cells_;
    mutable std::vector<std::uint32_t>                            stamp_;
    mutable std::uint32_t                                         stampId_ = 0;
};

}  // namespace env::world

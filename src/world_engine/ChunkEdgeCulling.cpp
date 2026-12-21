// =============================================================================
//  src/world_engine/ChunkEdgeCulling.cpp                                [DEV 1]
// =============================================================================
#include "world_engine/ChunkEdgeCulling.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "contracts/WorldContracts.hpp"

namespace env::world {

void ChunkEdgeCuller::Build(const std::vector<MacroEdge>& edges, const WorldGenParams& p) {
    edges_ = &edges;
    boxes_.resize(edges.size());
    for (auto& kv : cells_) kv.second.clear();  // conserve les buckets alloués
    stamp_.assign(edges.size(), 0);
    stampId_ = 0;

    // Influence maximale hors demi-largeur propre au segment :
    //  - vallée : macroValleyW (<= 255 m) + bankFlat (>= 4.5 m) dans world_hydrology.glsl ;
    //  - méandres : |perlin| <= ~1 par axe -> déplacement <= 1.5 * min(meanderStrength, 32 m) ;
    //  - halo de normales : 1 texel (<= 4 m au LOD le plus grossier) + sécurité.
    const float safeMeander = std::min(p.meanderStrength, 40.0f);
    const float margin      = 296.0f + std::max(0.0f, p.bankWidth - 4.5f) + 1.5f * safeMeander + 8.0f;

    for (std::uint32_t i = 0; i < edges.size(); ++i) {
        const MacroEdge& e   = edges[i];
        // Pour un lac (w1 < 0), w0 est le rayon du lobe (+35 % pour bruit de rive) ; pour une rivière, max(w0, w1).
        const float      pad = (e.w1 < 0.0f ? e.w0 * 1.35f : std::max(e.w0, e.w1)) + margin;
        Box&             b   = boxes_[i];
        b.mn = glm::min(e.p0, e.p1) - glm::vec2(pad);
        b.mx = glm::max(e.p0, e.p1) + glm::vec2(pad);

        const int x0 = static_cast<int>(std::floor(b.mn.x / kCellSize));
        const int x1 = static_cast<int>(std::floor(b.mx.x / kCellSize));
        const int y0 = static_cast<int>(std::floor(b.mn.y / kCellSize));
        const int y1 = static_cast<int>(std::floor(b.mx.y / kCellSize));
        for (int cy = y0; cy <= y1; ++cy)
            for (int cx = x0; cx <= x1; ++cx) cells_[CellKey(cx, cy)].push_back(i);
    }
}

void ChunkEdgeCuller::Query(glm::ivec2 chunk, std::vector<std::uint32_t>& outIndices) const {
    const glm::vec2 mn = glm::vec2(chunk) * kChunkSizeMeters;
    const glm::vec2 mx = mn + glm::vec2(kChunkSizeMeters);
    QueryBox(mn, mx, outIndices);
}

void ChunkEdgeCuller::QueryBox(glm::vec2 mn, glm::vec2 mx, std::vector<std::uint32_t>& outIndices) const {
    outIndices.clear();
    if (!edges_ || edges_->empty()) return;

    if (++stampId_ == 0) {  // débordement du compteur : on repart de zéro
        std::fill(stamp_.begin(), stamp_.end(), 0u);
        stampId_ = 1;
    }

    const int x0 = static_cast<int>(std::floor(mn.x / kCellSize));
    const int x1 = static_cast<int>(std::floor(mx.x / kCellSize));
    const int y0 = static_cast<int>(std::floor(mn.y / kCellSize));
    const int y1 = static_cast<int>(std::floor(mx.y / kCellSize));
    for (int cy = y0; cy <= y1; ++cy) {
        for (int cx = x0; cx <= x1; ++cx) {
            const auto it = cells_.find(CellKey(cx, cy));
            if (it == cells_.end()) continue;
            for (const std::uint32_t idx : it->second) {
                if (stamp_[idx] == stampId_) continue;
                stamp_[idx] = stampId_;
                const Box& b = boxes_[idx];
                if (b.mx.x < mn.x || b.mn.x > mx.x || b.mx.y < mn.y || b.mn.y > mx.y) continue;
                outIndices.push_back(idx);
            }
        }
    }
    std::sort(outIndices.begin(), outIndices.end());
}

std::uint64_t ChunkEdgeCuller::HashSelection(const std::vector<std::uint32_t>& indices) const {
    if (indices.empty() || !edges_) return 0;
    std::uint64_t h = 1469598103934665603ull;
    for (const std::uint32_t idx : indices) {
        const MacroEdge& e     = (*edges_)[idx];
        const float      v[12] = {e.p0.x, e.p0.y, e.p1.x,   e.p1.y,   e.h0,      e.h1,
                                  e.w0,   e.w1,   e.tunnel0, e.tunnel1, e.vaultH0, e.vaultH1};
        std::uint32_t    bits[12];
        std::memcpy(bits, v, sizeof(v));
        for (const std::uint32_t b : bits) {
            h ^= b;
            h *= 1099511628211ull;
        }
    }
    return h == 0 ? 1 : h;
}

}  // namespace env::world

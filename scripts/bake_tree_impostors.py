#!/usr/bin/env python3
"""
Hemi-Octahedral Tree Impostor Baker + Tight Atlas Cropping + Tight 8-Vertex Cutout Hulls.
Reads assets/foliage/foliage_atlas.tga (no /tmp/ph_tex/ dependency).

Outputs:
  * assets/foliage/tree_impostor.tga        (1024x1024 sRGB albedo + alpha, 2x2 quadrants of 8x8 views)
  * assets/foliage/tree_impostor_normal.tga (1024x1024 linear local 3D normal + crown AO)
  * assets/foliage/tree_impostor_meta.txt   (grid size + per-species halfW halfH centerY + 8 hull UVs)
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pack_foliage_hd import (  # noqa: E402
    build_broadleaf_hd,
    build_conifer_hd,
)
from fetch_polyhaven_assets import (  # noqa: E402
    dilate_rgb,
    normalize_parts,
    read_tga_rgba_topdown,
    write_tga_bgra,
)

REPO_ROOT = SCRIPT_DIR.parent
OUT_DIR = REPO_ROOT / "assets" / "foliage"
PREVIEW_PATH = pathlib.Path(
    "/home/thomas/.gemini/antigravity/brain/0a5c6ee3-75b4-4d11-9a20-3925003eaf6d/scratch/impostor_preview.png"
)

GRID_SIZE = 8          # 8x8 = 64 views (even -> avoids zenith singularity)
CELL_SIZE = 128        # 128x128 px per view -> 1024x1024 per species -> 2048x2048 total
PAD_PX = 3.5           # inner padding (maps [0,1] -> pixel centers [3.5, 123.5], OpenGL UV [4/128, 124/128])
SPAN_PX = 120.0        # symmetric around 63.5

# Species match exact heights, meshes & shader scales rendered by gbuffer_foliage.vert
SPECIES = [
    ("conifer", 18.0, (1.00, 1.00, 1.00), 11,  (1.00, 1.00, 1.00)),
    ("broad",   15.0, (1.00, 1.00, 1.00), 101, (1.00, 1.00, 1.00)),
    ("jungle",  17.4, (1.00, 1.00, 1.00), 101, (1.16, 1.16, 1.16)),
    ("swamp",   13.8, (1.00, 1.00, 1.00), 101, (1.15, 0.92, 1.15)),
]


def scale_parts(parts, scale_xyz: tuple[float, float, float]):
    sx, sy, sz = scale_xyz
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6 and abs(sz - 1.0) < 1e-6:
        return parts
    s_vec = np.array([sx, sy, sz], dtype=np.float32)
    inv_s = np.array([1.0 / sx, 1.0 / sy, 1.0 / sz], dtype=np.float32)
    out = []
    for mname, pos, nrm, uv, idx in parts:
        p_s = (pos * s_vec[None, :]).astype(np.float32)
        n_s = (nrm * inv_s[None, :]).astype(np.float32)
        n_len = np.maximum(np.linalg.norm(n_s, axis=1, keepdims=True), 1e-6)
        n_s /= n_len
        out.append((mname, p_s, n_s, uv, idx))
    return out


def hemi_oct_decode(oct_u: float, oct_v: float) -> np.ndarray:
    """Exact match to GLSL HemiOctEncode / HemiOctDecode."""
    ox = oct_u * 2.0 - 1.0
    oy = oct_v * 2.0 - 1.0
    dx = 0.5 * (ox + oy)
    dz = 0.5 * (ox - oy)
    dy = 1.0 - abs(dx) - abs(dz)
    d = np.array([dx, max(dy, 0.0), dz], dtype=np.float32)
    ln = float(np.linalg.norm(d))
    return d / ln if ln > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def camera_basis(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-handed basis facing camera along d (matches GLSL billboard frame)."""
    up_ref = (
        np.array([0.0, 0.0, -1.0], dtype=np.float32)
        if abs(float(d[1])) > 0.995
        else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    cam_right = np.cross(up_ref, d)
    cam_right /= max(float(np.linalg.norm(cam_right)), 1e-6)
    cam_up = np.cross(d, cam_right)
    return cam_right, cam_up, d


def convex_hull_2d(pts: np.ndarray) -> list[tuple[float, float]]:
    """Andrew's monotone chain -> CCW convex hull."""
    uniq = sorted({(float(p[0]), float(p[1])) for p in pts})
    if len(uniq) <= 2:
        return uniq

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in uniq:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(uniq):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * abs(s)


def line_intersect(p1, d1, p2, d2) -> tuple[float, float] | None:
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-8:
        return None
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    t = (dx * d2[1] - dy * d2[0]) / det
    return (p1[0] + t * d1[0], p1[1] + t * d1[1])


def reduce_hull_enclosing(hull: list[tuple[float, float]], target_n: int = 8) -> list[tuple[float, float]]:
    """
    Iteratively remove one edge by intersecting its two adjacent edges so the reduced
    polygon remains strictly enclosing (minimal added area per step) until len <= target_n.
    """
    poly = list(hull)
    while len(poly) > target_n:
        n = len(poly)
        best_area_add = float("inf")
        best_candidate = None
        for i in range(n):
            # Remove edge (poly[i] -> poly[i+1]) by extending previous and next edges.
            p_prev = poly[(i - 1) % n]
            p_cur = poly[i]
            p_nxt = poly[(i + 1) % n]
            p_nxt2 = poly[(i + 2) % n]
            d_prev = (p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
            d_next = (p_nxt[0] - p_nxt2[0], p_nxt[1] - p_nxt2[1])
            inter = line_intersect(p_prev, d_prev, p_nxt2, d_next)
            if inter is None:
                continue
            # Outward triangle check: added triangle area (p_cur, inter, p_nxt).
            c_val = (p_nxt[0] - p_cur[0]) * (inter[1] - p_cur[1]) - (p_nxt[1] - p_cur[1]) * (inter[0] - p_cur[0])
            if c_val > 0.0:  # CCW hull: extended intersection must lie on the outer (right) side of edge p_cur->p_nxt
                continue
            # Avoid wild spikes far outside [0, 1]^2
            if inter[0] < -0.25 or inter[0] > 1.25 or inter[1] < -0.25 or inter[1] > 1.25:
                continue
            added = 0.5 * abs(c_val)
            if added < best_area_add:
                best_area_add = added
                best_candidate = (i, inter)
        if best_candidate is None:
            # Fallback: drop vertex with smallest interior triangle if parallel/spike guard triggered
            min_loss = float("inf")
            drop_i = 0
            for i in range(n):
                a, b, c = poly[(i - 1) % n], poly[i], poly[(i + 1) % n]
                loss = 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                if loss < min_loss:
                    min_loss = loss
                    drop_i = i
            poly.pop(drop_i)
        else:
            i, inter = best_candidate
            inter_c = (max(0.0, min(1.0, inter[0])), max(0.0, min(1.0, inter[1])))
            # Replace poly[i] and poly[(i+1)%n] with inter_c
            if i < n - 1:
                poly[i] = inter_c
                poly.pop(i + 1)
            else:
                poly[0] = inter_c
                poly.pop(n - 1)
    # Clamp strictly to [0, 1]^2 and pad to target_n if fewer vertices
    poly = [(max(0.0, min(1.0, x)), max(0.0, min(1.0, y))) for x, y in poly]
    while len(poly) < target_n:
        poly.append(poly[-1])
    return poly


def dilate_mask(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    out = mask.copy()
    for _ in range(radius):
        cur = out.copy()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            cur |= np.roll(np.roll(out, dy, axis=0), dx, axis=1)
        out = cur
    return out


def compute_tight_hull(union_mask: np.ndarray) -> list[tuple[float, float]]:
    """Compute tight enclosing <=8-vertex CCW convex hull in cell UV [0,1]^2."""
    padded = dilate_mask(union_mask, radius=3)
    ys, xs = np.nonzero(padded)
    if len(xs) == 0:
        return [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    # Map pixel centers back to normalized cell UV [0, 1] matching baker PAD_PX / SPAN_PX
    # Include the 4 corners of each opaque pixel (dx, dy in {-0.5, +0.5}) for guaranteed containment
    corners = []
    for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
        cu = np.clip((xs + dx - PAD_PX) / SPAN_PX, 0.0, 1.0)
        cv = np.clip((ys + dy - PAD_PX) / SPAN_PX, 0.0, 1.0)
        corners.append(np.column_stack([cu, cv]))
    pts = np.vstack(corners)
    hull = convex_hull_2d(pts)
    return reduce_hull_enclosing(hull, target_n=8)


def dilate_normal_ao(nrm_ao: np.ndarray, mask: np.ndarray, iters: int = 10) -> np.ndarray:
    """Dilate RGB normal + A AO into transparent margins to prevent black/zero filtering edges."""
    out = nrm_ao.copy()
    valid = mask.copy()
    if valid.all() or not valid.any():
        return out
    for _ in range(iters):
        if valid.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sr = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += sr * sv[:, :, None]
            cnt += sv
        fill = (~valid) & (cnt > 0.0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    return out


def bake_species_quadrant(
    parts,
    tint: tuple[float, float, float],
    atlas_topdown: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], list[tuple[float, float]], float]:
    """
    Returns (albedo_quad_bu, normal_quad_bu, (halfW, halfH, centerY), hull_uvs, overdraw_saving_pct).
    All returned arrays are bottom-up (row 0 = v = 0).
    """
    ah, aw, _ = atlas_topdown.shape
    all_p = np.vstack([p[1] for p in parts])
    y_min = float(np.min(all_p[:, 1]))
    y_max = float(np.max(all_p[:, 1]))
    center_y = 0.5 * (y_min + y_max)
    center = np.array([0.0, center_y, 0.0], dtype=np.float32)

    # Precompute all 64 camera bases & tight bounding box (Tight Atlas Cropping)
    bases = []
    max_u = 0.0
    max_v = 0.0
    rel_all = all_p - center[None, :]
    for cy in range(GRID_SIZE):
        for cx in range(GRID_SIZE):
            d = hemi_oct_decode(cx / (GRID_SIZE - 1), cy / (GRID_SIZE - 1))
            r, u, f = camera_basis(d)
            bases.append((cx, cy, r, u, f))
            pu = rel_all @ r
            pv = rel_all @ u
            max_u = max(max_u, float(np.max(np.abs(pu))))
            max_v = max(max_v, float(np.max(np.abs(pv))))

    half_w = max_u * 1.03
    half_h = max_v * 1.03

    # Flatten triangles once for fast rasterization
    tint_arr = np.array(tint, dtype=np.float32)
    flat_pos = []
    flat_nrm = []
    flat_uv = []
    flat_is_leaf = []
    flat_idx = []
    v_off = 0
    for mname, pos, nrm, uv, idx in parts:
        is_leaf = "leaf" in mname
        flat_pos.append(pos - center[None, :])
        flat_nrm.append(nrm)
        flat_uv.append(uv)
        flat_is_leaf.append(np.full(len(idx), is_leaf, dtype=bool))
        flat_idx.append(idx + v_off)
        v_off += len(pos)

    verts_rel = np.vstack(flat_pos)
    verts_y = verts_rel[:, 1] + center_y  # height in [0, 10.4]
    verts_rad = np.sqrt((verts_rel[:, 0]) ** 2 + (verts_rel[:, 2]) ** 2)
    max_rad = max(float(np.max(verts_rad)), 0.5)
    verts_nrm = np.vstack(flat_nrm)
    verts_uv = np.vstack(flat_uv)
    tri_idx = np.vstack(flat_idx)
    tri_leaf = np.concatenate(flat_is_leaf)

    # Calibrated volumetric radial + height canopy AO (matches FoliageMeshLibrary.cpp)
    fy_v = np.clip((verts_y - y_min) / max(y_max - y_min, 0.5), 0.0, 1.0)
    fr_v = np.clip(verts_rad / max_rad, 0.0, 1.0)
    verts_ao = np.clip(0.32 + 0.36 * fy_v + 0.34 * fr_v, 0.30, 0.96)

    quad_sz = GRID_SIZE * CELL_SIZE
    alb_quad = np.zeros((quad_sz, quad_sz, 4), dtype=np.uint8)
    nrm_quad = np.zeros((quad_sz, quad_sz, 4), dtype=np.uint8)
    union_mask = np.zeros((CELL_SIZE, CELL_SIZE), dtype=bool)

    inv_hw = 1.0 / max(half_w, 1e-4)
    inv_hh = 1.0 / max(half_h, 1e-4)

    for cx, cy, cam_r, cam_u, cam_d in bases:
        px_all = PAD_PX + ((verts_rel @ cam_r) * inv_hw * 0.5 + 0.5) * SPAN_PX
        py_all = PAD_PX + ((verts_rel @ cam_u) * inv_hh * 0.5 + 0.5) * SPAN_PX
        pz_all = verts_rel @ cam_d

        alb_cell = np.zeros((CELL_SIZE, CELL_SIZE, 4), dtype=np.float32)
        nrm_cell = np.zeros((CELL_SIZE, CELL_SIZE, 4), dtype=np.float32)
        nrm_cell[:, :, 0] = 128.0
        nrm_cell[:, :, 1] = 255.0
        nrm_cell[:, :, 2] = 128.0
        nrm_cell[:, :, 3] = 220.0
        zbuf = np.full((CELL_SIZE, CELL_SIZE), -1e9, dtype=np.float32)

        for ti in range(len(tri_idx)):
            i0, i1, i2 = int(tri_idx[ti, 0]), int(tri_idx[ti, 1]), int(tri_idx[ti, 2])
            x0, y0, z0 = float(px_all[i0]), float(py_all[i0]), float(pz_all[i0])
            x1, y1, z1 = float(px_all[i1]), float(py_all[i1]), float(pz_all[i1])
            x2, y2, z2 = float(px_all[i2]), float(py_all[i2]), float(pz_all[i2])

            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-4:
                continue

            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(CELL_SIZE - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(CELL_SIZE - 1, int(math.ceil(max(y0, y1, y2))))
            if minx > maxx or miny > maxy:
                continue

            inv_d = 1.0 / denom
            xs = np.arange(minx, maxx + 1, dtype=np.float32)
            ys = np.arange(miny, maxy + 1, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
            w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not inside.any():
                continue

            z = w0 * z0 + w1 * z1 + w2 * z2
            hit = inside & (z > zbuf[miny : maxy + 1, minx : maxx + 1])
            if not hit.any():
                continue

            w0h = w0[hit]
            w1h = w1[hit]
            w2h = w2[hit]
            u = w0h * verts_uv[i0, 0] + w1h * verts_uv[i1, 0] + w2h * verts_uv[i2, 0]
            v = w0h * verts_uv[i0, 1] + w1h * verts_uv[i1, 1] + w2h * verts_uv[i2, 1]
            tx = np.clip((u * (aw - 1)).astype(np.int32), 0, aw - 1)
            ty = np.clip(((1.0 - v) * (ah - 1)).astype(np.int32), 0, ah - 1)
            tex = atlas_topdown[ty, tx].astype(np.float32)
            opaque = tex[:, 3] >= 110.0
            if not opaque.any():
                continue

            ys_h, xs_h = np.nonzero(hit)
            ys_h = ys_h[opaque] + miny
            xs_h = xs_h[opaque] + minx
            zh = z[hit][opaque]
            w0o = w0h[opaque]
            w1o = w1h[opaque]
            w2o = w2h[opaque]

            # Calibrated internal depth occlusion (matches shadowed multi-layer 3D foliage without darkening shift)
            z_norm = np.clip((zh / max(max(half_w, half_h), 1.0)) * 0.5 + 0.5, 0.0, 1.0)
            depth_shade = 0.92 + 0.08 * z_norm
            col = tex[opaque, :3] * depth_shade[:, None]
            if tri_leaf[ti]:
                col = np.clip(col * tint_arr[None, :], 0.0, 255.0)
            else:
                col = np.clip(col, 0.0, 255.0)

            # Interpolated tree-local 3D normal (keep outward spherical normal upward; never flip downward)
            nloc = (
                w0o[:, None] * verts_nrm[i0][None, :]
                + w1o[:, None] * verts_nrm[i1][None, :]
                + w2o[:, None] * verts_nrm[i2][None, :]
            )
            nlen = np.maximum(np.linalg.norm(nloc, axis=1, keepdims=True), 1e-6)
            nloc /= nlen
            if tri_leaf[ti]:
                nloc[:, 1] = np.maximum(nloc[:, 1], 0.15)
                nloc /= np.maximum(np.linalg.norm(nloc, axis=1, keepdims=True), 1e-6)
            ao = np.clip(
                w0o * verts_ao[i0] + w1o * verts_ao[i1] + w2o * verts_ao[i2],
                0.34,
                0.96,
            )

            zbuf[ys_h, xs_h] = zh
            alb_cell[ys_h, xs_h, :3] = col
            alb_cell[ys_h, xs_h, 3] = 255.0
            nrm_cell[ys_h, xs_h, :3] = np.clip((nloc * 0.5 + 0.5) * 255.0, 0.0, 255.0)
            nrm_cell[ys_h, xs_h, 3] = np.clip(ao * 255.0, 0.0, 255.0)

        opaque_cell = alb_cell[:, :, 3] > 128.0
        union_mask |= opaque_cell

        alb_rgb_d = dilate_rgb(alb_cell[:, :, :3], opaque_cell, iters=12)
        nrm_ao_d = dilate_normal_ao(nrm_cell, opaque_cell, iters=12)

        y0q, y1q = cy * CELL_SIZE, (cy + 1) * CELL_SIZE
        x0q, x1q = cx * CELL_SIZE, (cx + 1) * CELL_SIZE
        alb_quad[y0q:y1q, x0q:x1q, :3] = np.clip(alb_rgb_d, 0.0, 255.0).astype(np.uint8)
        alb_quad[y0q:y1q, x0q:x1q, 3] = np.clip(alb_cell[:, :, 3], 0.0, 255.0).astype(np.uint8)
        nrm_quad[y0q:y1q, x0q:x1q] = np.clip(nrm_ao_d, 0.0, 255.0).astype(np.uint8)

    hull = compute_tight_hull(union_mask)
    hull_area = polygon_area(hull)
    saving_pct = max(0.0, (1.0 - hull_area) * 100.0)
    return alb_quad, nrm_quad, (half_w, half_h, center_y), hull, saving_pct


def save_preview(alb_bu: np.ndarray, nrm_bu: np.ndarray, hulls: list[list[tuple[float, float]]]) -> None:
    """Create visual verification sheet (checkerboard albedo + hulls + normal atlas)."""
    PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Show 4x1 strip of view (cx=2, cy=1) + hull overlay, plus full 1024x1024 thumbnails
    strip_w = 256 * 4
    strip_h = 256 * 2
    canvas = Image.new("RGB", (strip_w, strip_h), (28, 32, 38))
    draw = ImageDraw.Draw(canvas)

    # Top row: single representative side view (cx=0, cy=1) zoomed to 256x256 with tight 8-vertex hull overlaid
    for vi, (mode, _, _, _, _) in enumerate(SPECIES):
        qx = (vi & 1) * (GRID_SIZE * CELL_SIZE)
        qy = (vi >> 1) * (GRID_SIZE * CELL_SIZE)
        cx, cy = 2, 1
        cell_a = alb_bu[qy + cy * CELL_SIZE : qy + (cy + 1) * CELL_SIZE, qx + cx * CELL_SIZE : qx + (cx + 1) * CELL_SIZE]
        cell_a_td = cell_a[::-1]
        # Checkerboard
        yy, xx = np.mgrid[0:CELL_SIZE, 0:CELL_SIZE]
        chk = (((xx // 8) + (yy // 8)) & 1).astype(np.float32)
        bg = np.where(chk[:, :, None] > 0.5, 190.0, 145.0)
        alpha = cell_a_td[:, :, 3:4].astype(np.float32) / 255.0
        comp = (cell_a_td[:, :, :3].astype(np.float32) * alpha + bg * (1.0 - alpha)).astype(np.uint8)
        im = Image.fromarray(comp, mode="RGB").resize((256, 256), Image.Resampling.NEAREST)
        ox = vi * 256
        canvas.paste(im, (ox, 0))
        # Overlay 8-vertex hull (bottom-up UV -> top-down preview pixels)
        poly_pts = []
        for u, v in hulls[vi]:
            px = ox + ((PAD_PX + u * SPAN_PX + 0.5) / CELL_SIZE) * 256.0
            py = (1.0 - (PAD_PX + v * SPAN_PX + 0.5) / CELL_SIZE) * 256.0
            poly_pts.append((px, py))
        draw.polygon(poly_pts, outline=(255, 60, 60), width=2)
        for px, py in poly_pts:
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 220, 40))
        draw.text((ox + 8, 6), f"{vi}: {mode} (hull=8v)", fill=(255, 255, 255))

    # Bottom-left 512x256: albedo atlas downscaled, Bottom-right 512x256: normal atlas downscaled
    alb_td = alb_bu[::-1]
    nrm_td = nrm_bu[::-1]
    alb_rgb = alb_td[:, :, :3].astype(np.float32)
    alb_a = alb_td[:, :, 3:4].astype(np.float32) / 255.0
    alb_comp = (alb_rgb * alb_a + np.array([32.0, 40.0, 52.0]) * (1.0 - alb_a)).astype(np.uint8)
    canvas.paste(Image.fromarray(alb_comp, mode="RGB").resize((256, 256), Image.Resampling.BILINEAR), (0, 256))
    canvas.paste(Image.fromarray(nrm_td[:, :, :3], mode="RGB").resize((256, 256), Image.Resampling.BILINEAR), (256, 256))

    # Also show 4 different angles of broad tree (vi=1) on bottom-right
    qx, qy = GRID_SIZE * CELL_SIZE, 0
    for idx_v, (cx, cy) in enumerate([(0, 0), (3, 1), (5, 3), (7, 0)]):
        cell_a = alb_bu[qy + cy * CELL_SIZE : qy + (cy + 1) * CELL_SIZE, qx + cx * CELL_SIZE : qx + (cx + 1) * CELL_SIZE][::-1]
        alpha = cell_a[:, :, 3:4].astype(np.float32) / 255.0
        comp = (cell_a[:, :, :3].astype(np.float32) * alpha + 170.0 * (1.0 - alpha)).astype(np.uint8)
        im = Image.fromarray(comp, mode="RGB").resize((128, 128), Image.Resampling.NEAREST)
        canvas.paste(im, (512 + idx_v * 128, 256))
        draw.text((512 + idx_v * 128 + 4, 260), f"({cx},{cy})", fill=(20, 20, 20))
        cell_n = nrm_bu[qy + cy * CELL_SIZE : qy + (cy + 1) * CELL_SIZE, qx + cx * CELL_SIZE : qx + (cx + 1) * CELL_SIZE][::-1]
        canvas.paste(Image.fromarray(cell_n[:, :, :3], mode="RGB").resize((128, 128), Image.Resampling.NEAREST), (512 + idx_v * 128, 384))

    draw.text((8, 262), "Albedo 1024", fill=(255, 255, 255))
    draw.text((264, 262), "Normal 1024", fill=(255, 255, 255))
    canvas.save(PREVIEW_PATH)
    print(f"[OK] preview -> {PREVIEW_PATH}")


def main() -> int:
    t0 = time.perf_counter()
    atlas_td = read_tga_rgba_topdown(OUT_DIR / "foliage_atlas.tga")

    quad_sz = GRID_SIZE * CELL_SIZE
    full_sz = quad_sz * 2
    alb_full_bu = np.zeros((full_sz, full_sz, 4), dtype=np.uint8)
    nrm_full_bu = np.zeros((full_sz, full_sz, 4), dtype=np.uint8)
    meta_lines = [str(GRID_SIZE)]
    hulls_all: list[list[tuple[float, float]]] = []

    conifer_base = normalize_parts(build_conifer_hd(lod=0, seed=11), target_height=18.0, center_xz=False)
    broad_base = normalize_parts(
        build_broadleaf_hd(lod=0, variant_mode="broad", seed=101),
        target_height=15.0,
        center_xz=False,
    )

    for vi, (mode, height, tint, seed, scale_xyz) in enumerate(SPECIES):
        ts = time.perf_counter()
        base_parts = conifer_base if mode == "conifer" else broad_base
        parts = scale_parts(base_parts, scale_xyz)
        alb_q, nrm_q, (hw, hh, cy), hull, saving_pct = bake_species_quadrant(parts, tint, atlas_td)
        qx = (vi & 1) * quad_sz
        qy = (vi >> 1) * quad_sz
        alb_full_bu[qy : qy + quad_sz, qx : qx + quad_sz] = alb_q
        nrm_full_bu[qy : qy + quad_sz, qx : qx + quad_sz] = nrm_q
        hulls_all.append(hull)

        coords = " ".join(f"{u:.5f} {v:.5f}" for u, v in hull)
        meta_lines.append(f"{hw:.4f} {hh:.4f} {cy:.4f} {coords}")
        print(
            f"  variant {vi} ({mode:7s}): halfW={hw:.2f}m halfH={hh:.2f}m centerY={cy:.2f}m "
            f"| hull_area={(100.0 - saving_pct):.1f}% | overdraw saved={saving_pct:.1f}% "
            f"| {time.perf_counter() - ts:.2f}s"
        )

    # Flip bottom-up -> top-down once for TGA (0x20 flag => OpenGL receives bottom-up row 0 = v 0)
    write_tga_bgra(OUT_DIR / "tree_impostor.tga", alb_full_bu[::-1])
    write_tga_bgra(OUT_DIR / "tree_impostor_normal.tga", nrm_full_bu[::-1])
    (OUT_DIR / "tree_impostor_meta.txt").write_text("\n".join(meta_lines) + "\n")

    save_preview(alb_full_bu, nrm_full_bu, hulls_all)
    print(f"[OK] Baked {full_sz}x{full_sz} hemi-octahedral impostors in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

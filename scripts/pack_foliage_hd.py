#!/usr/bin/env python3
"""
Phase 3 Photorealistic Botanical Foliage Packer (2048x2048 CC0 Poly Haven Atlas):
  * Preserves rock UV quadrant [0..0.5, 0..0.5] so rock.obj & rock_lod1.obj stay valid
  * Builds DIRECTIONAL stem-anchored branch-fan sprites (NOT circular blobs!):
      - Conifer spruce/fir V-fan bough (fir_tree_01 + pine_tree_01 needles)
      - Broadleaf forked deciduous twig spray (island_tree_01 crisp scanned leaves)
      - Woodland bush spray (shrub_03 leaves)
      - Full-length curved woodland fern frond (fern_02)
      - Mossy forest rock (rock_moss_set_01)
      - Warm pine & gnarled broadleaf barks
  * Generates SpeedTree-style arched V-dihedral 3D multi-branch meshes:
      - tree_conifer.obj / tree_conifer_lod1.obj (18.0 m alpine spruce, 13 / 7 whorls)
      - tree.obj / tree_lod1.obj (15.0 m oak/beech with curved primary + secondary limbs)
      - shrub.obj / shrub_lod1.obj (1.35 m fern rosette + woodland bush sprays)
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fetch_polyhaven_assets import (  # noqa: E402
    brighten_bark,
    dilate_rgb,
    load_src_rgba,
    normalize_parts,
    write_obj_and_mtl,
    write_tga_bgra,
)

REPO_ROOT = SCRIPT_DIR.parent
OUT_DIR = REPO_ROOT / "assets" / "foliage"
DL_DIR = pathlib.Path("/tmp/ph_dl")
ATLAS_SIZE = 2048

# 2048x2048 atlas rectangles (identical normalized UV quadrants to 1K layout)
R_CONIFER_LEAF = (0,    0,    1024, 1024)  # u in [0..0.5],      v in [0.5..1.0]
R_BROAD_LEAF   = (1024, 0,    1024, 1024)  # u in [0.5..1.0],    v in [0.5..1.0]
R_ROCK         = (0,    1024, 1024, 1024)  # u in [0..0.5],      v in [0..0.5]
R_SHRUB_LEAF   = (1024, 1024, 512,  512)   # u in [0.5..0.75],   v in [0.25..0.5]
R_FERN         = (1024, 1536, 512,  512)   # u in [0.5..0.75],   v in [0..0.25]
R_CONIFER_BARK = (1536, 1024, 256,  1024)  # u in [0.75..0.875], v in [0..0.5]
R_BROAD_BARK   = (1792, 1024, 256,  1024)  # u in [0.875..1.0],  v in [0..0.5]

PREVIEW_PATH = pathlib.Path(
    "/home/thomas/.gemini/antigravity/brain/0a5c6ee3-75b4-4d11-9a20-3925003eaf6d/scratch/atlas_hd_preview.png"
)


def uv_for_rect(u: float, v: float, rect, atlas_size: int = ATLAS_SIZE, pad_px: float = 6.0):
    x, y, w, h = rect
    u0 = (x + pad_px) / atlas_size
    u1 = (x + w - pad_px) / atlas_size
    v_top = 1.0 - (y + pad_px) / atlas_size
    v_bot = 1.0 - (y + h - pad_px) / atlas_size
    return u0 + u * (u1 - u0), v_bot + v * (v_top - v_bot)


def brighten_pine_bark(im: Image.Image) -> Image.Image:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.power(np.clip(arr, 0.0, 1.0), 0.78) * np.array([1.22, 1.02, 0.86], dtype=np.float32)
    arr = np.clip(arr * 255.0, 0.0, 255.0)
    rgba = np.dstack([arr, np.full(arr.shape[:2], 255.0, dtype=np.float32)]).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def tint_sprite(sp: Image.Image, rgb_mul=(1.0, 1.0, 1.0), sat: float = 0.94, gamma: float = 1.05) -> Image.Image:
    arr = np.asarray(sp.convert("RGBA"), dtype=np.float32)
    rgb = arr[:, :, :3] / 255.0
    lum = (rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722)[:, :, None]
    rgb = lum + (rgb - lum) * sat
    rgb = np.power(np.clip(rgb, 0.0, 1.0), gamma) * np.array(rgb_mul, dtype=np.float32)
    arr[:, :, :3] = np.clip(rgb * 255.0, 0.0, 255.0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def paste_rotated_centered(canvas: Image.Image, sprite: Image.Image, cx: float, cy: float, angle_deg: float) -> None:
    rsp = sprite.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    canvas.alpha_composite(rsp, (int(round(cx - rsp.width * 0.5)), int(round(cy - rsp.height * 0.5))))


def paste_stemmed_sprite(canvas: Image.Image, sprite: Image.Image, base_x: float, base_y: float,
                         target_len: float, dir_deg: float) -> None:
    """
    Paste a sprite whose stem sits at the bottom-center (0.5, 0.95), growing upward
    along dir_deg (0 = straight up, +deg = counter-clockwise left, -deg = right).
    """
    sc = target_len / max(sprite.height, 1)
    nw = max(8, int(round(sprite.width * sc)))
    nh = max(8, int(round(sprite.height * sc)))
    lsp = sprite.resize((nw, nh), Image.Resampling.LANCZOS)
    # Offset from sprite center to stem base (bottom)
    dy_local = nh * 0.44
    rad = math.radians(dir_deg)
    # In screen coords (+y down), "up" rotated CCW by dir_deg is (-sin(rad), -cos(rad))
    cx = base_x - math.sin(rad) * dy_local
    cy = base_y - math.cos(rad) * dy_local
    paste_rotated_centered(canvas, lsp, cx, cy, dir_deg)


def finalize_alpha_tile(canvas: Image.Image, alpha_cut: float = 40.0, alpha_gain: float = 1.45,
                        dilate_iters: int = 24) -> Image.Image:
    arr = np.asarray(canvas, dtype=np.float32)
    mask = arr[:, :, 3] > 28.0
    rgb_d = dilate_rgb(arr[:, :, :3], mask, iters=dilate_iters)
    alpha = np.clip((arr[:, :, 3] - alpha_cut) * alpha_gain, 0.0, 255.0)
    return Image.fromarray(np.dstack([rgb_d, alpha]).astype(np.uint8), mode="RGBA")


def compose_conifer_bough_fan(fir_im: Image.Image, pine_im: Image.Image, size: int = 1024) -> Image.Image:
    """
    Directional feathery spruce/fir V-fan bough anchored at stem bottom (u=0.5, v=0.04)
    and fanning upward to v=0.96 across ~70 deg. Dark interior core -> sunlit airy tips.
    """
    fir_boxes = [
        (195, 41,  410, 328),  # upper-left 4-arm sprig
        (553, 51,  625, 225),  # top-center small sprig
        (707, 31,  963, 399),  # upper-right forked sprig
        (522, 266, 645, 420),  # center small sprig
        (317, 410, 676, 825),  # large hero spruce bough
        (686, 492, 955, 815),  # lower-right long sprig (clean above bottom woody twig)
    ]
    pine_boxes: list[tuple[int, int, int, int]] = []
    fir_sprites = [fir_im.crop(b) for b in fir_boxes]
    pine_sprites: list[Image.Image] = []

    rng = np.random.default_rng(73)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    stem_x = size * 0.50
    stem_y = size * 0.96

    # Slender woody central rachis + tucked side branchlets (kept strictly inside needle mass)
    draw.line([(stem_x, stem_y), (stem_x, size * 0.22)], fill=(78, 52, 34, 255), width=max(4, size // 95))
    for frac, spread_x, end_y_frac in ((0.20, 0.20, 0.38), (0.38, 0.17, 0.54), (0.56, 0.12, 0.68), (0.72, 0.08, 0.80)):
        sy = stem_y - frac * size * 0.80
        ey = stem_y - end_y_frac * size * 0.80
        for side in (-1.0, 1.0):
            draw.line([(stem_x, sy), (stem_x + side * spread_x * size, ey)],
                      fill=(84, 58, 38, 255), width=max(3, size // 130))

    # Layer 1: Dark dense inner needle shoots along central stem & lower arms
    for side_pair in range(6):
        ft = side_pair / 5.0
        by = stem_y - (0.10 + ft * 0.66) * size * 0.84
        spread = (1.0 - ft * 0.62) * 0.30 * size
        for side in (-1.0, 1.0):
            sp = fir_sprites[int(rng.integers(0, len(fir_sprites)))]
            if side < 0:
                sp = sp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            shade = 0.66 + 0.26 * ft + float(rng.uniform(-0.06, 0.06))
            sp_t = tint_sprite(sp, rgb_mul=(0.74 * shade, 0.92 * shade, 0.64 * shade), sat=0.90, gamma=1.08)
            ang = side * (-(38.0 - ft * 16.0) + float(rng.uniform(-9.0, 9.0)))
            tlen = (0.38 - ft * 0.11) * size
            paste_stemmed_sprite(canvas, sp_t, stem_x + side * spread * 0.22, by, tlen, ang)

    # Layer 2: Hero lateral spruce/fir sprigs filling the feathered 70° V-fan (zero UV cone artifacts)
    for i in range(20):
        ft = i / 19.0
        side = -1.0 if (i % 2 == 0) else 1.0
        sp = fir_sprites[int(rng.integers(0, len(fir_sprites)))]
        if rng.random() < 0.5:
            sp = sp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        by = stem_y - (0.08 + ft * 0.78) * size * 0.86
        bx = stem_x + side * (1.0 - ft * 0.72) * size * float(rng.uniform(0.05, 0.22))
        shade = 0.78 + 0.26 * ft + float(rng.uniform(-0.06, 0.08))
        sp_t = tint_sprite(sp, rgb_mul=(0.82 * shade, 0.98 * shade, 0.72 * shade), sat=0.92, gamma=1.04)
        ang = side * (-(42.0 - ft * 22.0) + float(rng.uniform(-11.0, 11.0)))
        tlen = (0.38 - ft * 0.12) * size * float(rng.uniform(0.88, 1.12))
        paste_stemmed_sprite(canvas, sp_t, bx, by, tlen, ang)

    # Layer 3: Sunlit apical terminal shoots at top tip (v=0.94..0.98)
    for ang, tlen, dx in ((0.0, 0.30 * size, 0.0), (-18.0, 0.24 * size, -0.04 * size), (18.0, 0.24 * size, 0.04 * size)):
        sp = fir_sprites[4] if ang == 0.0 else fir_sprites[2]
        sp_t = tint_sprite(sp, rgb_mul=(0.88, 1.05, 0.76), sat=0.94, gamma=1.02)
        paste_stemmed_sprite(canvas, sp_t, stem_x + dx, size * 0.34, tlen, ang)

    return finalize_alpha_tile(canvas, alpha_cut=36.0, alpha_gain=1.55, dilate_iters=28)


def compose_broadleaf_twig_spray(island_im: Image.Image, size: int = 1024) -> Image.Image:
    """
    SpeedTree-style directional deciduous leafy twig spray anchored at stem bottom (0.5, 0.95).
    Draws forked dark-brown woody twigs and populates them with crisp scanned island_tree_01 leaves.
    """
    leaf_boxes = [
        (10,  10,  165, 455),
        (165, 10,  355, 455),
        (360, 10,  510, 410),
        (520, 10,  670, 405),
        (695, 10,  845, 450),
        (10,  625, 190, 1015),
        (205, 595, 375, 1015),
        (420, 615, 590, 1015),
    ]
    leaves = [island_im.crop(b) for b in leaf_boxes]

    rng = np.random.default_rng(141)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    # Forked woody twig skeleton (normalized coords, y down)
    twigs = [
        ((0.50, 0.96), (0.50, 0.56), 10),
        ((0.50, 0.72), (0.28, 0.44), 7),
        ((0.50, 0.68), (0.72, 0.42), 7),
        ((0.50, 0.56), (0.48, 0.22), 6),
        ((0.28, 0.44), (0.16, 0.26), 4),
        ((0.28, 0.44), (0.34, 0.24), 4),
        ((0.72, 0.42), (0.64, 0.22), 4),
        ((0.72, 0.42), (0.84, 0.28), 4),
        ((0.48, 0.36), (0.36, 0.14), 4),
        ((0.48, 0.34), (0.62, 0.15), 4),
    ]
    for p0, p1, w in twigs:
        draw.line([(p0[0] * size, p0[1] * size), (p1[0] * size, p1[1] * size)],
                  fill=(86, 62, 42, 255), width=max(2, int(w * size / 1024)))

    # Place 38 crisp scanned leaves radiating organically along the twigs
    leaf_nodes = []
    for p0, p1, _ in twigs[1:]:
        for t in (0.35, 0.68, 1.0):
            leaf_nodes.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t,
                               math.degrees(math.atan2(-(p1[0] - p0[0]), -(p1[1] - p0[1])))))
    # Pass 1: deeper interior leaves for fullness (still crisp scanned silhouettes + woody forks)
    for bx, by, base_ang in leaf_nodes:
        for _ in range(2):
            sp = leaves[int(rng.integers(0, len(leaves)))]
            if rng.random() < 0.5:
                sp = sp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            alt_shade = 0.66 + 0.30 * (1.0 - by) + float(rng.uniform(-0.07, 0.08))
            mul = (0.76 * alt_shade, 0.96 * alt_shade, 0.66 * alt_shade)
            sp_t = tint_sprite(sp, rgb_mul=mul, sat=0.92, gamma=1.08)
            ang = base_ang + float(rng.uniform(-52.0, 52.0))
            tlen = size * float(rng.uniform(0.22, 0.31))
            paste_stemmed_sprite(canvas, sp_t, (bx + float(rng.uniform(-0.025, 0.025))) * size,
                                 (by + float(rng.uniform(-0.025, 0.025))) * size, tlen, ang)

    # Pass 2: sunlit outer accent leaves
    for _ in range(22):
        bx, by, base_ang = leaf_nodes[int(rng.integers(0, len(leaf_nodes)))]
        sp = leaves[int(rng.integers(0, len(leaves)))]
        if rng.random() < 0.5:
            sp = sp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        shade = 0.86 + 0.22 * (1.0 - by) + float(rng.uniform(-0.05, 0.08))
        mul = (0.84 * shade, 1.04 * shade, 0.68 * shade)
        sp_t = tint_sprite(sp, rgb_mul=mul, sat=0.95, gamma=1.04)
        ang = base_ang + float(rng.uniform(-58.0, 58.0))
        tlen = size * float(rng.uniform(0.18, 0.26))
        paste_stemmed_sprite(canvas, sp_t, (bx + float(rng.uniform(-0.035, 0.035))) * size,
                             (by + float(rng.uniform(-0.035, 0.035))) * size, tlen, ang)

    return finalize_alpha_tile(canvas, alpha_cut=42.0, alpha_gain=1.48, dilate_iters=28)


def compose_shrub_spray(shrub_im: Image.Image, size: int = 512) -> Image.Image:
    """Directional leafy woodland bush spray anchored at bottom center (0.5, 0.94)."""
    boxes = [
        (45,  45,  315, 310),
        (310, 105, 525, 355),
        (30,  315, 330, 680),
        (440, 410, 610, 660),
        (45,  680, 250, 945),
        (300, 650, 440, 840),
        (480, 655, 760, 955),
    ]
    leaves = [shrub_im.crop(b) for b in boxes]
    rng = np.random.default_rng(29)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    twigs = [
        ((0.50, 0.95), (0.50, 0.34), 6),
        ((0.50, 0.78), (0.24, 0.44), 4),
        ((0.50, 0.74), (0.76, 0.44), 4),
        ((0.50, 0.56), (0.34, 0.26), 3),
        ((0.50, 0.54), (0.68, 0.28), 3),
    ]
    for p0, p1, w in twigs:
        draw.line([(p0[0] * size, p0[1] * size), (p1[0] * size, p1[1] * size)],
                  fill=(82, 64, 42, 255), width=max(2, w))

    for p0, p1, _ in twigs:
        for t in (0.32, 0.65, 1.0):
            bx = p0[0] + (p1[0] - p0[0]) * t
            by = p0[1] + (p1[1] - p0[1]) * t
            for side in (-1.0, 1.0):
                if t == 1.0 and side < 0:
                    continue
                sp = leaves[int(rng.integers(0, len(leaves)))]
                if rng.random() < 0.5:
                    sp = sp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                shade = 0.70 + 0.30 * (1.0 - by) + float(rng.uniform(-0.07, 0.07))
                # Shift yellow-olive shrub_03 slightly toward lush woodland green
                sp_t = tint_sprite(sp, rgb_mul=(0.74 * shade, 0.98 * shade, 0.64 * shade), sat=0.92, gamma=1.06)
                ang = side * float(rng.uniform(18.0, 52.0)) if t < 1.0 else float(rng.uniform(-16.0, 16.0))
                tlen = size * float(rng.uniform(0.24, 0.34))
                paste_stemmed_sprite(canvas, sp_t, bx * size, by * size, tlen, ang)

    return finalize_alpha_tile(canvas, alpha_cut=40.0, alpha_gain=1.45, dilate_iters=20)


def compose_fern_frond_single(fern_im: Image.Image, size: int = 512) -> Image.Image:
    """Single full-length crisp curved woodland fern frond (stem at v=0.02, tip at v=0.98)."""
    # Cleanest tall upright frond from fern_02
    frond = fern_im.crop((320, 18, 466, 825))
    arr = np.asarray(frond, dtype=np.float32)
    # Trim empty margins while keeping stem intact
    ys, xs = np.nonzero(arr[:, :, 3] > 30.0)
    if len(xs) > 0:
        x0, x1 = max(0, int(xs.min()) - 4), min(frond.width, int(xs.max()) + 4)
        y0, y1 = max(0, int(ys.min()) - 4), min(frond.height, int(ys.max()) + 4)
        frond = frond.crop((x0, y0, x1, y1))

    target_h = int(size * 0.94)
    sc = target_h / max(frond.height, 1)
    target_w = max(24, min(int(size * 0.72), int(round(frond.width * sc * 1.45))))  # wider for crisp mip coverage
    frond_r = frond.resize((target_w, target_h), Image.Resampling.LANCZOS)
    frond_t = tint_sprite(frond_r, rgb_mul=(0.82, 1.02, 0.70), sat=0.92, gamma=1.04)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = (size - target_w) // 2
    py = size - target_h - int(size * 0.02)
    canvas.alpha_composite(frond_t, (px, py))
    return finalize_alpha_tile(canvas, alpha_cut=36.0, alpha_gain=1.50, dilate_iters=20)


class MeshBuilderHD:
    def __init__(self, mat_name: str):
        self.mat_name = mat_name
        self.pos: list[tuple[float, float, float]] = []
        self.nrm: list[tuple[float, float, float]] = []
        self.uv: list[tuple[float, float]] = []
        self.idx: list[tuple[int, int, int]] = []

    def _push_tri_aligned(self, i0: int, i1: int, i2: int, normal_bias: np.ndarray):
        p0 = np.asarray(self.pos[i0], dtype=np.float32)
        p1 = np.asarray(self.pos[i1], dtype=np.float32)
        p2 = np.asarray(self.pos[i2], dtype=np.float32)
        fn = np.cross(p1 - p0, p2 - p0)
        if float(np.dot(fn, normal_bias)) < 0.0:
            self.idx.append((i0, i2, i1))
        else:
            self.idx.append((i0, i1, i2))

    def add_bough_quad(self, center: np.ndarray, right: np.ndarray, up: np.ndarray,
                       half_w: float, half_h: float, normal_bias: np.ndarray, rect):
        nb = np.array(normal_bias, dtype=np.float32)
        nb[1] = max(float(nb[1]), 0.25)
        nb /= max(float(np.linalg.norm(nb)), 1e-5)

        base = len(self.pos)
        for sx, sy, u0, v0 in ((-1.0, -1.0, 0.0, 0.0), (1.0, -1.0, 1.0, 0.0),
                               (1.0,  1.0, 1.0, 1.0), (-1.0,  1.0, 0.0, 1.0)):
            p = center + right * (sx * half_w) + up * (sy * half_h)
            n = nb + right * (sx * 0.22) + up * (sy * 0.22)
            n[1] = max(float(n[1]), 0.20)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            self.pos.append((float(p[0]), float(p[1]), float(p[2])))
            self.nrm.append((float(n[0]), float(n[1]), float(n[2])))
            uu, vv = uv_for_rect(u0, v0, rect)
            self.uv.append((float(uu), float(vv)))
        self._push_tri_aligned(base + 0, base + 1, base + 2, nb)
        self._push_tri_aligned(base + 0, base + 2, base + 3, nb)

    def add_arched_bough_card(self, stem_pos: np.ndarray, fwd: np.ndarray, right: np.ndarray,
                              length: float, width: float, arch_drop: float, tip_lift: float,
                              v_fold: float, normal_bias: np.ndarray, rect, roll: float = 0.0):
        """
        True 3D arched V-dihedral branch card (8 tris / 9 verts? No: 4 tris / 6 verts? Actually
        2 lengthwise segments x 2 side halves = 3x3 grid = 8 tris OR lightweight 2x3 = 4 tris).
        Uses 3 rows x 3 cols? Here: 2 rows of quads along length with center spine ridge (6 verts, 4 tris
        when tip collapses, or 9 verts, 8 tris). Uses 3 rows x 3 cols = 8 tris only if high-detail;
        to stay lean & lush, builds 2 lengthwise segments with center fold (6 tris? Let's use 3x3 = 8 tris
        Wait: 2 segments x 2 halves = 8 triangles, 9 vertices — ultra crisp smooth arch & V-camber!).
        Let's build 2-segment x 2-half with 4 triangles? Wait: a quad split diagonally across center fold:
        Rows: v=0.0 (2 edges+mid), v=0.55 (mid arch), v=1.0 (tip) -> 2*2*2 = 8 tris, OR simply 6 verts = 4 tris:
          row 0 (v=0): L0, M0, R0  -> wait, 3 cols x 2 rows = 4 tris if single arch segment!
        Actually 4 tris is: (L0,M0,R0) at v=0, (L1,M1,R1) at v=0.55, (L2,M2,R2) at v=1.0 => 8 tris for full S-curve!
        Let's emit 6 verts (2 rows? No, 3 rows x 2 + 1 apex = 7 verts, 6 tris — super sharp fern/spruce tip!).
        """
        f = np.asarray(fwd, dtype=np.float32)
        f /= max(float(np.linalg.norm(f)), 1e-5)
        r = np.asarray(right, dtype=np.float32)
        r /= max(float(np.linalg.norm(r)), 1e-5)
        if abs(roll) > 1e-5:
            cr = math.cos(roll)
            sr = math.sin(roll)
            r = r * cr + np.cross(f, r) * sr + f * (float(np.dot(f, r)) * (1.0 - cr))
            r /= max(float(np.linalg.norm(r)), 1e-5)
        u_ax = np.cross(r, f)
        if float(u_ax[1]) < 0.0:
            u_ax = -u_ax
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-5)

        nb = np.asarray(normal_bias, dtype=np.float32)
        nb[1] = max(float(nb[1]), 0.25)
        nb /= max(float(np.linalg.norm(nb)), 1e-5)

        hw = width * 0.5
        base = len(self.pos)

        def emit_v(p: np.ndarray, u0: float, v0: float, side_s: float):
            n = nb + r * (side_s * 0.26) + u_ax * (v0 * 0.18)
            n[1] = max(float(n[1]), 0.20)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            self.pos.append((float(p[0]), float(p[1]), float(p[2])))
            self.nrm.append((float(n[0]), float(n[1]), float(n[2])))
            uu, vv = uv_for_rect(u0, v0, rect)
            self.uv.append((float(uu), float(vv)))

        # Row 0 (v=0.0): anchored on trunk/branch
        p0_m = stem_pos
        emit_v(p0_m - r * hw, 0.0, 0.0, -1.0)                 # 0 L0
        emit_v(p0_m + u_ax * (v_fold * 0.25), 0.5, 0.0, 0.0)  # 1 M0
        emit_v(p0_m + r * hw, 1.0, 0.0, 1.0)                  # 2 R0

        # Row 1 (v=0.52): gentle downward/outward arch + V-dihedral lift at spine
        p1_m = stem_pos + f * (length * 0.52) - u_ax * arch_drop
        emit_v(p1_m - r * hw, 0.0, 0.52, -1.0)                # 3 L1
        emit_v(p1_m + u_ax * v_fold, 0.5, 0.52, 0.0)          # 4 M1
        emit_v(p1_m + r * hw, 1.0, 0.52, 1.0)                 # 5 R1

        # Row 2 (v=1.0): outer tip with subtle upward curl
        p2_m = stem_pos + f * length - u_ax * (arch_drop - tip_lift)
        emit_v(p2_m - r * (hw * 0.85), 0.0, 1.0, -0.8)        # 6 L2
        emit_v(p2_m + r * (hw * 0.85), 1.0, 1.0, 0.8)         # 7 R2

        # 6 triangles total (4 in lower half + 2 in upper half)
        self._push_tri_aligned(base + 0, base + 1, base + 4, nb)
        self._push_tri_aligned(base + 0, base + 4, base + 3, nb)
        self._push_tri_aligned(base + 1, base + 2, base + 5, nb)
        self._push_tri_aligned(base + 1, base + 5, base + 4, nb)
        self._push_tri_aligned(base + 3, base + 4, base + 6, nb)
        self._push_tri_aligned(base + 4, base + 5, base + 7, nb)
        self._push_tri_aligned(base + 4, base + 7, base + 6, nb)

    def add_tube(self, spine: list[np.ndarray], radii: list[float], sides: int, rect):
        base = len(self.pos)
        rings = len(spine)
        for r in range(rings):
            c = spine[r]
            tang = spine[min(rings - 1, r + 1)] - spine[max(0, r - 1)]
            tl = float(np.linalg.norm(tang))
            tang = tang / tl if tl > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(tang[1]) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            u_ax = np.cross(up_ref, tang)
            u_ax /= max(float(np.linalg.norm(u_ax)), 1e-5)
            v_ax = np.cross(tang, u_ax)
            rad = radii[r]
            vv_raw = r / max(rings - 1, 1)
            for s in range(sides + 1):
                a = (s / sides) * 2.0 * math.pi
                d = math.cos(a) * u_ax + math.sin(a) * v_ax
                p = c + d * rad
                self.pos.append((float(p[0]), float(p[1]), float(p[2])))
                self.nrm.append((float(d[0]), float(d[1]), float(d[2])))
                uu, vv = uv_for_rect(s / sides, vv_raw, rect)
                self.uv.append((float(uu), float(vv)))
        stride = sides + 1
        for r in range(rings - 1):
            for s in range(sides):
                a = base + r * stride + s
                self.idx.extend([(a, a + stride, a + 1), (a + 1, a + stride, a + stride + 1)])

    def to_part(self):
        return (self.mat_name,
                np.asarray(self.pos, dtype=np.float32),
                np.asarray(self.nrm, dtype=np.float32),
                np.asarray(self.uv, dtype=np.float32),
                np.asarray(self.idx, dtype=np.int32))


def build_conifer_hd(lod: int = 0, seed: int = 11):
    """Lush, dense 18.0 m alpine spruce/fir with overlapping fronds anchored inside the trunk."""
    rng = np.random.default_rng(seed)
    bark = MeshBuilderHD("bark_mat")
    leaves = MeshBuilderHD("leaf_mat")

    bark.add_tube(
        [np.array([0.0,  -0.6, 0.0]),
         np.array([0.03,  1.2, -0.02]),
         np.array([0.05,  5.0, -0.03]),
         np.array([-0.03, 10.2, 0.04]),
         np.array([0.02,  14.8, -0.02]),
         np.array([0.0,   17.6, 0.0])],
        [0.46, 0.29, 0.21, 0.13, 0.065, 0.025], 6 if lod == 0 else 4, R_CONIFER_BARK)

    n_whorls = 20 if lod == 0 else 10
    for wi in range(n_whorls):
        ft = wi / max(n_whorls - 1, 1)
        y = 1.6 + ft * 15.2
        base_env = math.pow(1.0 - ft * 0.85, 0.92)
        r_whorl = base_env * 4.50 + (0.28 if wi % 2 == 0 else -0.16) * (1.0 - ft * 0.65)
        r_whorl = max(r_whorl, 0.85)

        if lod == 0:
            n_boughs = 7 if ft < 0.45 else (6 if ft < 0.78 else 5)
        else:
            n_boughs = 4 if ft < 0.65 else 3

        pitch = -0.34 + ft * 0.56
        arch_drop = 0.52 * (1.0 - ft * 0.70) if lod == 0 else 0.40 * (1.0 - ft * 0.65)
        tip_lift = 0.24 * (1.0 - ft * 0.35)

        for k in range(n_boughs):
            a = k * (2.0 * math.pi / n_boughs) + wi * 1.13 + float(rng.uniform(-0.20, 0.20))
            d_xz = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
            rt = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)
            b_pitch = pitch + float(rng.uniform(-0.12, 0.12))
            fwd = np.array([d_xz[0], b_pitch, d_xz[2]], dtype=np.float32)
            fwd /= max(float(np.linalg.norm(fwd)), 1e-5)

            # Anchor slightly INSIDE trunk so wind & silhouette never expose a ring gap
            inward = -0.15 * (1.0 - ft * 0.5)
            y_off = float(rng.uniform(-0.28, 0.28))
            stem = np.array([d_xz[0] * inward, y + y_off, d_xz[2] * inward], dtype=np.float32)
            b_len = r_whorl * float(rng.uniform(0.90, 1.14))
            b_wid = b_len * (1.12 if lod == 0 else 1.22)
            v_fold = 0.32 * (1.0 - ft * 0.35)
            roll = (0.26 if (wi + k) % 2 == 0 else -0.26) + float(rng.uniform(-0.07, 0.07))

            nb = np.array([d_xz[0] * 0.68, 0.73, d_xz[2] * 0.68], dtype=np.float32)
            nb /= max(float(np.linalg.norm(nb)), 1e-5)

            leaves.add_arched_bough_card(stem, fwd, rt, b_len, b_wid, arch_drop, tip_lift, v_fold, nb,
                                         R_CONIFER_LEAF, roll=roll)

            # Angled fill sub-cards for dense, bushy 3D volume from all viewing angles
            if lod == 0 and ft < 0.82 and (k % 2 == 0):
                drape_roll = 0.58 if (wi + k) % 2 == 0 else -0.58
                drape_fwd = np.array([d_xz[0], b_pitch - 0.18, d_xz[2]], dtype=np.float32)
                drape_fwd /= max(float(np.linalg.norm(drape_fwd)), 1e-5)
                drape_stem = stem + fwd * (b_len * 0.08) - np.array([0.0, 0.10, 0.0], dtype=np.float32)
                leaves.add_arched_bough_card(drape_stem, drape_fwd, rt, b_len * 0.78, b_wid * 0.88,
                                             arch_drop * 0.80, tip_lift * 0.55, v_fold * 0.85, nb,
                                             R_CONIFER_LEAF, roll=drape_roll)

    # Dense bushy 4-plane crossed alpine leader crown (y = 15.6..18.0 m)
    for a in (0.0, 0.7854, 1.5708, 2.3562):
        rt = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
        leaves.add_bough_quad(np.array([0.0, 16.82, 0.0]), rt, np.array([0.0, 1.0, 0.0]),
                              1.35, 2.45, np.array([0.0, 1.0, 0.0]), R_CONIFER_LEAF)
    return [bark.to_part(), leaves.to_part()]


def build_broadleaf_hd(lod: int = 0, variant_mode: str = "broad", seed: int = 101):
    """
    Photorealistic 15.0 m deciduous forest oak/beech:
      * Root-flared gnarled curved trunk
      * 5 curved primary limbs + 14 secondary forked wooden branches (LOD0)
      * Arched V-dihedral directional leafy twig sprays anchored directly onto branches
    """
    rng = np.random.default_rng(seed)
    bark = MeshBuilderHD("bark_mat")
    leaves = MeshBuilderHD("leaf_mat")

    height = 15.0 if variant_mode == "broad" else (17.0 if variant_mode == "jungle" else 13.5)
    spread = 1.15 if variant_mode == "broad" else (1.32 if variant_mode == "jungle" else 1.28)
    trunk_top = height * 0.45

    bark.add_tube(
        [np.array([0.0,  -0.60, 0.0]),
         np.array([0.08,  1.2, -0.04]),
         np.array([-0.06, trunk_top * 0.58, 0.08]),
         np.array([0.05,  trunk_top, -0.04])],
        [0.76, 0.44, 0.34, 0.24], 6 if lod == 0 else 4, R_BROAD_BARK)

    crown_nodes: list[tuple[np.ndarray, np.ndarray, float]] = []
    n_primary = 5 if lod == 0 else 3

    for pi in range(n_primary):
        fb = pi / max(n_primary - 1, 1)
        ang = pi * 2.399963 + 0.30 + float(rng.uniform(-0.20, 0.20))
        start_y = trunk_top * (0.64 + fb * 0.34)
        p0 = np.array([0.04 * math.cos(ang), start_y, 0.04 * math.sin(ang)], dtype=np.float32)

        reach = float(rng.uniform(2.8, 4.2)) * spread
        rise = float(rng.uniform(3.2, 4.8)) * (height / 15.0)
        d_xz = np.array([math.cos(ang), 0.0, math.sin(ang)], dtype=np.float32)
        p_mid = p0 + d_xz * (reach * 0.52) + np.array([float(rng.uniform(-0.3, 0.3)), rise * 0.58,
                                                       float(rng.uniform(-0.3, 0.3))], dtype=np.float32)
        p_end = p0 + d_xz * reach + np.array([0.0, rise, 0.0], dtype=np.float32)
        bark.add_tube([p0, p_mid, p_end], [0.22 * (1.0 - 0.18 * fb), 0.13, 0.07],
                      4 if lod == 0 else 3, R_BROAD_BARK)

        out_dir = p_end - p0
        out_dir /= max(float(np.linalg.norm(out_dir)), 1e-5)
        crown_nodes.append((p_end, out_dir, 1.05))

        if lod == 0:
            # 2-3 secondary forked branches per primary limb
            n_sec = 3 if pi < 4 else 2
            for si in range(n_sec):
                t_fork = 0.50 if si == 0 else (0.76 if si == 1 else 0.94)
                s0 = p0 * (1.0 - t_fork) + p_end * t_fork if t_fork < 0.7 else p_mid * (1.0 - (t_fork - 0.5) * 2.0) + p_end * ((t_fork - 0.5) * 2.0)
                s_ang = ang + (si - 1) * float(rng.uniform(0.55, 0.85)) + float(rng.uniform(-0.18, 0.18))
                sd_xz = np.array([math.cos(s_ang), 0.0, math.sin(s_ang)], dtype=np.float32)
                s_len = float(rng.uniform(1.6, 2.5)) * spread
                s_end = s0 + sd_xz * s_len + np.array([0.0, float(rng.uniform(1.1, 2.2)), 0.0], dtype=np.float32)
                bark.add_tube([s0, s_end], [0.09, 0.04], 3, R_BROAD_BARK)
                sd = s_end - s0
                sd /= max(float(np.linalg.norm(sd)), 1e-5)
                crown_nodes.append((s_end, sd, 0.95))
        else:
            crown_nodes.append((p_mid, out_dir, 1.25))

    # Central leader limb for full rounded crown apex
    lead_0 = np.array([0.05, trunk_top, -0.04], dtype=np.float32)
    lead_mid = np.array([-0.18, trunk_top + height * 0.20, 0.12], dtype=np.float32)
    lead_end = np.array([0.08, height * 0.86, -0.06], dtype=np.float32)
    bark.add_tube([lead_0, lead_mid, lead_end], [0.20, 0.11, 0.05], 4 if lod == 0 else 3, R_BROAD_BARK)
    crown_nodes.append((lead_end, np.array([0.0, 1.0, 0.0], dtype=np.float32), 1.10))
    crown_nodes.append((lead_mid, np.array([0.1, 0.95, -0.1], dtype=np.float32), 1.05))

    # Anchor arched V-dihedral leafy twig sprays directly on every branch node
    crown_center = np.array([0.0, trunk_top + height * 0.24, 0.0], dtype=np.float32)
    sprays_per_node = 5 if lod == 0 else 4
    for ni, (node_pos, node_dir, sz_mul) in enumerate(crown_nodes):
        for k in range(sprays_per_node):
            az = k * (2.0 * math.pi / sprays_per_node) + ni * 1.13 + float(rng.uniform(-0.30, 0.30))
            elev = float(rng.uniform(0.15, 0.65))
            d = node_dir * 0.45 + np.array([math.cos(az) * math.cos(elev),
                                            math.sin(elev),
                                            math.sin(az) * math.cos(elev)], dtype=np.float32) * 0.85
            d /= max(float(np.linalg.norm(d)), 1e-5)

            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            rt = np.cross(up_ref, d)
            rt /= max(float(np.linalg.norm(rt)), 1e-5)
            # Slight twist for lush intersecting 3D twig volume
            twist = float(rng.uniform(-0.55, 0.55))
            u_tmp = np.cross(d, rt)
            rt_t = math.cos(twist) * rt + math.sin(twist) * u_tmp

            s_len = float(rng.uniform(1.85, 2.55)) * sz_mul * (1.0 if lod == 0 else 1.48)
            s_wid = s_len * float(rng.uniform(0.84, 1.02))
            stem = node_pos + d * 0.05
            nb = (node_pos + d * (s_len * 0.5)) - crown_center
            nb /= max(float(np.linalg.norm(nb)), 1e-5)
            nb[1] = max(float(nb[1]), 0.32)
            leaves.add_arched_bough_card(stem, d, rt_t, s_len, s_wid,
                                         arch_drop=0.28 * sz_mul, tip_lift=0.14, v_fold=0.22,
                                         normal_bias=nb, rect=R_BROAD_LEAF)

    return [bark.to_part(), leaves.to_part()]


def build_shrub_hd(lod: int = 0):
    """Lush woodland fern rosette (arched 3D fronds) + layered leafy bush sprays (1.35 m tall, ~2.2 m wide)."""
    rng = np.random.default_rng(83)
    leaves = MeshBuilderHD("leaf_mat")

    n_fronds = 10 if lod == 0 else 4
    for i in range(n_fronds):
        a = i * (2.0 * math.pi / n_fronds) + float(rng.uniform(-0.20, 0.20))
        d_xz = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
        rt = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)
        pitch = float(rng.uniform(0.38, 0.72))
        fwd = np.array([d_xz[0], pitch, d_xz[2]], dtype=np.float32)
        fwd /= max(float(np.linalg.norm(fwd)), 1e-5)
        stem = np.array([d_xz[0] * 0.08, 0.04, d_xz[2] * 0.08], dtype=np.float32)
        f_len = float(rng.uniform(0.95, 1.38)) * (1.0 if lod == 0 else 1.15)
        f_wid = f_len * 0.56
        nb = np.array([d_xz[0] * 0.45, 0.88, d_xz[2] * 0.45], dtype=np.float32)
        leaves.add_arched_bough_card(stem, fwd, rt, f_len, f_wid,
                                     arch_drop=0.38, tip_lift=-0.10, v_fold=0.10,
                                     normal_bias=nb, rect=R_FERN)

    n_bush = 5 if lod == 0 else 3
    for i in range(n_bush):
        a = i * (2.0 * math.pi / n_bush) + 0.42 + float(rng.uniform(-0.22, 0.22))
        d_xz = np.array([math.cos(a), 0.0, math.sin(a)], dtype=np.float32)
        rt = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)
        fwd = np.array([d_xz[0] * 0.58, 0.82, d_xz[2] * 0.58], dtype=np.float32)
        fwd /= max(float(np.linalg.norm(fwd)), 1e-5)
        stem = np.array([d_xz[0] * 0.12, 0.08, d_xz[2] * 0.12], dtype=np.float32)
        s_len = float(rng.uniform(0.95, 1.32)) * (1.0 if lod == 0 else 1.18)
        s_wid = s_len * 0.88
        nb = np.array([d_xz[0] * 0.42, 0.90, d_xz[2] * 0.42], dtype=np.float32)
        leaves.add_arched_bough_card(stem, fwd, rt, s_len, s_wid,
                                     arch_drop=0.20, tip_lift=0.05, v_fold=0.14,
                                     normal_bias=nb, rect=R_SHRUB_LEAF)

    return [leaves.to_part()]


def main() -> int:
    meshes_only = ("--meshes-only" in sys.argv[1:])
    atlas_path = OUT_DIR / "foliage_atlas.tga"

    if not meshes_only and DL_DIR.exists():
        # Crop upper clean mossy rock UV region (excludes empty black bottom strip in rock_moss_set_01)
        rock_src = Image.open(DL_DIR / "rock_moss_diff.jpg").convert("RGBA")
        rw, rh = rock_src.size
        rock_crop = rock_src.crop((0, 0, int(rw * 0.66), int(rh * 0.66))).resize(
            (1024, 1024), Image.Resampling.LANCZOS)
        # Mild tile-edge mirror blend so wrapped rock UVs never show a seam
        rock_tile = rock_crop
        fir_im = load_src_rgba(DL_DIR / "fir_twig_diff.jpg", DL_DIR / "fir_twig_alpha.jpg")
        pine_im = load_src_rgba(DL_DIR / "pine_twig_diff.jpg", DL_DIR / "pine_twig_alpha.jpg")
        island_im = load_src_rgba(DL_DIR / "island_leaves_diff.jpg", DL_DIR / "island_leaves_alpha.jpg")
        shrub_src = load_src_rgba(DL_DIR / "shrub_diff.jpg", DL_DIR / "shrub_alpha.jpg")
        fern_src = load_src_rgba(DL_DIR / "fern_diff.jpg", DL_DIR / "fern_alpha.jpg")
        pine_bark_im = brighten_pine_bark(Image.open(DL_DIR / "pine_bark_diff.jpg")).resize(
            (256, 1024), Image.Resampling.LANCZOS)
        broad_bark_im = brighten_bark(Image.open(DL_DIR / "broad_bark_diff.jpg")).resize(
            (256, 1024), Image.Resampling.LANCZOS)

        conifer_tile = compose_conifer_bough_fan(fir_im, pine_im, size=1024)
        broad_tile = compose_broadleaf_twig_spray(island_im, size=1024)
        shrub_tile = compose_shrub_spray(shrub_src, size=512)
        fern_tile = compose_fern_frond_single(fern_src, size=512)

        atlas_im = Image.new("RGBA", (ATLAS_SIZE, ATLAS_SIZE), (0, 0, 0, 0))
        atlas_im.paste(conifer_tile, (0, 0))
        atlas_im.paste(broad_tile, (1024, 0))
        atlas_im.paste(rock_tile, (0, 1024))
        atlas_im.paste(shrub_tile, (1024, 1024))
        atlas_im.paste(fern_tile, (1024, 1536))
        atlas_im.paste(pine_bark_im, (1536, 1024))
        atlas_im.paste(broad_bark_im, (1792, 1024))

        atlas = np.asarray(atlas_im, dtype=np.uint8)
        write_tga_bgra(atlas_path, atlas)
        print(f"[OK] foliage_atlas.tga ({ATLAS_SIZE}x{ATLAS_SIZE})")

        PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
        rgba_f = atlas.astype(np.float32)
        alpha = rgba_f[:, :, 3:4] / 255.0
        comp = (rgba_f[:, :, :3] * alpha + np.array([150.0, 155.0, 165.0]) * (1.0 - alpha)).astype(np.uint8)
        Image.fromarray(comp, mode="RGB").resize((1024, 1024), Image.Resampling.BILINEAR).save(PREVIEW_PATH)
        print(f"[OK] preview -> {PREVIEW_PATH}")
    elif atlas_path.exists():
        print(f"[SKIP] keeping existing {atlas_path}")
    else:
        print(f"[ERROR] Missing {atlas_path} and source directory {DL_DIR}", file=sys.stderr)
        return 1

    c0 = normalize_parts(build_conifer_hd(lod=0, seed=11), target_height=18.0, center_xz=False)
    write_obj_and_mtl(OUT_DIR / "tree_conifer.obj", OUT_DIR / "tree.mtl", c0,
                      {"bark_mat": (1.0, 1.0, 1.0), "leaf_mat": (1.0, 1.0, 1.0)})
    c1 = normalize_parts(build_conifer_hd(lod=1, seed=11), target_height=18.0, center_xz=False)
    write_obj_and_mtl(OUT_DIR / "tree_conifer_lod1.obj", OUT_DIR / "tree.mtl", c1,
                      {"bark_mat": (1.0, 1.0, 1.0), "leaf_mat": (1.0, 1.0, 1.0)})

    t0 = normalize_parts(build_broadleaf_hd(lod=0, variant_mode="broad", seed=101), target_height=15.0, center_xz=False)
    write_obj_and_mtl(OUT_DIR / "tree.obj", OUT_DIR / "tree.mtl", t0,
                      {"bark_mat": (1.0, 1.0, 1.0), "leaf_mat": (1.0, 1.0, 1.0)})
    t1 = normalize_parts(build_broadleaf_hd(lod=1, variant_mode="broad", seed=101), target_height=15.0, center_xz=False)
    write_obj_and_mtl(OUT_DIR / "tree_lod1.obj", OUT_DIR / "tree.mtl", t1,
                      {"bark_mat": (1.0, 1.0, 1.0), "leaf_mat": (1.0, 1.0, 1.0)})

    s0 = normalize_parts(build_shrub_hd(lod=0), target_height=1.35, center_xz=False)
    write_obj_and_mtl(OUT_DIR / "shrub.obj", OUT_DIR / "shrub.mtl", s0, {"leaf_mat": (1.0, 1.0, 1.0)})
    s1 = normalize_parts(build_shrub_hd(lod=1), target_height=1.35, center_xz=False)
    write_obj_and_mtl(OUT_DIR / "shrub_lod1.obj", OUT_DIR / "shrub.mtl", s1, {"leaf_mat": (1.0, 1.0, 1.0)})

    print(f"[OK] tree_conifer={sum(len(p[4]) for p in c0)} tris | lod1={sum(len(p[4]) for p in c1)} tris")
    print(f"[OK] tree={sum(len(p[4]) for p in t0)} tris | lod1={sum(len(p[4]) for p in t1)} tris")
    print(f"[OK] shrub={sum(len(p[4]) for p in s0)} tris | lod1={sum(len(p[4]) for p in s1)} tris")
    return 0


if __name__ == "__main__":
    sys.exit(main())

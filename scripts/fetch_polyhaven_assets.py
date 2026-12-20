#!/usr/bin/env python3
"""
Upgraded CC0 foliage packer for assets/foliage/ using Poly Haven textures in /tmp/ph_tex/:
  * Reuses the already-packed boulder_01 rock quadrant from existing foliage_atlas.tga
  * Builds airy, feathery wild grass tuft cards (no square top wall!) + low multi-tuft grass.obj (~0.42 m)
  * Builds ground-hugging wild shrub.obj mixing searsia_lucida + fern_02 fronds (no lollipop stem!)
  * Brightens & warms island_tree_02 bark so trunks are textured natural wood (never pitch black)
  * Builds a full, asymmetric billowing forest tree.obj + tree_lod1.obj + 4-species tree_impostor.tga
"""

from __future__ import annotations

import math
import pathlib
import struct
import sys

import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TEX_DIR   = pathlib.Path("/tmp/ph_tex")
OUT_DIR   = REPO_ROOT / "assets" / "foliage"


def dilate_rgb(rgb: np.ndarray, mask: np.ndarray, iters: int = 18) -> np.ndarray:
    out = rgb.copy()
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


def read_tga_rgba_topdown(path: pathlib.Path) -> np.ndarray:
    raw = path.read_bytes()
    id_len = raw[0]
    w = struct.unpack_from("<H", raw, 12)[0]
    h = struct.unpack_from("<H", raw, 14)[0]
    bpp = raw[16]
    top_origin = (raw[17] & 0x20) != 0
    px = np.frombuffer(raw, dtype=np.uint8, offset=18 + id_len).reshape((h, w, bpp // 8))
    if not top_origin:
        px = px[::-1]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = px[:, :, 2]
    rgba[:, :, 1] = px[:, :, 1]
    rgba[:, :, 2] = px[:, :, 0]
    rgba[:, :, 3] = px[:, :, 3] if bpp == 32 else 255
    return rgba


def write_tga_bgra(path: pathlib.Path, rgba_topdown: np.ndarray) -> None:
    h, w, _ = rgba_topdown.shape
    hdr = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, w, h, 32, 0x20 | 0x08)
    bgra = np.empty_like(rgba_topdown)
    bgra[:, :, 0] = rgba_topdown[:, :, 2]
    bgra[:, :, 1] = rgba_topdown[:, :, 1]
    bgra[:, :, 2] = rgba_topdown[:, :, 0]
    bgra[:, :, 3] = rgba_topdown[:, :, 3]
    with path.open("wb") as f:
        f.write(hdr)
        f.write(bgra.tobytes())


def load_src_rgba(diff_path: pathlib.Path, alpha_path: pathlib.Path | None) -> Image.Image:
    rgb = np.asarray(Image.open(diff_path).convert("RGB"), dtype=np.float32)
    if alpha_path is not None and alpha_path.is_file():
        a_arr = np.asarray(Image.open(alpha_path), dtype=np.float32)
        if a_arr.ndim == 3:
            a_arr = a_arr[:, :, 0]
        if a_arr.max() > 255.0:
            a_arr = a_arr / 65535.0 * 255.0
        rgb_d = dilate_rgb(rgb, a_arr > 24.0, iters=12)
        rgba = np.dstack([rgb_d, np.clip(a_arr, 0.0, 255.0)]).astype(np.uint8)
    else:
        rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255.0, dtype=np.float32)]).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def brighten_bark(bark_im: Image.Image) -> Image.Image:
    """Lift dark Poly Haven bark so trunks read as warm textured wood, never black silhouettes."""
    arr = np.asarray(bark_im.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.power(np.clip(arr, 0.0, 1.0), 0.78) * np.array([1.22, 1.15, 1.04], dtype=np.float32)
    arr = np.clip(arr * 255.0, 0.0, 255.0)
    rgba = np.dstack([arr, np.full(arr.shape[:2], 255.0, dtype=np.float32)]).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def compose_leaf_cluster(src_im: Image.Image, boxes: list[tuple[int, int, int, int]],
                         size: int, count: int, scale_range: tuple[float, float],
                         seed: int, radial_spread: float = 0.28,
                         tint: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Image.Image:
    rng = np.random.default_rng(seed)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sprites = [src_im.crop(b) for b in boxes]
    cx, cy = size * 0.5, size * 0.50

    for i in range(count):
        sp = sprites[int(rng.integers(0, len(sprites)))]
        ang = (i / max(count, 1)) * 2.0 * math.pi + float(rng.uniform(-0.35, 0.35))
        ring = math.sqrt((i + 0.4) / count)
        rad = ring * size * radial_spread
        px = cx + math.cos(ang) * rad
        py = cy + math.sin(ang) * rad * 0.92

        sc = float(rng.uniform(*scale_range)) * size / max(sp.width, sp.height)
        nw = max(8, int(sp.width * sc))
        nh = max(8, int(sp.height * sc))
        lsp = sp.resize((nw, nh), Image.Resampling.LANCZOS)

        arr = np.asarray(lsp, dtype=np.float32)
        shade = 0.72 + 0.34 * ring + float(rng.uniform(-0.07, 0.07))
        warm = float(rng.uniform(0.95, 1.06))
        arr[:, :, 0] = np.clip(arr[:, :, 0] * shade * warm * tint[0], 0.0, 255.0)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * shade * tint[1], 0.0, 255.0)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * shade * (2.0 - warm) * tint[2], 0.0, 255.0)
        lsp = Image.fromarray(arr.astype(np.uint8), mode="RGBA")

        rot_deg = math.degrees(-ang) - 90.0 + float(rng.uniform(-26.0, 26.0))
        rsp = lsp.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=True)
        canvas.alpha_composite(rsp, (int(px - rsp.width * 0.5), int(py - rsp.height * 0.5)))

    arr = np.asarray(canvas, dtype=np.float32)
    rgb_d = dilate_rgb(arr[:, :, :3], arr[:, :, 3] > 28.0, iters=18)
    alpha = np.clip((arr[:, :, 3] - 42.0) * 1.30, 0.0, 255.0)
    return Image.fromarray(np.dstack([rgb_d, alpha]).astype(np.uint8), mode="RGBA")


def compose_airy_grass_tile(grass_im: Image.Image, grass_boxes: list[tuple[int, int, int, int]],
                            fern_im: Image.Image, fern_boxes: list[tuple[int, int, int, int]],
                            w: int, h: int, seed: int) -> Image.Image:
    """Airy, feathery wild grass tuft with irregular organic tips (NO flat top edge or solid box)."""
    rng = np.random.default_rng(seed)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gsprites = [grass_im.crop(b) for b in grass_boxes]
    fsprites = [fern_im.crop(b) for b in fern_boxes]

    # Fan individual feathery grass tufts + delicate sprouting blades with generous sky gaps on top
    placements = [
        # (x_frac, height_frac, angle_deg, use_fern)
        (0.24, 0.42,  26.0, False),
        (0.32, 0.54,  15.0, False),
        (0.42, 0.62,   7.0, False),
        (0.50, 0.72,  -1.0, False),
        (0.58, 0.58,  -9.0, False),
        (0.68, 0.50, -17.0, False),
        (0.76, 0.39, -28.0, False),
        (0.36, 0.46,  11.0, True),
        (0.62, 0.44, -14.0, True),
    ]
    for i, (fx, sc_h, rot, is_fern) in enumerate(placements):
        sp = fsprites[i % len(fsprites)] if is_fern else gsprites[i % len(gsprites)]
        if rng.random() < 0.5:
            sp = sp.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # Keep delicate natural proportions (narrow arching blades)
        target_h = int(h * sc_h * float(rng.uniform(0.90, 1.06)))
        aspect = sp.width / max(sp.height, 1)
        if is_fern:
            target_w = max(8, int(target_h * aspect * 0.92))
        else:
            target_w = max(12, int(target_h * min(aspect, 1.35) * 0.68))
        lsp = sp.resize((target_w, target_h), Image.Resampling.LANCZOS)

        arr = np.asarray(lsp, dtype=np.float32)
        # Neutral sunlit grassy tone (allows shader to shift smoothly between verdant & safari)
        gain = np.array([1.28, 1.36, 1.10], dtype=np.float32) if not is_fern else np.array([1.05, 1.12, 0.96], dtype=np.float32)
        arr[:, :, :3] = np.clip(arr[:, :, :3] * gain, 0.0, 255.0)
        lsp = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
        rsp = lsp.rotate(rot + float(rng.uniform(-4.0, 4.0)), resample=Image.Resampling.BICUBIC, expand=True)
        # Anchor cleanly slightly above bottom with margin
        px = int(w * fx - rsp.width * 0.5)
        py = int(h - rsp.height - h * 0.02 + float(rng.uniform(0.0, h * 0.03)))
        canvas.alpha_composite(rsp, (px, max(4, py)))

    arr = np.asarray(canvas, dtype=np.float32)
    # Softly fade bottom-most 3px to alpha intact & ensure top edge has zero clipped pixels
    arr[:12, :, 3] = 0.0
    rgb_d = dilate_rgb(arr[:, :, :3], arr[:, :, 3] > 28.0, iters=18)
    alpha = np.clip((arr[:, :, 3] - 34.0) * 1.32, 0.0, 255.0)
    return Image.fromarray(np.dstack([rgb_d, alpha]).astype(np.uint8), mode="RGBA")


def compose_fern_cluster(fern_im: Image.Image, boxes: list[tuple[int, int, int, int]],
                         size: int, seed: int) -> Image.Image:
    """Delicate radial shrub/fern frond spray for ground-hugging wild bushes."""
    rng = np.random.default_rng(seed)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sprites = [fern_im.crop(b) for b in boxes]
    cx, cy = size * 0.5, size * 0.52
    for i in range(9):
        sp = sprites[i % len(sprites)]
        ang = (i / 9.0) * 2.0 * math.pi + float(rng.uniform(-0.2, 0.2))
        sc = float(rng.uniform(0.36, 0.46)) * size / max(sp.height, 1)
        nw = max(8, int(sp.width * sc))
        nh = max(8, int(sp.height * sc))
        lsp = sp.resize((nw, nh), Image.Resampling.LANCZOS)
        arr = np.asarray(lsp, dtype=np.float32)
        shade = 0.78 + 0.28 * float(rng.random())
        arr[:, :, :3] = np.clip(arr[:, :, :3] * shade * np.array([1.06, 1.12, 0.94]), 0.0, 255.0)
        lsp = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
        rsp = lsp.rotate(math.degrees(-ang) - 90.0, resample=Image.Resampling.BICUBIC, expand=True)
        rad = size * 0.16
        px = int(cx + math.cos(ang) * rad - rsp.width * 0.5)
        py = int(cy + math.sin(ang) * rad - rsp.height * 0.5)
        canvas.alpha_composite(rsp, (px, py))

    arr = np.asarray(canvas, dtype=np.float32)
    rgb_d = dilate_rgb(arr[:, :, :3], arr[:, :, 3] > 28.0, iters=18)
    alpha = np.clip((arr[:, :, 3] - 38.0) * 1.28, 0.0, 255.0)
    return Image.fromarray(np.dstack([rgb_d, alpha]).astype(np.uint8), mode="RGBA")


def uv_for_rect(u, v, rect, atlas_size=1024, pad_px=4.0):
    x, y, w, h = rect
    u0 = (x + pad_px) / atlas_size
    u1 = (x + w - pad_px) / atlas_size
    v_top = 1.0 - (y + pad_px) / atlas_size
    v_bot = 1.0 - (y + h - pad_px) / atlas_size
    return u0 + u * (u1 - u0), v_bot + v * (v_top - v_bot)


class MeshBuilder:
    def __init__(self, mat_name: str):
        self.mat_name = mat_name
        self.pos: list[tuple[float, float, float]] = []
        self.nrm: list[tuple[float, float, float]] = []
        self.uv: list[tuple[float, float]] = []
        self.idx: list[tuple[int, int, int]] = []

    def add_grass_blade_card(self, origin: np.ndarray, yaw: float, width: float, height: float,
                             tilt: float, rect):
        r = np.array([math.cos(yaw), 0.0, math.sin(yaw)], dtype=np.float32)
        fwd = np.array([-math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float32)
        base = len(self.pos)
        for fv in (0.0, 0.55, 1.0):
            lean = tilt * (fv * fv) * height
            for fu in (-0.5, 0.5):
                p = origin + r * (fu * width) + np.array([0.0, fv * height, 0.0], dtype=np.float32) + fwd * lean
                # Pure soft upward normals prevent dark half-shadowed crossed cards!
                n = np.array([r[0] * fu * 0.18, 1.0, r[2] * fu * 0.18], dtype=np.float32)
                n /= max(float(np.linalg.norm(n)), 1e-5)
                self.pos.append((float(p[0]), float(p[1]), float(p[2])))
                self.nrm.append((float(n[0]), float(n[1]), float(n[2])))
                uu, vv = uv_for_rect(0.0 if fu < 0 else 1.0, fv, rect, pad_px=4.0)
                self.uv.append((float(uu), float(vv)))
        self.idx.extend([
            (base + 0, base + 1, base + 3), (base + 0, base + 3, base + 2),
            (base + 2, base + 3, base + 5), (base + 2, base + 5, base + 4),
        ])

    def add_bough_quad(self, center: np.ndarray, right: np.ndarray, up: np.ndarray,
                       half_w: float, half_h: float, normal_bias: np.ndarray, rect):
        base = len(self.pos)
        for sx, sy, u0, v0 in ((-1.0, -1.0, 0.0, 0.0), (1.0, -1.0, 1.0, 0.0),
                               (1.0,  1.0, 1.0, 1.0), (-1.0,  1.0, 0.0, 1.0)):
            p = center + right * (sx * half_w) + up * (sy * half_h)
            n = normal_bias + right * (sx * 0.30) + up * (sy * 0.30)
            n /= max(float(np.linalg.norm(n)), 1e-5)
            self.pos.append((float(p[0]), float(p[1]), float(p[2])))
            self.nrm.append((float(n[0]), float(n[1]), float(n[2])))
            uu, vv = uv_for_rect(u0, v0, rect, pad_px=4.0)
            self.uv.append((float(uu), float(vv)))
        self.idx.extend([(base + 0, base + 1, base + 2), (base + 0, base + 2, base + 3)])

    def add_tube(self, spine: list[np.ndarray], radii: list[float], sides: int, rect):
        base = len(self.pos)
        rings = len(spine)
        for r in range(rings):
            c = spine[r]
            tang = spine[min(rings - 1, r + 1)] - spine[max(0, r - 1)]
            tl = float(np.linalg.norm(tang))
            tang = tang / tl if tl > 1e-5 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(tang[1]) < 0.92 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            u_ax = np.cross(up_ref, tang); u_ax /= max(float(np.linalg.norm(u_ax)), 1e-5)
            v_ax = np.cross(tang, u_ax)
            rad = radii[r]
            vv_raw = r / max(rings - 1, 1)
            for s in range(sides + 1):
                a = (s / sides) * 2.0 * math.pi
                d = math.cos(a) * u_ax + math.sin(a) * v_ax
                p = c + d * rad
                self.pos.append((float(p[0]), float(p[1]), float(p[2])))
                self.nrm.append((float(d[0]), float(d[1]), float(d[2])))
                uu, vv = uv_for_rect(s / sides, vv_raw, rect, pad_px=4.0)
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


def build_grass_meadow_cluster(R_GRASS):
    """Low organic multi-tuft meadow cluster (~0.42 m tall across ~1.35 m width)."""
    rng = np.random.default_rng(17)
    mb = MeshBuilder("grass_mat")
    tufts = [
        (0.00,  0.00, 0.42, 0.64),
        (0.46,  0.22, 0.36, 0.54),
        (-0.42, 0.30, 0.38, 0.58),
        (0.12, -0.44, 0.34, 0.52),
    ]
    for tx, tz, th, tw in tufts:
        origin = np.array([tx, -0.02, tz], dtype=np.float32)
        base_yaw = float(rng.uniform(0.0, math.pi))
        for k in range(3):
            yaw = base_yaw + k * (math.pi / 3.0) + float(rng.uniform(-0.18, 0.18))
            mb.add_grass_blade_card(origin, yaw, tw * float(rng.uniform(0.92, 1.08)),
                                    th * float(rng.uniform(0.88, 1.10)),
                                    tilt=float(rng.uniform(0.10, 0.24)), rect=R_GRASS)
    return [mb.to_part()]


def build_wild_shrub(R_BARK, R_SHRUB_LEAF, R_FERN):
    """Ground-hugging sprawling wild bush (~1.05 m tall, ~1.65 m wide, no bare lollipop stem)."""
    rng = np.random.default_rng(83)
    bark = MeshBuilder("bark_mat")
    leaves = MeshBuilder("leaf_mat")
    # Hidden low woody twigs inside the base
    for i in range(4):
        a = i * (math.pi * 0.5) + 0.4
        dx, dz = math.cos(a), math.sin(a)
        bark.add_tube(
            [np.array([0.0, -0.05, 0.0]), np.array([dx * 0.22, 0.24, dz * 0.22]),
             np.array([dx * 0.42, 0.52, dz * 0.42])],
            [0.045, 0.030, 0.015], 4, R_BARK)

    # 22 sprawling leaf & fern cards hugging the ground up to 1.05 m
    center = np.array([0.0, 0.36, 0.0], dtype=np.float32)
    for i in range(22):
        use_fern = (i % 3 == 0)
        rect = R_FERN if use_fern else R_SHRUB_LEAF
        phi = math.acos(1.0 - 1.55 * (i + 0.4) / 22.0) * 0.78
        theta = i * 2.399963 + float(rng.uniform(-0.22, 0.22))
        d = np.array([math.sin(phi) * math.cos(theta),
                      max(0.08, math.cos(phi) * 0.78),
                      math.sin(phi) * math.sin(theta)], dtype=np.float32)
        rad = float(rng.uniform(0.18, 0.62))
        pos = center + np.array([d[0] * rad * 1.35, d[1] * rad * 0.68, d[2] * rad * 1.35], dtype=np.float32)
        pos[1] = max(0.18, pos[1])
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        rt = np.cross(up_ref, d); rt /= max(float(np.linalg.norm(rt)), 1e-5)
        up = np.cross(d, rt)
        rot = float(rng.uniform(0.0, 2.0 * math.pi))
        cr, sr = math.cos(rot), math.sin(rot)
        r2 = cr * rt + sr * up
        u2 = -sr * rt + cr * up
        sz = float(rng.uniform(0.36, 0.50))
        leaves.add_bough_quad(pos, r2, u2, sz, sz, np.array([d[0] * 0.55, 0.85, d[2] * 0.55]), rect)
    return [bark.to_part(), leaves.to_part()]


def build_realistic_tree(R_BARK, R_TREE_LEAF, lod: int = 0, variant_mode: str = "broad", seed: int = 101):
    """Full, asymmetric billowing natural forest tree (zero 3-pom-pom lollipop gaps)."""
    rng = np.random.default_rng(seed)
    bark = MeshBuilder("bark_mat")
    leaves = MeshBuilder("leaf_mat")

    if variant_mode == "conifer":
        height = 11.0
        bark.add_tube(
            [np.array([0.0, -0.5, 0.0]), np.array([0.04, 2.8, 0.02]),
             np.array([-0.03, 6.8, -0.02]), np.array([0.0, 10.0, 0.0])],
            [0.36, 0.24, 0.13, 0.04], 7 if lod == 0 else 5, R_BARK)
        n_tiers = 8 if lod == 0 else 5
        cards_per_tier = 8 if lod == 0 else 4
        for ti in range(n_tiers):
            ft = ti / max(n_tiers - 1, 1)
            y = 2.0 + ft * 7.8
            r_tier = (1.0 - ft * 0.80) * 2.75
            sz = (1.28 - ft * 0.42) * (1.0 if lod == 0 else 1.48)
            for k in range(cards_per_tier):
                a = k * (2.0 * math.pi / cards_per_tier) + ti * 0.72 + float(rng.uniform(-0.20, 0.20))
                d = np.array([math.cos(a), 0.12, math.sin(a)], dtype=np.float32); d /= np.linalg.norm(d)
                pos = np.array([d[0] * r_tier * 0.56, y + float(rng.uniform(-0.18, 0.18)), d[2] * r_tier * 0.56], dtype=np.float32)
                rt = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float32)
                up = np.cross(rt, np.array([d[0], -0.40, d[2]], dtype=np.float32))
                up /= max(float(np.linalg.norm(up)), 1e-5)
                leaves.add_bough_quad(pos, rt, up, sz * 1.12, sz * 0.96,
                                      np.array([d[0] * 0.70, 0.65, d[2] * 0.70]), R_TREE_LEAF)
        leaves.add_bough_quad(np.array([0.0, 10.1, 0.0]), np.array([1.0, 0.0, 0.0]),
                              np.array([0.0, 1.0, 0.0]), 0.95, 1.10, np.array([0.0, 1.0, 0.0]), R_TREE_LEAF)
        return [bark.to_part(), leaves.to_part()]

    # Asymmetric billowing broadleaf / jungle / swamp canopy
    height = 10.4 if variant_mode != "jungle" else 11.6
    spread = 1.04 if variant_mode == "broad" else (1.24 if variant_mode == "jungle" else 1.28)
    trunk_top = height * (0.56 if variant_mode != "swamp" else 0.46)
    bark.add_tube(
        [np.array([0.0, -0.50, 0.0]),
         np.array([0.08, 0.55, -0.04]),
         np.array([0.14, trunk_top * 0.44, -0.06]),
         np.array([-0.05, trunk_top * 0.78, 0.06]),
         np.array([0.03, trunk_top, -0.02])],
        [0.52, 0.36, 0.28, 0.21, 0.13], 7 if lod == 0 else 5, R_BARK)

    # 7 asymmetric primary branches starting low (~2.6 m) up to ~8.2 m for a lush continuous crown
    crown_centers = [
        (np.array([0.0, trunk_top + height * 0.26, 0.0], dtype=np.float32), 1.65),
        (np.array([0.0, trunk_top + height * 0.06, 0.0], dtype=np.float32), 1.85),
    ]
    n_branches = 7 if lod == 0 else 4
    for bi in range(n_branches):
        fb = bi / max(n_branches - 1, 1)
        ang = bi * 2.399963 + 0.30 + float(rng.uniform(-0.24, 0.24))
        b_start_y = 2.6 + fb * (trunk_top - 2.3)
        reach = (float(rng.uniform(1.55, 2.75)) * (1.0 - 0.25 * fb)) * spread
        b_end = np.array([math.cos(ang) * reach,
                          b_start_y + float(rng.uniform(1.1, 2.4)) * (height / 10.4),
                          math.sin(ang) * reach], dtype=np.float32)
        b_mid = np.array([math.cos(ang) * reach * 0.52,
                          b_start_y + (b_end[1] - b_start_y) * 0.56,
                          math.sin(ang) * reach * 0.52], dtype=np.float32)
        bark.add_tube([np.array([0.0, b_start_y, 0.0], dtype=np.float32), b_mid, b_end],
                      [0.14 * (1.0 - 0.3 * fb), 0.09, 0.04], 5 if lod == 0 else 4, R_BARK)
        crown_centers.append((b_end, float(rng.uniform(1.25, 1.65))))

    cards_per_lobe = 9 if lod == 0 else 3
    card_sz_base = (1.38 if lod == 0 else 2.28) * (0.94 + 0.12 * spread)
    for li, (cc, lobe_base_r) in enumerate(crown_centers):
        lobe_r = lobe_base_r * spread
        for k in range(cards_per_lobe):
            phi = math.acos(1.0 - 1.85 * (k + 0.45) / cards_per_lobe) * 0.88
            theta = k * 2.399963 + li * 1.17 + float(rng.uniform(-0.28, 0.28))
            d = np.array([math.sin(phi) * math.cos(theta),
                          math.cos(phi) * 0.78 + 0.12,
                          math.sin(phi) * math.sin(theta)], dtype=np.float32)
            d /= max(float(np.linalg.norm(d)), 1e-5)
            rad = float(rng.uniform(0.20, 0.95)) * lobe_r
            pos = cc + np.array([d[0] * rad, d[1] * rad * 0.68, d[2] * rad], dtype=np.float32)
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
            rt = np.cross(up_ref, d); rt /= max(float(np.linalg.norm(rt)), 1e-5)
            up = np.cross(d, rt)
            rot = float(rng.uniform(0.0, 2.0 * math.pi))
            cr, sr = math.cos(rot), math.sin(rot)
            r2 = cr * rt + sr * up
            u2 = -sr * rt + cr * up
            sz = card_sz_base * float(rng.uniform(0.84, 1.24))
            nb = pos - np.array([0.0, trunk_top * 0.75, 0.0])
            nb /= max(float(np.linalg.norm(nb)), 1e-5)
            leaves.add_bough_quad(pos, r2, u2, sz, sz, nb + np.array([0.0, 0.42, 0.0]), R_TREE_LEAF)
    return [bark.to_part(), leaves.to_part()]


def normalize_parts(parts, target_height: float, center_xz: bool = True):
    all_p = np.vstack([p[1] for p in parts])
    mn, mx = all_p.min(axis=0), all_p.max(axis=0)
    sc = target_height / max(float(mx[1] - mn[1]), 1e-4)
    if center_xz:
        cx, cz = 0.5 * float(mn[0] + mx[0]), 0.5 * float(mn[2] + mx[2])
    else:
        cx, cz = 0.0, 0.0
    return [(m, np.column_stack([(p[:, 0] - cx) * sc, (p[:, 1] - mn[1]) * sc, (p[:, 2] - cz) * sc]).astype(np.float32),
             n, u, i) for m, p, n, u, i in parts]


def write_obj_and_mtl(obj_path: pathlib.Path, mtl_path: pathlib.Path, parts, mat_defs):
    mtl_path.write_text("\n".join(f"newmtl {k}\nKd {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n" for k, v in mat_defs.items()))
    with obj_path.open("w") as f:
        f.write("# Generated by scripts/fetch_polyhaven_assets.py (Poly Haven CC0)\n")
        f.write(f"mtllib {mtl_path.name}\n")
        v_off = 1
        for mname, pos, nrm, uv, idx in parts:
            f.write(f"usemtl {mname}\n")
            for p in pos:
                f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
            for t in uv:
                f.write(f"vt {t[0]:.5f} {t[1]:.5f}\n")
            for n in nrm:
                f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
            for tri in idx:
                a, b, c = int(tri[0]) + v_off, int(tri[1]) + v_off, int(tri[2]) + v_off
                f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
            v_off += len(pos)


def bake_tree_impostor_sheet(R_BARK, R_TREE_LEAF, atlas_topdown: np.ndarray, out_path: pathlib.Path, cell: int = 256):
    ah, aw, _ = atlas_topdown.shape
    sheet = np.zeros((cell, cell * 4, 4), dtype=np.uint8)
    # Neutral balanced colors so shader lush/safari zone tint blends cleanly with 3D trees
    specs = [
        ("conifer", (0.88, 0.96, 0.88), 11),
        ("broad",   (1.00, 1.02, 0.96), 101),
        ("jungle",  (0.92, 1.08, 0.90), 202),
        ("swamp",   (1.02, 0.98, 0.88), 303),
    ]
    for vi, (mode, tint, seed) in enumerate(specs):
        parts = normalize_parts(build_realistic_tree(R_BARK, R_TREE_LEAF, lod=0, variant_mode=mode, seed=seed),
                                target_height=10.4)
        all_p = np.vstack([p[1] for p in parts])
        max_r = float(np.max(np.abs(all_p[:, [0, 2]]))) * 1.05
        max_y = float(np.max(all_p[:, 1])) * 1.02
        img = np.zeros((cell, cell, 4), dtype=np.float32)
        zbuf = np.full((cell, cell), -1e9, dtype=np.float32)

        for mname, pos, nrm, uv, idx in parts:
            is_leaf = "leaf" in mname
            px = ((pos[:, 0] / max(max_r, 1e-3)) * 0.46 + 0.5) * (cell - 1)
            py = (1.0 - np.clip(pos[:, 1] / max(max_y, 1e-3), 0.0, 1.0)) * (cell - 1)
            pz = pos[:, 2]
            for tri in idx:
                i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
                x0, y0, z0 = px[i0], py[i0], pz[i0]
                x1, y1, z1 = px[i1], py[i1], pz[i1]
                x2, y2, z2 = px[i2], py[i2], pz[i2]
                minx = max(0, int(math.floor(min(x0, x1, x2))))
                maxx = min(cell - 1, int(math.ceil(max(x0, x1, x2))))
                miny = max(0, int(math.floor(min(y0, y1, y2))))
                maxy = min(cell - 1, int(math.ceil(max(y0, y1, y2))))
                denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
                if abs(denom) < 1e-4:
                    continue
                inv_d = 1.0 / denom
                gx, gy = np.meshgrid(np.arange(minx, maxx + 1, dtype=np.float32),
                                     np.arange(miny, maxy + 1, dtype=np.float32))
                w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
                w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
                if not inside.any():
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                hit = inside & (z > zbuf[miny:maxy + 1, minx:maxx + 1])
                if not hit.any():
                    continue
                u = w0[hit] * uv[i0, 0] + w1[hit] * uv[i1, 0] + w2[hit] * uv[i2, 0]
                v = w0[hit] * uv[i0, 1] + w1[hit] * uv[i1, 1] + w2[hit] * uv[i2, 1]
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
                col = tex[opaque, :3]
                if is_leaf:
                    col = np.clip(col * np.array(tint, dtype=np.float32), 0.0, 255.0)
                fy = 1.0 - ys_h.astype(np.float32) / float(cell - 1)
                depth_shade = 0.84 + 0.22 * np.clip((zh / max(max_r, 1.0)) * 0.5 + 0.5, 0.0, 1.0)
                ao_shade = (0.76 + 0.30 * fy) * depth_shade
                zbuf[ys_h, xs_h] = zh
                img[ys_h, xs_h, :3] = np.clip(col * ao_shade[:, None], 0.0, 255.0)
                img[ys_h, xs_h, 3] = 255.0

        rgb_d = dilate_rgb(img[:, :, :3], img[:, :, 3] > 128.0, iters=12)
        sheet[:, vi * cell:(vi + 1) * cell] = np.dstack([rgb_d, img[:, :, 3]]).astype(np.uint8)
        print(f"  variant {vi} ({mode:7s}): coverage={(img[:, :, 3] > 128.0).mean() * 100.0:.1f}%")

    write_tga_bgra(out_path, sheet)
    print(f"[OK] tree_impostor.tga ({cell * 4}x{cell})")


def main() -> int:
    # Reuse existing rock quadrant from assets/foliage/foliage_atlas.tga
    existing_atlas = read_tga_rgba_topdown(OUT_DIR / "foliage_atlas.tga")
    rock_tile = Image.fromarray(existing_atlas[512:1024, 0:512], mode="RGBA")

    grass_src = load_src_rgba(TEX_DIR / "grass_medium_01/textures/grass_medium_01_diff_1k.jpg",
                              TEX_DIR / "grass_medium_01/textures/alpha_1k.png")
    shrub_src = load_src_rgba(TEX_DIR / "searsia_lucida/textures/searsia_lucida_diff_1k.jpg",
                              TEX_DIR / "searsia_lucida/textures/alpha_1k.png")
    leaf_src  = load_src_rgba(TEX_DIR / "island_tree_02/textures/island_tree_02_leaves_diff_1k.jpg",
                              TEX_DIR / "island_tree_02/textures/alpha_1k.png")
    bark_src  = brighten_bark(Image.open(TEX_DIR / "island_tree_02/textures/island_tree_02_diff_1k.jpg"))
    fern_src  = load_src_rgba(TEX_DIR / "fern_02/textures/fern_02_diff_1k.jpg",
                              TEX_DIR / "fern_02/textures/alpha_1k.png")

    TREE_LEAF_BOXES = [
        (20, 24, 148, 420), (172, 24, 348, 404), (372, 36, 496, 372),
        (532, 52, 664, 372), (712, 24, 836, 424),
        (20, 648, 188, 1004), (224, 600, 364, 1024), (436, 624, 576, 1024),
    ]
    SHRUB_LEAF_BOXES = [
        (56, 80, 196, 216), (228, 76, 340, 172), (288, 140, 456, 248),
        (36, 216, 176, 400), (188, 240, 332, 404), (376, 236, 512, 388),
    ]
    GRASS_TUFT_BOXES = [
        (232, 800, 480, 916), (628, 792, 844, 884),
        (276, 936, 444, 1024), (640, 916, 760, 1024),
    ]
    FERN_BOXES = [
        (324, 28, 468, 784), (92, 116, 244, 900),
        (740, 116, 856, 852), (556, 28, 676, 512), (524, 524, 644, 980),
    ]

    R_GRASS      = (0,   0,   512, 512)
    R_TREE_LEAF  = (512, 0,   512, 512)
    R_SHRUB_LEAF = (512, 512, 256, 256)
    R_FERN       = (512, 768, 256, 256)
    R_BARK       = (768, 512, 256, 512)

    atlas_im = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    atlas_im.paste(compose_airy_grass_tile(grass_src, GRASS_TUFT_BOXES, fern_src, FERN_BOXES, 512, 512, seed=19), (0, 0))
    atlas_im.paste(compose_leaf_cluster(leaf_src, TREE_LEAF_BOXES, 512, count=38, scale_range=(0.24, 0.34),
                                        seed=41, radial_spread=0.27, tint=(1.04, 1.08, 0.96)), (512, 0))
    atlas_im.paste(rock_tile, (0, 512))
    atlas_im.paste(compose_leaf_cluster(shrub_src, SHRUB_LEAF_BOXES, 256, count=28, scale_range=(0.26, 0.38),
                                        seed=29, radial_spread=0.28, tint=(1.02, 1.06, 0.94)), (512, 512))
    atlas_im.paste(compose_fern_cluster(fern_src, FERN_BOXES, 256, seed=31), (512, 768))
    atlas_im.paste(bark_src.resize((256, 512), Image.Resampling.LANCZOS), (768, 512))

    atlas = np.asarray(atlas_im, dtype=np.uint8)
    write_tga_bgra(OUT_DIR / "foliage_atlas.tga", atlas)
    print("[OK] foliage_atlas.tga (1024x1024)")

    gparts = normalize_parts(build_grass_meadow_cluster(R_GRASS), target_height=0.42)
    write_obj_and_mtl(OUT_DIR / "grass.obj", OUT_DIR / "grass.mtl", gparts, {"grass_mat": (1.0, 1.0, 1.0)})
    print(f"[OK] grass.obj   | tris={sum(len(p[4]) for p in gparts)}")

    sparts = normalize_parts(build_wild_shrub(R_BARK, R_SHRUB_LEAF, R_FERN), target_height=1.05)
    write_obj_and_mtl(OUT_DIR / "shrub.obj", OUT_DIR / "shrub.mtl", sparts, {
        "bark_mat": (1.0, 1.0, 1.0), "leaf_mat": (1.0, 1.0, 1.0)
    })
    print(f"[OK] shrub.obj   | tris={sum(len(p[4]) for p in sparts)}")

    tparts = normalize_parts(build_realistic_tree(R_BARK, R_TREE_LEAF, lod=0, variant_mode="broad", seed=101), target_height=10.4)
    write_obj_and_mtl(OUT_DIR / "tree.obj", OUT_DIR / "tree.mtl", tparts, {
        "bark_mat": (1.0, 1.0, 1.0), "leaf_mat": (1.0, 1.0, 1.0)
    })
    print(f"[OK] tree.obj    | tris={sum(len(p[4]) for p in tparts)}")

    t1parts = normalize_parts(build_realistic_tree(R_BARK, R_TREE_LEAF, lod=1, variant_mode="broad", seed=101), target_height=10.4)
    write_obj_and_mtl(OUT_DIR / "tree_lod1.obj", OUT_DIR / "tree.mtl", t1parts, {
        "bark_mat": (1.0, 1.0, 1.0), "leaf_mat": (1.0, 1.0, 1.0)
    })
    print(f"[OK] tree_lod1   | tris={sum(len(p[4]) for p in t1parts)}")

    bake_tree_impostor_sheet(R_BARK, R_TREE_LEAF, atlas, OUT_DIR / "tree_impostor.tga", cell=256)
    return 0


if __name__ == "__main__":
    sys.exit(main())

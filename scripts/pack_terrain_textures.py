#!/usr/bin/env python3
"""
Pack 9 Poly Haven 2K PBR terrain materials from assets/terrain/raw/
into GPU-ready 2048x2048 uncompressed 32-bit BGRA .tga files in assets/terrain/packed/.

Output pairs per material {idx:02d}_{name}:
  * {idx:02d}_{name}_albedo_h.tga : RGB = sRGB albedo, A = auto-leveled height (displacement)
  * {idx:02d}_{name}_nrm_r_ao.tga : RG  = OpenGL normal XY (linear), B = roughness (linear), A = crevice AO
"""

from __future__ import annotations

import pathlib
import struct
import subprocess
import sys

SIZE = 2048
PIXELS = SIZE * SIZE

MATERIALS = [
    ("00_grass",      "grass_ground_2k.blend/textures/grass_ground",           "jpg", "png", "exr", "exr"),
    ("01_forest",     "forrest_ground_01_2k.blend/textures/forrest_ground_01", "jpg", "png", "exr", "jpg"),
    ("02_leaves",     "dry_decay_leaves_2k.blend/textures/dry_decay_leaves",   "jpg", "png", "exr", "exr"),
    ("03_mud",        "mud_forest_2k.blend/textures/mud_forest",               "jpg", "png", "exr", "exr"),
    ("04_sand",       "sand_03_2k.blend/textures/sand_03",                     "jpg", "png", "exr", "exr"),
    ("05_rock_cliff", "rock_ground_2k.blend/textures/rock_ground",             "jpg", "png", "exr", "jpg"),
    ("06_rock_scree", "rocks_ground_06_2k.blend/textures/rocks_ground_06",     "jpg", "png", "exr", "jpg"),
    ("07_rocky_soil", "rocky_terrain_02_2k.blend/textures/rocky_terrain_02",   "jpg", "png", "exr", "exr"),
    ("08_snow",       "snow_02_2k.blend/textures/snow_02",                     "jpg", "png", "exr", "jpg"),
]

AO_LUT = bytes(115 + (i * 140) // 255 for i in range(256))


def run_magick(args: list[str], expected_len: int) -> bytes:
    data = subprocess.check_output(["magick", *args])
    if len(data) != expected_len:
        raise RuntimeError(f"Expected {expected_len} bytes from magick {args}, got {len(data)}")
    return data


def write_tga_bgra(path: pathlib.Path, bgra: bytearray) -> None:
    # 18-byte TGA header: imageType=2 (uncompressed true-color), 32 bpp, bit5 (0x20)=top-left origin
    hdr = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, SIZE, SIZE, 32, 0x20 | 0x08)
    with path.open("wb") as f:
        f.write(hdr)
        f.write(bgra)


def pack_material(raw_dir: pathlib.Path, out_dir: pathlib.Path,
                  out_name: str, rel_prefix: str,
                  ext_diff: str, ext_disp: str, ext_nor: str, ext_rough: str) -> None:
    diff_path  = raw_dir / f"{rel_prefix}_diff_2k.{ext_diff}"
    disp_path  = raw_dir / f"{rel_prefix}_disp_2k.{ext_disp}"
    nor_path   = raw_dir / f"{rel_prefix}_nor_gl_2k.{ext_nor}"
    rough_path = raw_dir / f"{rel_prefix}_rough_2k.{ext_rough}"

    for p in (diff_path, disp_path, nor_path, rough_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing texture: {p}")

    diff_rgb = run_magick([str(diff_path), "-resize", f"{SIZE}x{SIZE}!", "-depth", "8", "rgb:-"], PIXELS * 3)
    disp_g   = run_magick([str(disp_path), "-alpha", "off", "-resize", f"{SIZE}x{SIZE}!",
                           "-colorspace", "Gray", "-auto-level", "-depth", "8", "gray:-"], PIXELS)
    nor_rgb  = run_magick([str(nor_path), "-resize", f"{SIZE}x{SIZE}!", "-depth", "8", "rgb:-"], PIXELS * 3)
    rough_g  = run_magick([str(rough_path), "-alpha", "off", "-resize", f"{SIZE}x{SIZE}!",
                           "-colorspace", "Gray", "-depth", "8", "gray:-"], PIXELS)

    # Layer 0: Albedo (RGB) + Height (A) -> TGA byte order B, G, R, A
    albedo_h = bytearray(PIXELS * 4)
    albedo_h[0::4] = diff_rgb[2::3]
    albedo_h[1::4] = diff_rgb[1::3]
    albedo_h[2::4] = diff_rgb[0::3]
    albedo_h[3::4] = disp_g
    write_tga_bgra(out_dir / f"{out_name}_albedo_h.tga", albedo_h)

    # Layer 1: Normal XY (RG) + Roughness (B) + Crevice AO (A) -> TGA byte order B=rough, G=nor.g, R=nor.r, A=ao
    ao_g = disp_g.translate(AO_LUT)
    nrm_r_ao = bytearray(PIXELS * 4)
    nrm_r_ao[0::4] = rough_g
    nrm_r_ao[1::4] = nor_rgb[1::3]
    nrm_r_ao[2::4] = nor_rgb[0::3]
    nrm_r_ao[3::4] = ao_g
    write_tga_bgra(out_dir / f"{out_name}_nrm_r_ao.tga", nrm_r_ao)

    # Sanity stats (sampled step 16 for speed)
    nx_mean = sum(nor_rgb[0::48]) / (PIXELS / 16) / 255.0
    ny_mean = sum(nor_rgb[1::48]) / (PIXELS / 16) / 255.0
    rg_mean = sum(rough_g[::16]) / (PIXELS / 16) / 255.0
    h_span  = max(disp_g[::16]) - min(disp_g[::16])
    print(f"[OK] {out_name:14s} | nrm=({nx_mean:.3f}, {ny_mean:.3f}) | rough_mean={rg_mean:.3f} | h_span={h_span}")


def main() -> int:
    repo = pathlib.Path(__file__).resolve().parent.parent
    raw_dir = repo / "assets" / "terrain" / "raw"
    out_dir = repo / "assets" / "terrain" / "packed"
    out_dir.mkdir(parents=True, exist_ok=True)

    for entry in MATERIALS:
        pack_material(raw_dir, out_dir, *entry)
    print(f"Packed {len(MATERIALS)} materials ({len(MATERIALS) * 2} TGA files @ {SIZE}x{SIZE}) in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

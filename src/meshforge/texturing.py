"""Turns a Claude-authored texture plan (per-zone PBR values) into albedo/roughness/metallic PNGs
using the same per-face channels as the heat map, rasterized into the UV atlas."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from .heatmap import _rasterize, compute_channels
from .mesh import Mesh
from .uv import box_unwrap

ZONES = {
    "exposed_top": lambda c: c["up_facing"] > 0.7,
    "crevice": lambda c: c["ao"] < 0.35,
    "edge_wear": lambda c: c["edge_wear"] > 0.8,
    "flat_body": lambda c: (c["curvature"] < 0.15) & (c["up_facing"] <= 0.7),
}  # later entries override earlier ones, matching heatmap.py's priority


def _bleed(img: np.ndarray, cover: np.ndarray, iters: int = 12) -> np.ndarray:
    """Extend covered texels outward (dilation) so mipmapping/filtering never pulls in black or flat-fill seams."""
    img, cover = img.copy(), cover.copy()
    for _ in range(iters):
        if cover.all():
            break
        acc = np.zeros_like(img); cnt = np.zeros(cover.shape)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                c = np.roll(cover, (dy, dx), (0, 1)); v = np.roll(img, (dy, dx), (0, 1))
                acc += np.where(c[..., None] if img.ndim == 3 else c, v, 0); cnt += c
        new = (~cover) & (cnt > 0)
        img = np.where(new[..., None] if img.ndim == 3 else new, acc / np.maximum(cnt, 1)[..., None] if img.ndim == 3 else acc / np.maximum(cnt, 1), img)
        cover |= new
    if not cover.all() and cover.any():
        img = np.where(cover[..., None] if img.ndim == 3 else cover, img, img[cover].mean(0))
    return img


def write_png(path: Path, rgb: np.ndarray) -> None:
    a = np.clip(rgb, 0, 255).astype(np.uint8)
    h, w = a.shape[:2]
    if a.ndim == 2:
        a = a[..., None]
    ct = {1: 0, 3: 2}[a.shape[2]]
    raw = b"".join(b"\0" + a[y].tobytes() for y in range(h - 1, -1, -1))  # v=0 at bottom

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def bake_plan(mesh: Mesh, plan: dict, out_dir: Path, size: int = 512) -> dict:
    if mesh.uvs is None:
        mesh = box_unwrap(mesh)
    ch = compute_channels(mesh)
    base = plan.get("base", {"color": [128, 128, 128], "roughness": 0.6, "metallic": 0.0})
    nf = len(mesh.faces)
    albedo = np.tile(np.array(base["color"], float), (nf, 1))
    rough = np.full(nf, float(base.get("roughness", 0.6)))
    metal = np.full(nf, float(base.get("metallic", 0.0)))
    for zone, rule in ZONES.items():
        z = plan.get("zones", {}).get(zone)
        if not z:
            continue
        m = rule(ch)
        if "color" in z: albedo[m] = z["color"]
        if "roughness" in z: rough[m] = z["roughness"]
        if "metallic" in z: metal[m] = z["metallic"]
    # modulate albedo by AO so cavities read darker even without a zone rule
    albedo = albedo * (0.6 + 0.4 * ch["ao"])[:, None]
    cover_all = None
    maps = {}
    for name, vals in (("albedo", albedo), ("roughness", rough * 255), ("metallic", metal * 255)):
        chans = []
        for k in range(vals.shape[1] if vals.ndim == 2 else 1):
            g, cover = _rasterize(mesh, vals[:, k] if vals.ndim == 2 else vals, size)
            chans.append(g); cover_all = cover
        img = np.stack(chans, -1) if len(chans) > 1 else chans[0]
        img = _bleed(img, cover_all)
        p = out_dir / f"{name}.png"; write_png(p, img); maps[name] = str(p)
    return maps

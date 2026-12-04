"""Turns a Claude-authored texture plan (per-zone PBR values) into albedo/roughness/metallic PNGs
using the same per-face channels as the heat map, rasterized into the UV atlas."""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

from .heatmap import _rasterize, compute_channels
from .mesh import Mesh
from .uv import unwrap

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


def height_to_normal(h: np.ndarray, valid: np.ndarray, strength: float, rms: float | None = None) -> np.ndarray:
    """Tangent-space (OpenGL, +Y up) normal map from a height image via central differences.
    rms: if given, `strength` is chosen so the RMS slope over valid texels equals it (0.2 ~ 11 degrees): resolution-independent."""
    h = _bleed(h.astype(np.float32), valid)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * h.shape[1]
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * h.shape[0]
    if rms:
        strength = rms / max(float(np.sqrt((gx[valid] ** 2 + gy[valid] ** 2).mean() / 2)), 1e-9)
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


def bake_plan(mesh: Mesh, plan: dict, out_dir: Path, size: int = 1024, seed: int = 0, extra_attrs: dict | None = None) -> dict:
    """Bake a texture plan into a full PBR set: albedo, roughness, metallic, normal, ao, height.

    plan = {"base": {color, roughness, metallic},
            "zones": {exposed_top|crevice|edge_wear|flat_body: {color, roughness, metallic}},
            "material": "wood|metal|stone|leather|fabric|plastic|painted|concrete|generic",   # procedural detail model
            "detail": {"scale": 1.0, "wear": 0.5, "dirt": 0.5, "relief": 1.0}}               # knobs, all optional
    """
    from .atlas import build_atlas, vertex_channels
    from .matlib import Ctx, shade
    if mesh.uvs is None:
        mesh = unwrap(mesh)
    size = int(min(max(size, 64), 4096))
    vc = vertex_channels(mesh, ao_rays=24 if size >= 512 else 12)
    vc = {**vc, **{k: np.asarray(v, np.float32) for k, v in (extra_attrs or {}).items()}}  # e.g. skin region masks, readable as ctx.attr[name]
    at = build_atlas(mesh, size, vc)
    d = plan.get("detail", {})
    ctx = Ctx(at.pos, at.nrm, at.uv, at.attr["ao"], at.attr["curv"], at.attr["up"], at.attr["height"], plan,
              scale=float(d.get("scale", 1.0)), wear=float(d.get("wear", 0.5)), dirt=float(d.get("dirt", 0.5)), relief=float(d.get("relief", 1.0)), seed=seed)
    ctx.attr = at.attr
    col, rough, metal, height = shade(ctx, plan.get("material", "generic"))
    ao = np.clip(at.attr["ao"], 0, 1)
    col = col * (0.55 + 0.45 * ao)[:, None]  # bake cavity darkening into albedo, keeps flat lighting from looking plastic
    maps = {}
    out_dir = Path(out_dir)
    for name, vals, ch in (("albedo", col, 3), ("roughness", rough * 255, 1), ("metallic", metal * 255, 1), ("ao", ao * 255, 1)):
        img = at.scatter(vals.astype(np.float32))
        p = out_dir / f"{name}.png"; write_png(p, img); maps[name] = str(p)
    hmap = at.scatter(height.astype(np.float32))
    p = out_dir / "height.png"; write_png(p, (np.clip((hmap - hmap[at.valid].min()) / max(np.ptp(hmap[at.valid]), 1e-6), 0, 1) * 255)); maps["height"] = str(p)
    nrm = height_to_normal(hmap, at.valid, strength=float(d.get("relief", 1.0)) * 0.6, rms=d.get("normal_rms"))
    p = out_dir / "normal.png"; write_png(p, nrm); maps["normal"] = str(p)
    return maps

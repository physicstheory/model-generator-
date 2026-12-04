"""Texturing heat maps for Claude.

Claude can't see a baked texture, but it can read and copy text. We rasterize per-texel
surface signals into the UV atlas and emit them as (a) a compact ASCII glyph grid that is
copy/pasteable and (b) JSON with named channels + auto-detected regions + suggested
material zones. Claude can use these to author procedural textures or per-region material
prompts, then feed back through apply_texture_plan.
"""
from __future__ import annotations

import numpy as np

from .mesh import Mesh
from .topology import curvature_proxy
from .uv import box_unwrap

RAMP = " .:-=+*#%@"  # low -> high

CHANNELS = ("curvature", "ao", "height", "up_facing", "edge_wear")


def _rasterize(mesh: Mesh, face_vals: np.ndarray, res: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-face value splat into a res x res grid. Sampling density adapts to each face's size in texels,
    so large faces are fully covered (no speckle) and tiny ones stay cheap."""
    grid = np.zeros((res, res)); cover = np.zeros((res, res), dtype=bool)
    uv = mesh.uvs
    e = np.maximum.reduce([np.linalg.norm(uv[:, a] - uv[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))]) * res
    ks = np.clip(np.ceil(e * 1.5).astype(int), 1, 64)
    for k in np.unique(ks):
        f = np.nonzero(ks == k)[0]
        bary = np.array([(i / k, j / k, 1 - i / k - j / k) for i in range(k + 1) for j in range(k + 1 - i)])
        pts = np.einsum("sb,fbc->fsc", bary, uv[f])
        ix = np.clip((pts[..., 0] * res).astype(int), 0, res - 1)
        iy = np.clip((pts[..., 1] * res).astype(int), 0, res - 1)
        np.maximum.at(grid, (iy, ix), np.broadcast_to(face_vals[f][:, None], ix.shape))
        cover[iy, ix] = True
    return grid, cover


def smooth_faces(mesh: Mesh, vals: np.ndarray, iters: int = 3) -> np.ndarray:
    """Face -> vertex (area weighted) -> face averaging. Removes per-triangle noise that decimated meshes produce."""
    a = mesh.face_areas()
    for _ in range(iters):
        acc = np.zeros(len(mesh.vertices)); w = np.zeros(len(mesh.vertices))
        for i in range(3):
            np.add.at(acc, mesh.faces[:, i], vals * a); np.add.at(w, mesh.faces[:, i], a)
        vals = (acc / np.maximum(w, 1e-12))[mesh.faces].mean(1)
    return vals


def compute_channels(mesh: Mesh) -> dict[str, np.ndarray]:
    """Per-face channels, each normalized to [0,1]."""
    curv_v = curvature_proxy(mesh)
    curv = curv_v[mesh.faces].mean(1)
    fn = mesh.face_normals()
    centers = mesh.vertices[mesh.faces].mean(1)
    lo, hi = mesh.bounds()
    height = (centers[:, 1] - lo[1]) / max(hi[1] - lo[1], 1e-9)
    up = np.clip(fn[:, 1], 0, 1)
    # AO proxy: low, concave (high curvature) and downward-facing areas are occluded
    ao = np.clip(1.0 - (0.5 * curv / max(curv.max(), 1e-9) + 0.25 * (1 - height) + 0.25 * (1 - np.abs(fn[:, 1]))) * 1.2, 0, 1)
    wear = np.clip(curv / max(np.percentile(curv, 95), 1e-9), 0, 1)
    sm = lambda v: np.clip(smooth_faces(mesh, v, 3), 0, 1)
    return {"curvature": sm(np.clip(curv / max(curv.max(), 1e-9), 0, 1)), "ao": sm(ao), "height": height, "up_facing": up, "edge_wear": sm(wear)}


def _glyphs(grid: np.ndarray, cover: np.ndarray) -> str:
    rows = []
    for y in range(grid.shape[0] - 1, -1, -1):  # v=1 at top, like a texture viewer
        rows.append("".join(RAMP[min(int(grid[y, x] * (len(RAMP) - 1) + 0.5), len(RAMP) - 1)] if cover[y, x] else "·" for x in range(grid.shape[1])))
    return "\n".join(rows)


def _regions(mesh: Mesh, ch: dict[str, np.ndarray], res: int) -> list[dict]:
    """Suggested material zones from simple rules on the channels (in face-count terms)."""
    areas = mesh.face_areas(); tot = areas.sum()
    rules = [
        ("exposed_top", ch["up_facing"] > 0.7, "weathering, dust, moss/snow accumulation, lighter value"),
        ("crevice", ch["ao"] < 0.35, "dirt, darkened cavity, grime, higher roughness"),
        ("edge_wear", ch["edge_wear"] > 0.8, "paint chipping, bare-metal/underlayer exposed, lower roughness"),
        ("flat_body", (ch["curvature"] < 0.15) & (ch["up_facing"] <= 0.7), "base material, large-scale variation, subtle noise"),
    ]
    out = []
    for name, mask, hint in rules:
        if mask.any():
            out.append({"zone": name, "area_fraction": round(float(areas[mask].sum() / tot), 3), "texturing_hint": hint})
    return out


def build_heatmap(mesh: Mesh, channels: list[str] | None = None, resolution: int = 32) -> dict:
    """Return a JSON-able heat map. resolution is the glyph grid size (16-64 is readable)."""
    if mesh.uvs is None:
        mesh = box_unwrap(mesh)
    chs = compute_channels(mesh)
    wanted = [c for c in (channels or CHANNELS) if c in chs]
    resolution = int(np.clip(resolution, 8, 96))
    result = {
        "format": "meshforge.heatmap/1",
        "uv_layout": mesh.meta.get("uv_layout", "custom"),
        "resolution": resolution,
        "legend": {"ramp": RAMP, "meaning": "left=low(0.0) right=high(1.0); '·' = unused UV space", "orientation": "row 0 is v=1 (top of texture)"},
        "channels": {},
        "zones": _regions(mesh, chs, resolution),
        "usage": "Each channel is a UV-space grid. Copy a grid into your reasoning, then write a texture plan: per zone give base color, roughness, metallic, and wear pattern; call apply_texture_plan with it.",
    }
    for name in wanted:
        grid, cover = _rasterize(mesh, chs[name], resolution)
        result["channels"][name] = {"ascii": _glyphs(grid, cover), "mean": round(float(chs[name].mean()), 3)}
    return result

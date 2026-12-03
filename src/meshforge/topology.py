"""Topology profiles and the pure-numpy fallback optimizer.

The production path is Blender (quad-dominant remesh + edge-flow aware decimation, see
blender_bridge.py). The fallback here keeps the service functional with no Blender:
adaptive vertex clustering that spends more triangles where curvature is high.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import Mesh


@dataclass(frozen=True)
class Profile:
    name: str
    target_tris: int
    quad_dominant: bool
    watertight: bool
    uv_islands: str
    notes: str


PROFILES: dict[str, Profile] = {
    "aaa_hero": Profile("aaa_hero", 60000, True, False, "per-material, 0.5% padding", "Hero characters/props; subdivision-friendly quads, LOD0"),
    "game_prop": Profile("game_prop", 8000, True, False, "single atlas, 2px padding", "Environment props; LOD0"),
    "mobile": Profile("mobile", 1500, False, False, "single atlas", "Mobile / low-end; triangles ok"),
    "print_3d": Profile("print_3d", 150000, False, True, "none", "Watertight, manifold, mm units, min-wall checked"),
}


def curvature_proxy(mesh: Mesh) -> np.ndarray:
    """Per-vertex curvature in [0,1]: 1 - |mean neighbour normal|. Cheap and mesh-agnostic."""
    vn = mesh.vertex_normals()
    acc = np.zeros_like(vn)
    cnt = np.zeros(len(vn))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = mesh.faces[:, i], mesh.faces[:, j]
        np.add.at(acc, a, vn[b]); np.add.at(cnt, a, 1)
        np.add.at(acc, b, vn[a]); np.add.at(cnt, b, 1)
    mean = acc / np.maximum(cnt[:, None], 1)
    return np.clip(1.0 - np.linalg.norm(mean, axis=1), 0, 1)


def decimate_cluster(mesh: Mesh, target_tris: int, iterations: int = 14) -> Mesh:
    """Curvature-adaptive vertex clustering; binary-searches the grid to hit the budget."""
    if len(mesh.faces) <= target_tris:
        return mesh
    lo_b, hi_b = mesh.bounds()
    extent = float((hi_b - lo_b).max())
    curv = curvature_proxy(mesh)
    best = mesh
    lo, hi = 4, 2048
    for _ in range(iterations):
        res = (lo + hi) // 2
        cell = extent / res
        # flat regions use coarser cells (2x), curved regions the base cell
        c = np.where(curv > 0.05, cell, cell * 2.0)[:, None]
        key = np.floor((mesh.vertices - lo_b) / c).astype(np.int64)
        key = np.hstack([key, (c[:, :1] > cell).astype(np.int64)])
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        sums = np.zeros((len(uniq), 3)); cnt = np.zeros(len(uniq))
        np.add.at(sums, inv, mesh.vertices); np.add.at(cnt, inv, 1)
        faces = inv[mesh.faces]
        ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        cand = Mesh(sums / cnt[:, None], faces[ok])
        n = len(cand.faces)
        if n > target_tris:
            hi = res - 1
        else:
            best = cand; lo = res + 1
        if lo > hi:
            break
    return best


def fix_for_print(mesh: Mesh) -> tuple[Mesh, dict]:
    """Weld, drop degenerate faces, orient outward. Hole filling is delegated to Blender."""
    m = mesh.merged_duplicates(1e-6)
    if m.volume() < 0:
        m.faces = m.faces[:, ::-1].copy()
    report = {"watertight": m.is_watertight(), "volume": m.volume(), "triangles": int(len(m.faces))}
    if not report["watertight"]:
        report["warning"] = "Mesh has open edges; run optimize_topology with engine='blender' to hole-fill/voxel-remesh."
    return m, report

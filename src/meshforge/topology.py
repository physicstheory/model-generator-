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
    "aaa_hero": Profile("aaa_hero", 150000, True, False, "per-material 2k-4k sets, 0.5% padding", "Hero characters / key assets, LOD0 (typical current-gen hero budget 100-200k tris); subdivision-friendly quads, 2k-4k PBR"),
    "aaa_prop": Profile("aaa_prop", 50000, True, False, "single 2k-4k set, 0.5% padding", "Hero props / weapons / vehicles-parts, LOD0; 2k-4k PBR with normal detail"),
    "game_prop": Profile("game_prop", 15000, True, False, "single atlas, 2px padding", "Environment props; LOD0"),
    "mobile": Profile("mobile", 2500, False, False, "single atlas", "Mobile / low-end; triangles ok"),
    "print_3d": Profile("print_3d", 300000, False, True, "none", "Watertight, manifold, mm units"),
}
LOD_RATIOS = (1.0, 0.5, 0.25, 0.1)


def subdivide(mesh: Mesh, levels: int = 1) -> Mesh:
    """Midpoint (1->4) subdivision with shared edge vertices. Preserves the shape exactly; use for hitting a triangle
    budget before detail (displacement / sculpt / normal bake) is added. Not a smoothing scheme."""
    v, f = mesh.vertices, mesh.faces
    for _ in range(levels):
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e.sort(axis=1)
        uniq, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        mid = (v[uniq[:, 0]] + v[uniq[:, 1]]) / 2
        n = len(f); m01, m12, m20 = (len(v) + inv[:n], len(v) + inv[n : 2 * n], len(v) + inv[2 * n :])
        v = np.vstack([v, mid])
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        f = np.concatenate([np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1), np.stack([m20, m12, c], 1), np.stack([m01, m12, m20], 1)])
    return Mesh(v, f, None, dict(mesh.meta))


def refine_to_budget(mesh: Mesh, target_tris: int) -> Mesh:
    """Bring a mesh to ~target_tris: subdivide up when far below the budget, cluster-decimate down when above."""
    n = len(mesh.faces)
    if n < 0.6 * target_tris:
        levels = int(np.floor(np.log(target_tris / n) / np.log(4) + 0.35))
        if levels > 0:
            mesh = subdivide(mesh, levels)
    return decimate_cluster(mesh, target_tris) if len(mesh.faces) > target_tris else mesh


def make_lods(mesh: Mesh, ratios=LOD_RATIOS) -> list[Mesh]:
    base = len(mesh.faces)
    return [mesh if r >= 1 else decimate_cluster(mesh, max(int(base * r), 64)) for r in ratios]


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

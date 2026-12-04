"""Texel-space geometry: rasterize per-vertex attributes into the UV atlas by barycentric interpolation, and
compute real (ray-marched) ambient occlusion per vertex. Materials then shade each texel from its 3D position,
normal, curvature and AO, so detail is continuous across UV seams and independent of triangle size."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import Mesh
from .topology import curvature_proxy


@dataclass
class Atlas:
    res: int
    valid: np.ndarray  # (res,res) bool, texels covered by geometry
    idx: np.ndarray  # (N,2) int  (row, col) of valid texels
    pos: np.ndarray  # (N,3) object-space position
    nrm: np.ndarray  # (N,3) unit normal
    attr: dict[str, np.ndarray]  # name -> (N,) interpolated vertex attributes
    uv: np.ndarray  # (N,2)

    def scatter(self, values: np.ndarray, fill=0.0) -> np.ndarray:
        """(N,) or (N,C) -> (res,res[,C]) image."""
        shape = (self.res, self.res) + values.shape[1:]
        out = np.full(shape, fill, dtype=np.float32)
        out[self.idx[:, 0], self.idx[:, 1]] = values
        return out


def vertex_ao(mesh: Mesh, n_rays: int = 24, grid: int = 96, seed: int = 0) -> np.ndarray:
    """Ray-marched ambient occlusion in a voxelised copy of the surface. 1 = open, 0 = fully occluded."""
    rng = np.random.default_rng(seed)
    lo, hi = mesh.bounds()
    ext = float((hi - lo).max()) * 1.05
    c = (lo + hi) / 2
    org = c - ext / 2
    vox = ext / grid
    # voxelise: dense surface samples, then dilate one cell so thin shells block rays
    areas = mesh.face_areas()
    ns = int(np.clip(areas.sum() / (vox * vox) * 3, 20000, 600000))
    f = rng.choice(len(areas), ns, p=areas / areas.sum())
    r1, r2 = rng.random(ns), rng.random(ns); s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    pts = np.einsum("nb,nbc->nc", w, mesh.vertices[mesh.faces[f]])
    occ = np.zeros((grid,) * 3, bool)
    i = np.clip(((pts - org) / vox).astype(int), 0, grid - 1)
    occ[i[:, 0], i[:, 1], i[:, 2]] = True
    d = occ.copy()
    for ax in range(3):
        d |= np.roll(occ, 1, ax) | np.roll(occ, -1, ax)
    occ = d
    n = mesh.vertex_normals()
    v = mesh.vertices
    # cosine-weighted hemisphere directions in a per-vertex frame
    t = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1, 0, 0]], [[0, 1, 0]]))
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    b = np.cross(n, t)
    hit = np.zeros(len(v))
    steps = np.arange(2.5, grid * 0.35, 1.5) * vox  # skip the first cells (self-hit), march ~35% of the scene
    for _ in range(n_rays):
        u1, u2 = rng.random(len(v)), rng.random(len(v))
        r, th = np.sqrt(u1), 2 * np.pi * u2
        dirn = t * (r * np.cos(th))[:, None] + b * (r * np.sin(th))[:, None] + n * np.sqrt(1 - u1)[:, None]
        blocked = np.zeros(len(v), bool)
        for s_ in steps:
            q = np.clip(((v + dirn * s_ - org) / vox).astype(int), 0, grid - 1)
            blocked |= occ[q[:, 0], q[:, 1], q[:, 2]]
        hit += blocked
    ao = 1.0 - hit / n_rays
    return ao


def build_atlas(mesh: Mesh, res: int, vertex_attrs: dict[str, np.ndarray], bleed: int = 8) -> Atlas:
    """Barycentric rasterisation with per-face adaptive sample density (>=2 samples per texel) plus gutter bleed."""
    uv = mesh.uvs
    n_v = mesh.vertex_normals()
    P = mesh.vertices[mesh.faces]; N = n_v[mesh.faces]
    A = {k: v[mesh.faces] for k, v in vertex_attrs.items()}
    pos = np.zeros((res, res, 3), np.float32); nrm = np.zeros((res, res, 3), np.float32)
    att = {k: np.zeros((res, res), np.float32) for k in A}
    cover = np.zeros((res, res), bool)
    e = np.maximum.reduce([np.linalg.norm(uv[:, a] - uv[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))]) * res
    ks = np.clip(np.ceil(e * 2.0).astype(int), 1, 96)
    for k in np.unique(ks):
        f = np.nonzero(ks == k)[0]
        bary = np.array([(i / k, j / k, 1 - i / k - j / k) for i in range(k + 1) for j in range(k + 1 - i)], np.float32)
        pts = np.einsum("sb,fbc->fsc", bary, uv[f])
        ix = np.clip((pts[..., 0] * res).astype(int), 0, res - 1); iy = np.clip((pts[..., 1] * res).astype(int), 0, res - 1)
        pos[iy, ix] = np.einsum("sb,fbc->fsc", bary, P[f]); nrm[iy, ix] = np.einsum("sb,fbc->fsc", bary, N[f])
        for name, a in A.items():
            att[name][iy, ix] = np.einsum("sb,fb->fs", bary, a[f])
        cover[iy, ix] = True
    # gutter bleed: extend covered texels outward so filtering/mips never sample empty texels
    c = cover.copy()
    for _ in range(bleed):
        if c.all():
            break
        acc_p = np.zeros_like(pos); acc_n = np.zeros_like(nrm); cnt = np.zeros(c.shape, np.float32)
        acc_a = {k: np.zeros_like(v) for k, v in att.items()}
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cc = np.roll(c, (dy, dx), (0, 1)).astype(np.float32)
                acc_p += np.roll(pos, (dy, dx), (0, 1)) * cc[..., None]; acc_n += np.roll(nrm, (dy, dx), (0, 1)) * cc[..., None]; cnt += cc
                for k in att:
                    acc_a[k] += np.roll(att[k], (dy, dx), (0, 1)) * cc
        new = (~c) & (cnt > 0)
        pos[new] = acc_p[new] / cnt[new][:, None]; nrm[new] = acc_n[new] / cnt[new][:, None]
        for k in att:
            att[k][new] = acc_a[k][new] / cnt[new]
        c |= new
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
    idx = np.argwhere(c)
    uvg = (idx[:, ::-1] + 0.5) / res  # (u,v) = (col,row)
    return Atlas(res, c, idx, pos[c], nrm[c], {k: v[c] for k, v in att.items()}, uvg.astype(np.float32))


def _ring_smooth(mesh: Mesh, x: np.ndarray, iters: int) -> np.ndarray:
    for _ in range(iters):
        acc = np.zeros(len(x)); cnt = np.zeros(len(x))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = mesh.faces[:, i], mesh.faces[:, j]
            np.add.at(acc, a, x[b]); np.add.at(cnt, a, 1); np.add.at(acc, b, x[a]); np.add.at(cnt, b, 1)
        x = 0.5 * x + 0.5 * acc / np.maximum(cnt, 1)
    return x


def vertex_channels(mesh: Mesh, ao_rays: int = 24) -> dict[str, np.ndarray]:
    """Per-vertex signals used by materials. Curvature and AO are smoothed over the 1-ring (more passes on dense meshes,
    where per-vertex ray noise is otherwise visible as triangle facets)."""
    lo, hi = mesh.bounds()
    iters = 1 if len(mesh.vertices) < 20000 else 3 + int(len(mesh.vertices) > 60000) * 3
    curv = _ring_smooth(mesh, curvature_proxy(mesh), iters)
    curv = np.clip(curv / max(np.percentile(curv, 98), 1e-9), 0, 1)
    n = mesh.vertex_normals()
    ao = _ring_smooth(mesh, vertex_ao(mesh, ao_rays).astype(np.float64), iters if len(mesh.vertices) >= 20000 else 0)
    return {"curv": curv.astype(np.float32), "ao": ao.astype(np.float32),
            "up": np.clip(n[:, 1], 0, 1).astype(np.float32), "height": ((mesh.vertices[:, 1] - lo[1]) / max(hi[1] - lo[1], 1e-9)).astype(np.float32)}

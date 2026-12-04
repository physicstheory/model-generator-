"""Minimal triangle/quad mesh container, primitives, IO and validation (numpy only)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray  # (V,3) float
    faces: np.ndarray  # (F,3) int triangles
    uvs: np.ndarray | None = None  # (F,3,2) per-corner UVs
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)

    # -- geometry -------------------------------------------------------
    def face_normals(self) -> np.ndarray:
        v = self.vertices[self.faces]
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(ln, 1e-12)

    def face_areas(self) -> np.ndarray:
        v = self.vertices[self.faces]
        return 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)

    def vertex_normals(self) -> np.ndarray:
        v = self.vertices[self.faces]
        fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])  # area-weighted
        out = np.zeros_like(self.vertices)
        for i in range(3):
            np.add.at(out, self.faces[:, i], fn)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)

    def bounds(self):
        return self.vertices.min(0), self.vertices.max(0)

    def volume(self) -> float:
        v = self.vertices[self.faces]
        return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)

    def edge_face_counts(self) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = {}
        for a, b, c in self.faces:
            for e in ((a, b), (b, c), (c, a)):
                k = (min(e), max(e))
                counts[k] = counts.get(k, 0) + 1
        return counts

    def is_watertight(self) -> bool:
        return len(self.faces) > 0 and all(c == 2 for c in self.edge_face_counts().values())

    def stats(self) -> dict:
        lo, hi = self.bounds()
        return {
            "vertices": int(len(self.vertices)),
            "triangles": int(len(self.faces)),
            "bounds_min": lo.round(4).tolist(),
            "bounds_max": hi.round(4).tolist(),
            "size": (hi - lo).round(4).tolist(),
            "watertight": self.is_watertight(),
            "volume": round(self.volume(), 6),
            "has_uvs": self.uvs is not None,
        }

    def normalized(self, height: float = 1.0) -> "Mesh":
        lo, hi = self.bounds()
        scale = height / max(float((hi - lo).max()), 1e-12)
        v = (self.vertices - (lo + hi) / 2) * scale
        v[:, 1] -= v[:, 1].min()  # sit on ground plane (Y up)
        return Mesh(v, self.faces.copy(), self.uvs, dict(self.meta))

    def merged_duplicates(self, tol: float = 1e-9) -> "Mesh":
        key = np.round(self.vertices / max(tol, 1e-12)).astype(np.int64)
        _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        faces = inv.reshape(-1)[self.faces]
        keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        return Mesh(self.vertices[idx], faces[keep], None, dict(self.meta))


# -- primitives -----------------------------------------------------------
def box(size=(1, 1, 1), n: int = 1) -> Mesh:
    sx, sy, sz = size
    verts, faces = [], []
    for axis in range(3):
        for sign in (-1, 1):
            u_ax, v_ax = [(1, 2), (2, 0), (0, 1)][axis]
            base = len(verts)
            for j in range(n + 1):
                for i in range(n + 1):
                    p = [0.0, 0.0, 0.0]
                    p[axis] = sign * 0.5
                    p[u_ax] = i / n - 0.5
                    p[v_ax] = j / n - 0.5
                    verts.append(p)
            for j in range(n):
                for i in range(n):
                    a = base + j * (n + 1) + i
                    b, c, d = a + 1, a + n + 1, a + n + 2
                    q = [(a, b, d), (a, d, c)] if sign * (1 if axis != 1 else 1) > 0 else [(a, d, b), (a, c, d)]
                    faces.extend(q)
    m = Mesh(np.array(verts) * np.array([sx, sy, sz]), np.array(faces)).merged_duplicates(1e-7)
    if m.volume() < 0:
        m.faces = m.faces[:, ::-1].copy()
    return m


def uv_sphere(radius=0.5, seg=24, rings=16) -> Mesh:
    verts = [[0, radius, 0]]
    for r in range(1, rings):
        th = math.pi * r / rings
        for s in range(seg):
            ph = 2 * math.pi * s / seg
            verts.append([radius * math.sin(th) * math.cos(ph), radius * math.cos(th), radius * math.sin(th) * math.sin(ph)])
    verts.append([0, -radius, 0])
    faces = []
    for s in range(seg):
        faces.append((0, 1 + (s + 1) % seg, 1 + s))
    for r in range(rings - 2):
        for s in range(seg):
            a = 1 + r * seg + s
            b = 1 + r * seg + (s + 1) % seg
            c, d = a + seg, b + seg
            faces += [(a, b, d), (a, d, c)]
    last = len(verts) - 1
    for s in range(seg):
        a = 1 + (rings - 2) * seg + s
        faces.append((last, a, 1 + (rings - 2) * seg + (s + 1) % seg))
    m = Mesh(verts, faces)
    if m.volume() < 0:
        m.faces = m.faces[:, ::-1].copy()
    return m


def cylinder(radius=0.5, height=1.0, seg=32) -> Mesh:
    verts, faces = [], []
    for y in (0.0, height):
        for s in range(seg):
            a = 2 * math.pi * s / seg
            verts.append([radius * math.cos(a), y, radius * math.sin(a)])
    verts += [[0, 0, 0], [0, height, 0]]
    bc, tc = 2 * seg, 2 * seg + 1
    for s in range(seg):
        n = (s + 1) % seg
        faces += [(s, seg + n, n), (s, seg + s, seg + n), (bc, n, s), (tc, seg + s, seg + n)]
    m = Mesh(verts, faces)
    if m.volume() < 0:
        m.faces = m.faces[:, ::-1].copy()
    return m


def torus(major=0.5, minor=0.18, seg=40, tube=16) -> Mesh:
    verts, faces = [], []
    for i in range(seg):
        u = 2 * math.pi * i / seg
        for j in range(tube):
            v = 2 * math.pi * j / tube
            r = major + minor * math.cos(v)
            verts.append([r * math.cos(u), minor * math.sin(v), r * math.sin(u)])
    for i in range(seg):
        for j in range(tube):
            a = i * tube + j
            b = ((i + 1) % seg) * tube + j
            c = ((i + 1) % seg) * tube + (j + 1) % tube
            d = i * tube + (j + 1) % tube
            faces += [(a, b, c), (a, c, d)]
    m = Mesh(verts, faces)
    if m.volume() < 0:
        m.faces = m.faces[:, ::-1].copy()
    return m


def combine(meshes: list[Mesh]) -> Mesh:
    verts, faces, off = [], [], 0
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + off)
        off += len(m.vertices)
    return Mesh(np.vstack(verts), np.vstack(faces))


# -- IO ---------------------------------------------------------------------
def write_obj(mesh: Mesh, path: str | Path) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.vertices]
    if mesh.uvs is not None:
        lines += [f"vt {u:.6f} {v:.6f}" for uv in mesh.uvs.reshape(-1, 2) for u, v in [uv]]
        for i, f in enumerate(mesh.faces):
            t = 3 * i
            lines.append(f"f {f[0]+1}/{t+1} {f[1]+1}/{t+2} {f[2]+1}/{t+3}")
    else:
        lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in mesh.faces]
    Path(path).write_text("\n".join(lines) + "\n")


def write_stl(mesh: Mesh, path: str | Path, scale_to_mm: float = 1.0) -> None:
    """Binary STL. Printing slicers expect millimetres; scale_to_mm converts model units."""
    import struct

    tri = mesh.vertices[mesh.faces] * scale_to_mm
    n = mesh.face_normals()
    with open(path, "wb") as fh:
        fh.write(b"meshforge".ljust(80, b"\0"))
        fh.write(struct.pack("<I", len(tri)))
        for nn, t in zip(n, tri):
            fh.write(struct.pack("<12fH", *nn, *t.reshape(-1), 0))


def read_obj(path: str | Path, with_uv: bool = False) -> Mesh:
    """Reads triangles/polygons (fan-triangulated). with_uv=True also returns per-corner UVs when every corner has one."""
    verts, vts, faces, fuv = [], [], [], []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            vts.append([float(x) for x in p[1:3]])
        elif p[0] == "f":
            idx = [t.split("/") for t in p[1:]]
            vi = [int(t[0]) - 1 for t in idx]
            ti = [int(t[1]) - 1 if len(t) > 1 and t[1] else -1 for t in idx]
            for k in range(1, len(vi) - 1):
                faces.append((vi[0], vi[k], vi[k + 1])); fuv.append((ti[0], ti[k], ti[k + 1]))
    m = Mesh(verts, faces)
    if with_uv and vts and fuv and min(min(f) for f in fuv) >= 0:
        m.uvs = np.array(vts)[np.array(fuv)]
    return m

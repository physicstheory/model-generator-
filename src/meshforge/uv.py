"""UV unwrapping. Fallback = dominant-axis box projection into a 3x2 atlas (per-corner UVs)."""
from __future__ import annotations

import numpy as np

from .mesh import Mesh


def box_unwrap(mesh: Mesh, padding: float = 0.01) -> Mesh:
    n = mesh.face_normals()
    axis = np.argmax(np.abs(n), axis=1)  # 0=x,1=y,2=z
    sign = (np.take_along_axis(n, axis[:, None], 1)[:, 0] > 0).astype(int)
    lo, hi = mesh.bounds()
    size = np.maximum(hi - lo, 1e-9)
    tri = mesh.vertices[mesh.faces]  # (F,3,3)
    norm = (tri - lo) / size
    uvs = np.zeros((len(mesh.faces), 3, 2))
    plane = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    cell = 1.0 / 3.0, 1.0 / 2.0
    for a in range(3):
        u_ax, v_ax = plane[a]
        for s in (0, 1):
            m = (axis == a) & (sign == s)
            if not m.any():
                continue
            u = norm[m][:, :, u_ax]; v = norm[m][:, :, v_ax]
            ox, oy = a * cell[0], s * cell[1]
            uvs[m, :, 0] = ox + padding + u * (cell[0] - 2 * padding)
            uvs[m, :, 1] = oy + padding + v * (cell[1] - 2 * padding)
    out = Mesh(mesh.vertices, mesh.faces, uvs, dict(mesh.meta))
    out.meta["uv_layout"] = "box_3x2_atlas"
    return out


def xatlas_unwrap(mesh: Mesh) -> Mesh:
    """Chart-based unwrap + atlas packing (xatlas). Keeps the ORIGINAL vertex order, so skin weights stay valid;
    only per-corner UVs are new. Far less stretch and wasted space than box projection."""
    import xatlas
    vmap, idx, uvs = xatlas.parametrize(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    out = Mesh(mesh.vertices, vmap[idx].astype(np.int64), uvs[idx].astype(np.float64), dict(mesh.meta))
    out.meta["uv_layout"] = "xatlas"
    return out


def unwrap(mesh: Mesh) -> Mesh:
    """Best available unwrap: xatlas when installed, else box projection."""
    try:
        return xatlas_unwrap(mesh)
    except ImportError:
        return box_unwrap(mesh)

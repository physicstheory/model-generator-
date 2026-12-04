"""Deterministic anatomical UV layout for the fixed human template (the template never changes topology, so this is computed once).

Faces are assigned to body-part charts by their dominant skin bone; each chart is a cylindrical (limbs, torso, neck, feet, hands)
or spherical (head) projection with the seam at the back, then charts are shelf-packed into the unit square at a uniform texel
density (head weighted up for face detail). UVs are per-corner, so vertex order and skin weights are untouched.
The marching-cubes surface fragments xatlas into ~1000 tiny charts; this gives 11 clean ones."""
from __future__ import annotations

import numpy as np

PARTS = {"head": ("Head", "Jaw"), "neck": ("Neck",), "torso": ("Hips", "Spine", "Chest", "L_Shoulder", "R_Shoulder")}
for _s in "LR":
    PARTS[f"arm_{_s}"] = (f"{_s}_UpperArm", f"{_s}_LowerArm"); PARTS[f"hand_{_s}"] = (f"{_s}_Hand", f"{_s}_HandEnd")
    PARTS[f"leg_{_s}"] = (f"{_s}_UpperLeg", f"{_s}_LowerLeg"); PARTS[f"foot_{_s}"] = (f"{_s}_Foot", f"{_s}_Toes")
DENSITY = {"head": 1.7, "neck": 1.0, "torso": 1.0, "hand_L": 1.4, "hand_R": 1.4, "foot_L": 0.8, "foot_R": 0.8}


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _cyl(P, c, a, e1, r):
    d = P - c
    a = _unit(a); e1 = _unit(e1 - e1.dot(a) * a); e2 = np.cross(a, e1)
    th = np.arctan2(d @ e2, d @ e1)
    return th, d @ a, r


def layout(vertices: np.ndarray, faces: np.ndarray, skin_idx: np.ndarray, skin_w: np.ndarray, bone_names: list[str], joints: list[dict], pad: float = 0.004) -> np.ndarray:
    V = vertices.astype(np.float64); H = {j["name"]: np.array(j["head"], np.float64) for j in joints}
    bidx = {n: i for i, n in enumerate(bone_names)}
    owner = np.array([bone_names[i] for i in skin_idx[np.arange(len(V)), np.argmax(skin_w, 1)]])
    part_of_bone = {b: p for p, bs in PARTS.items() for b in bs}
    vpart = np.array([part_of_bone.get(b, "torso") for b in owner])
    names = list(PARTS)
    fpart = np.empty(len(faces), dtype=object)
    for f, tri in enumerate(faces):  # majority vote (ties -> first)
        ps = vpart[tri]
        fpart[f] = ps[0] if ps[0] == ps[1] or ps[0] == ps[2] else (ps[1] if ps[1] == ps[2] else ps[0])
    y, z = np.array([0, 1, 0.0]), np.array([0, 0, 1.0])
    proj = {
        "torso": lambda P: _cyl(P, np.array([0, 0, 0.0]), y, z, 0.15),
        "neck": lambda P: _cyl(P, np.array([0, 0, 0.0]), y, z, 0.055),
    }
    def head(P):
        c = np.array([0, 1.63, 0.0]); d = P - c; R = np.linalg.norm(d, axis=1) + 1e-9
        return np.arctan2(d[:, 0], d[:, 2]), np.arcsin(np.clip(d[:, 1] / R, -1, 1)) * 0.1, 0.1
    proj["head"] = head
    for s in "LR":
        proj[f"arm_{s}"] = lambda P, s=s: _cyl(P, H[f"{s}_UpperArm"], H[f"{s}_Hand"] - H[f"{s}_UpperArm"], z, 0.045)
        proj[f"hand_{s}"] = lambda P, s=s: _cyl(P, H[f"{s}_Hand"], H[f"{s}_HandEnd"] - H[f"{s}_Hand"], z, 0.04)
        proj[f"leg_{s}"] = lambda P, s=s: _cyl(P, H[f"{s}_UpperLeg"], H[f"{s}_Foot"] - H[f"{s}_UpperLeg"], z, 0.07)
        proj[f"foot_{s}"] = lambda P, s=s: _cyl(P, H[f"{s}_Foot"], H[f"{s}_Toes"] - H[f"{s}_Foot"] + np.array([0, 0, 0.05]), y, 0.05)
    charts = {}
    for p in names:
        fi = np.nonzero(fpart == p)[0]
        if not len(fi):
            continue
        P = V[faces[fi]].reshape(-1, 3)
        th, v, r = proj[p](P)
        th = th.reshape(-1, 3)
        wrap = (th.max(1) - th.min(1)) > np.pi
        th = np.where(wrap[:, None] & (th < 0), th + 2 * np.pi, th)
        u = th * r
        uv = np.stack([u.reshape(-1, 3), v.reshape(-1, 3)], -1)
        dens = DENSITY.get(p, 1.0)
        lo = uv.reshape(-1, 2).min(0); hi = uv.reshape(-1, 2).max(0)
        charts[p] = (fi, (uv - lo) * dens, (hi - lo) * dens)
    order = sorted(charts, key=lambda k: -charts[k][2][1])

    def pack(s):
        x = y0 = rowh = 0.0; pos = {}
        for k in order:
            w, h = charts[k][2] * s + pad
            if x + w > 1.0:
                x, y0, rowh = 0.0, y0 + rowh, 0.0
            pos[k] = (x, y0); x += w; rowh = max(rowh, h)
        return pos, y0 + rowh
    lo_s, hi_s = 0.05, 4.0
    for _ in range(40):
        mid = (lo_s + hi_s) / 2
        pos, hgt = pack(mid)
        ok = hgt <= 1.0 and all(pos[k][0] + charts[k][2][0] * mid + pad <= 1.0 + 1e-9 for k in order)
        lo_s, hi_s = (mid, hi_s) if ok else (lo_s, mid)
    pos, _ = pack(lo_s)
    uvs = np.zeros((len(faces), 3, 2), np.float64)
    for k in order:
        fi, uv, _ = charts[k]
        uvs[fi] = uv * lo_s + np.array(pos[k]) + pad / 2
    return uvs

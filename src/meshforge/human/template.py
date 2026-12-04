"""Template human: a signed-distance-field mannequin meshed with marching cubes, with exact skeleton, landmarks,
skin weights and UVs computed ONCE. Every character is this same mesh deformed (same vertex order, UVs, weights, blendshape
basis), the same idea behind MetaHuman/SMPL-style models.

Honest scope: original procedural base body (no scans). Hands are mitten+thumb, and there are no eyes, teeth, tongue or hair.
Units: metres, Y up, +Z forward, +X = character's left, A-pose, height 1.75 m.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..mesh import Mesh

HEIGHT = 1.75
ARM_ANGLE = np.radians(38)  # A-pose: arms this far below horizontal


# -- SDF primitives -----------------------------------------------------------------------------
def sd_round_cone(p, a, b, ra, rb):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ba = b - a
    t = np.clip(((p - a) @ ba) / float(ba @ ba), 0, 1)
    c = a + t[:, None] * ba
    return np.linalg.norm(p - c, axis=1) - (ra + (rb - ra) * t)


def sd_ellipsoid(p, c, r):
    c, r = np.asarray(c, np.float32), np.asarray(r, np.float32)
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=1)
    k1 = np.linalg.norm((p - c) / (r * r), axis=1)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def _mirror(x):
    return np.array([-x[0], x[1], x[2]], np.float32)


# -- body definition (joints are exact because we build the body around them) --------------------
def joints_def() -> list[dict]:
    """name, parent, head, side. Hierarchy follows the biped template used by rigging.py plus a Jaw bone."""
    ca, sa = np.cos(ARM_ANGLE), np.sin(ARM_ANGLE)
    J = []
    add = lambda n, par, h, side="C", role="": J.append({"name": n, "parent": par, "head": [float(x) for x in h], "side": side, "role": role, "limits_deg": None})
    add("Hips", None, (0, 0.96, 0), "C", "root/pelvis")
    add("Spine", "Hips", (0, 1.06, 0.0), "C", "spine")
    add("Chest", "Spine", (0, 1.24, 0.0), "C", "chest")
    add("Neck", "Chest", (0, 1.47, 0.0), "C", "neck")
    add("Head", "Neck", (0, 1.55, -0.005), "C", "head")
    add("Jaw", "Head", (0, 1.575, 0.0), "C", "jaw")
    for sd, sg in (("L", 1), ("R", -1)):
        sh = np.array([sg * 0.19, 1.42, 0.0]); el = sh + 0.29 * np.array([sg * ca, -sa, 0]); wr = el + 0.26 * np.array([sg * ca, -sa, 0]); hd = wr + 0.17 * np.array([sg * ca, -sa, 0])
        add(f"{sd}_Shoulder", "Chest", (sg * 0.07, 1.43, 0.0), sd, "clavicle")
        add(f"{sd}_UpperArm", f"{sd}_Shoulder", sh, sd, "shoulder")
        add(f"{sd}_LowerArm", f"{sd}_UpperArm", el, sd, "elbow")
        add(f"{sd}_Hand", f"{sd}_LowerArm", wr, sd, "wrist")
        add(f"{sd}_HandEnd", f"{sd}_Hand", hd, sd, "hand tip")
        add(f"{sd}_UpperLeg", "Hips", (sg * 0.09, 0.92, 0.0), sd, "hip")
        add(f"{sd}_LowerLeg", f"{sd}_UpperLeg", (sg * 0.09, 0.50, 0.005), sd, "knee")
        add(f"{sd}_Foot", f"{sd}_LowerLeg", (sg * 0.09, 0.075, -0.01), sd, "ankle")
        add(f"{sd}_Toes", f"{sd}_Foot", (sg * 0.09, 0.03, 0.10), sd, "toes")
    return J


def _body_parts(J: dict[str, np.ndarray]):
    """(kind, args, smooth_k, bbox_margin). Built around the joint positions."""
    P = []
    ell = lambda c, r, k=0.05: P.append(("e", (c, r), k))
    cone = lambda a, b, ra, rb, k=0.04: P.append(("c", (a, b, ra, rb), k))
    ell((0, 1.62, 0.01), (0.085, 0.115, 0.10), 0.03)      # cranium
    ell((0, 1.545, 0.03), (0.070, 0.075, 0.085), 0.03)    # jaw/face lower
    cone((0, 1.47, 0.0), (0, 1.58, 0.0), 0.054, 0.050)      # neck
    ell((0, 1.34, 0.0), (0.175, 0.175, 0.105), 0.06)       # chest
    ell((0, 1.17, 0.0), (0.145, 0.15, 0.095), 0.06)        # abdomen
    ell((0, 0.97, 0.0), (0.168, 0.13, 0.108), 0.06)        # pelvis
    for s in "LR":
        sg = 1 if s == "L" else -1
        sh, el, wr, hd = (J[f"{s}_UpperArm"], J[f"{s}_LowerArm"], J[f"{s}_Hand"], J[f"{s}_HandEnd"])
        cone(J[f"{s}_Shoulder"], sh, 0.06, 0.062, 0.05)
        cone(sh, el, 0.050, 0.040, 0.04); cone(el, wr, 0.040, 0.028, 0.03)
        # mitten hand: flattened ellipsoid oriented roughly along the forearm axis (aligned via sampling a cone)
        cone(wr, hd, 0.036, 0.026, 0.02)
        cone(wr + (hd - wr) * 0.3 + np.array([0, 0, 0.02]), hd + np.array([sg * 0.02, -0.02, 0.05]), 0.012, 0.009, 0.01)  # thumb
        up, lo, ft, to = J[f"{s}_UpperLeg"], J[f"{s}_LowerLeg"], J[f"{s}_Foot"], J[f"{s}_Toes"]
        cone(up + np.array([0, 0.02, 0]), lo, 0.088, 0.058, 0.05); cone(lo, ft, 0.056, 0.038, 0.04)
        cone(ft + np.array([0, -0.03, -0.015]), to + np.array([0, 0.0, 0.055]), 0.040, 0.026, 0.03)  # foot
        ell(ft + np.array([0, -0.035, 0.03]), (0.042, 0.03, 0.085), 0.02)
    return [p for p in P if p is not None]


def _bbox(kind, args, margin):
    if kind == "e":
        c, r = np.asarray(args[0], float), np.asarray(args[1], float)
        return c - r - margin, c + r + margin
    a, b, ra, rb = np.asarray(args[0], float), np.asarray(args[1], float), args[2], args[3]
    return np.minimum(a, b) - max(ra, rb) - margin, np.maximum(a, b) + max(ra, rb) + margin


class Field:
    """Dense SDF sampler on a regular grid, built primitive-by-primitive with bounding-box culling."""
    def __init__(self, lo, hi, voxel):
        self.lo, self.voxel = np.asarray(lo, np.float32), voxel
        self.shape = tuple(np.ceil((np.asarray(hi) - self.lo) / voxel).astype(int) + 1)
        self.f = np.full(self.shape, 1.0, np.float32)

    def region(self, blo, bhi):
        i0 = np.maximum(np.floor((blo - self.lo) / self.voxel).astype(int), 0); i1 = np.minimum(np.ceil((bhi - self.lo) / self.voxel).astype(int) + 1, self.shape)
        return i0, i1

    def points(self, i0, i1):
        ax = [self.lo[k] + np.arange(i0[k], i1[k], dtype=np.float32) * self.voxel for k in range(3)]
        g = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
        return g.reshape(-1, 3), g.shape[:3]

    def apply(self, d_fn, bbox, k, mode="union"):
        i0, i1 = self.region(*bbox)
        p, sh = self.points(i0, i1)
        d = d_fn(p).reshape(sh)
        sl = tuple(slice(a, b) for a, b in zip(i0, i1))
        cur = self.f[sl]
        self.f[sl] = smin(cur, d, k) if mode == "union" else smax(cur, -d, k)

    def sample(self, p):
        """Trilinear-free nearest sampling for landmark snapping (fine at mm scale with a gradient step)."""
        i = np.clip(np.round((p - self.lo) / self.voxel).astype(int), 0, np.array(self.shape) - 1)
        return self.f[i[:, 0], i[:, 1], i[:, 2]]


def _prim_fn(kind, args):
    return (lambda p: sd_ellipsoid(p, *args)) if kind == "e" else (lambda p: sd_round_cone(p, *args))


def landmarks(field_fn) -> dict[str, np.ndarray]:
    """Face landmarks snapped onto the surface of the base head (z found by marching along +z until the SDF changes sign)."""
    def snap(x, y, z0=0.0, z1=0.20):
        zs = np.linspace(z0, z1, 400, dtype=np.float32)
        pts = np.stack([np.full_like(zs, x), np.full_like(zs, y), zs], 1)
        d = field_fn(pts)
        k = np.nonzero(d > 0)[0]
        return np.array([x, y, float(zs[k[0]] if len(k) else z1)], np.float32)
    L = {}
    for name, (x, y) in {"nose_bridge": (0, 1.640), "nose_tip": (0, 1.583), "mouth": (0, 1.558), "chin": (0, 1.510), "forehead": (0, 1.695),
                         "eye_L": (0.033, 1.646), "brow_L": (0.036, 1.668), "cheek_L": (0.055, 1.600), "corner_L": (0.027, 1.558), "alar_L": (0.016, 1.578), "jaw_L": (0.060, 1.540)}.items():
        L[name] = snap(x, y)
        if x != 0:
            L[name.replace("_L", "_R")] = snap(-x, y)
    for n, (x, y, z) in {"ear_L": (0.085, 1.625, -0.005)}.items():
        L[n] = np.array([x, y, z], np.float32); L["ear_R"] = _mirror(L[n])
    L["head_top"] = np.array([0, 1.735, 0.01], np.float32)
    return L


def build_field(voxel: float = 0.006) -> tuple[Field, dict, list[dict]]:
    J = joints_def()
    JP = {j["name"]: np.array(j["head"], np.float32) for j in J}
    parts = _body_parts(JP)
    F = Field((-0.86, -0.02, -0.16), (0.86, 1.80, 0.30), voxel)
    for kind, args, k in parts:
        F.apply(_prim_fn(kind, args), _bbox(kind, args, 0.1), k)
    # base-head query for landmark snapping (head primitives only)
    head = [p for p in parts[:2]]
    def head_fn(pts):
        d = _prim_fn(*head[0][:2])(pts)
        return smin(d, _prim_fn(*head[1][:2])(pts), 0.03)
    Lm = landmarks(head_fn)
    # facial features on top of the base head
    feat = []
    add = lambda kind, args, k, mode="union": feat.append((kind, args, k, mode))
    nb, nt = Lm["nose_bridge"], Lm["nose_tip"]
    add("c", (nb + [0, 0, 0.002], nt + [0, 0, 0.014], 0.011, 0.015), 0.012)
    for s in "LR":
        add("e", (Lm[f"alar_{s}"] + [0, 0, 0.003], (0.011, 0.010, 0.010)), 0.008)
        add("c", (Lm[f"brow_{s}"] + [-0.03 * (1 if s == "L" else -1), 0.0, 0.004], Lm[f"brow_{s}"] + [0.02 * (1 if s == "L" else -1), 0.002, 0.004], 0.0095, 0.0085), 0.01)
        add("e", (Lm[f"ear_{s}"], (0.011, 0.032, 0.020)), 0.01)
        add("e", (Lm[f"cheek_{s}"] + [0, 0, 0.0], (0.026, 0.024, 0.016)), 0.02)
    m = Lm["mouth"]
    add("c", (Lm["corner_L"] + [0, 0.005, 0.001], m + [0, 0.008, 0.007], 0.0075, 0.0085), 0.006)
    add("c", (Lm["corner_R"] + [0, 0.005, 0.001], m + [0, 0.008, 0.007], 0.0075, 0.0085), 0.006)
    add("c", (Lm["corner_L"] + [0, -0.004, 0.001], m + [0, -0.010, 0.007], 0.0085, 0.010), 0.006)
    add("c", (Lm["corner_R"] + [0, -0.004, 0.001], m + [0, -0.010, 0.007], 0.0085, 0.010), 0.006)
    add("e", (Lm["chin"] + [0, 0.012, -0.012], (0.026, 0.022, 0.024)), 0.015)
    for kind, args, k, mode in feat:
        F.apply(_prim_fn(kind, args), _bbox(kind, args, 0.06), k, mode)
    # carve eye sockets and the mouth line
    for s in "LR":
        e = Lm[f"eye_{s}"]
        F.apply(lambda p, e=e: np.linalg.norm(p - (e + [0, 0, 0.002]), axis=1) - 0.016, _bbox("e", (e, (0.016,) * 3), 0.02), 0.006, "sub")
    F.apply(lambda p: sd_round_cone(p, m + [-0.024, 0.0, 0.001], m + [0.024, 0.0, 0.001], 0.0022, 0.0022), _bbox("e", (m, (0.03, 0.01, 0.03)), 0.02), 0.002, "sub")
    return F, Lm, J


class Template:
    """Everything fixed across characters."""
    def __init__(self, mesh: Mesh, landmarks_: dict, joints: list[dict], weights: tuple, voxel: float):
        self.mesh, self.landmarks, self.joints, self.voxel = mesh, landmarks_, joints, voxel
        self.skin_idx, self.skin_w, self.bone_names = weights


def build_template(voxel: float = 0.006, cache: str | Path | None = None, uv: bool = True) -> Template:
    from skimage.measure import marching_cubes
    from .. import rigging
    cache = Path(cache) if cache else None
    if cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        m = Mesh(z["v"], z["f"], z["uv"] if "uv" in z.files and z["uv"].size else None)
        return Template(m, z["lm"].item(), z["joints"].tolist(), (z["sidx"], z["sw"], [str(n) for n in z["names"]]), float(z["voxel"]))
    F, Lm, J = build_field(voxel)
    v, f, _, _ = marching_cubes(F.f, 0.0, spacing=(voxel,) * 3)
    v = v + F.lo
    m = Mesh(v, f)
    if m.volume() < 0:
        m.faces = m.faces[:, ::-1].copy()
    # tail = child head (reuse rigging helper), then side-aware skin weights
    bp = {"archetype": "biped", "joints": rigging._finish(J), "skinning": {"max_influences": 4, "falloff_power": 3.0}}
    # rigging._finish expects names/parents; heads already defined
    idx, w, names = rigging.skin_weights(m, bp)
    if uv:
        from .uvlayout import layout
        m = Mesh(m.vertices, m.faces, layout(m.vertices, m.faces, idx, w, names, bp["joints"]))
        m.meta["uv_layout"] = "anatomical_charts"
    t = Template(m, Lm, bp["joints"], (idx, w, names), voxel)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, v=m.vertices, f=m.faces, uv=m.uvs if m.uvs is not None else np.zeros(0), lm=np.array(Lm, dtype=object), joints=np.array(bp["joints"], dtype=object), sidx=idx, sw=w, names=np.array(names), voxel=voxel)
    return t


def default_template(voxel: float = 0.006) -> Template:
    d = Path(os.environ.get("MESHFORGE_DATA", "meshforge_data")) / "human"
    return build_template(voxel, d / f"template_v2_{int(voxel * 1000)}mm.npz")

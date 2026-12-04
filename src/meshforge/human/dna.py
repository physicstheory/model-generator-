"""Character DNA: a compact parameter vector that deforms the fixed template into a specific person (MetaHuman-style).

  DNA (N standardised params, ~N(0,1) in the population, clipped to +-3)
    -> linear blendshape fields (face + body, evaluated at any point, so joints move with the surface)
    -> proportion LBS (per-bone scale along an axis: leg/arm/torso/neck length, shoulder/hip width, hand/foot size)
    -> ground + height scale
  Also: expression blendshapes (jaw open, smile, ...), appearance (skin/brow/stubble), macro controls (sex, age, weight,
  muscle, height) that expand to the micro params, and `fit_measurements` for building a character from tape measurements.

Honest scope: the blendshape basis is hand-authored procedural (no scan statistics), so the population is a plausible
stylised one, not a statistical model of real people.
"""
from __future__ import annotations

import numpy as np

from .template import Template

# -- parameters ---------------------------------------------------------------------------------
FACE = ["head_width", "head_depth", "skull_height", "forehead_slope", "face_width", "cheek_fullness", "jaw_width", "chin_length",
        "chin_prominence", "nose_length", "nose_width", "nose_bridge", "nose_tip_up", "lip_fullness", "mouth_width", "mouth_height",
        "eye_size", "eye_spacing", "eye_height", "eye_tilt", "brow_height", "brow_depth", "ear_size", "ear_out", "neck_thickness"]
BODY = ["height", "leg_length", "arm_length", "torso_length", "neck_length", "shoulder_width", "chest_width", "hip_width",
        "hand_size", "foot_size", "weight", "muscle"]
PARAMS = FACE + BODY
N_PARAMS = len(PARAMS)
PIDX = {n: i for i, n in enumerate(PARAMS)}
CLIP = 3.0

MACROS = ["sex", "age", "weight", "muscle", "height"]  # sex: -1 feminine .. +1 masculine; others ~N(0,1)
_MACRO_MAP = {
    "sex": {"shoulder_width": .9, "hip_width": -.9, "jaw_width": .7, "brow_depth": .8, "brow_height": -.4, "chin_prominence": .4, "lip_fullness": -.5, "eye_size": -.3,
            "neck_thickness": .8, "nose_length": .3, "height": .8, "muscle": .3, "chest_width": .5, "cheek_fullness": -.2, "ear_size": .2, "head_width": .3},
    "age": {"nose_length": .5, "ear_size": .5, "brow_height": -.4, "eye_size": -.3, "lip_fullness": -.6, "cheek_fullness": -.4, "weight": .3, "muscle": -.3, "height": -.2, "nose_tip_up": -.4},
    "weight": {"weight": 1.0, "cheek_fullness": .6, "neck_thickness": .5, "hip_width": .3, "chest_width": .3, "jaw_width": .2, "face_width": .3},
    "muscle": {"muscle": 1.0, "shoulder_width": .3, "neck_thickness": .4, "chest_width": .4, "weight": -.2},
    "height": {"height": 1.0, "leg_length": .45, "arm_length": .35, "torso_length": .2},
}
MACRO_M = np.zeros((N_PARAMS, len(MACROS)), np.float32)
for j, mname in enumerate(MACROS):
    for k, v in _MACRO_MAP[mname].items():
        MACRO_M[PIDX[k], j] = v


def micro_from_macros(macros: dict | np.ndarray) -> np.ndarray:
    m = np.array([macros.get(k, 0.0) for k in MACROS], np.float32) if isinstance(macros, dict) else np.asarray(macros, np.float32)
    return MACRO_M @ m


def sample_dna(rng: np.random.Generator, indep: float = 0.6) -> tuple[np.ndarray, np.ndarray, dict]:
    """(dna, macros, appearance) — macros drive correlated structure, independent noise adds individuality."""
    macros = rng.standard_normal(len(MACROS)).astype(np.float32)
    macros[0] = float(rng.choice([-1.0, 1.0]) * np.clip(abs(rng.normal(0.85, 0.25)), 0.2, 1.3))
    dna = micro_from_macros(macros) + indep * rng.standard_normal(N_PARAMS).astype(np.float32)
    dna = np.clip(dna, -CLIP, CLIP).astype(np.float32)
    return dna, macros, sample_appearance(rng, macros)


def dna_dict(dna) -> dict:
    return {n: round(float(v), 4) for n, v in zip(PARAMS, np.asarray(dna))}


def dna_from_dict(d: dict) -> np.ndarray:
    v = np.zeros(N_PARAMS, np.float32)
    for k, x in d.items():
        if k in PIDX:
            v[PIDX[k]] = float(x)
    return np.clip(v, -CLIP, CLIP)


# -- appearance (texture-level, not geometry) -----------------------------------------------------
def sample_appearance(rng: np.random.Generator, macros=None) -> dict:
    sex = float(macros[0]) if macros is not None else 0.0
    age = float(macros[1]) if macros is not None else 0.0
    return {"melanin": float(rng.uniform(0, 1)), "redness": float(rng.uniform(.1, .7)), "freckles": float(max(0, rng.normal(0.1, 0.3))),
            "stubble": float(np.clip(rng.uniform(0, 1) * (1 if sex > 0 and rng.random() < 0.45 else 0), 0, 1)),
            "age": float(np.clip(0.5 + 0.28 * age + 0.08 * rng.standard_normal(), 0, 1)), "oil": float(rng.uniform(.2, .8)),
            "hair_melanin": float(rng.uniform(0, 1)), "lip_color": float(rng.uniform(0, 1))}


def skin_plan(app: dict, seed: int = 0) -> dict:
    """Texture plan for `bake_plan(material='skin')` from appearance params."""
    mel = float(np.clip(app.get("melanin", 0.4), 0, 1))
    light, dark = np.array([236, 196, 172], np.float32), np.array([98, 62, 44], np.float32)
    tone = light + (dark - light) * mel ** 0.9
    hair = np.clip(app.get("hair_melanin", 0.5), 0, 1)
    brow = np.array([205, 170, 120], np.float32) * (1 - hair) ** 1.5 + np.array([28, 20, 16], np.float32) * (1 - (1 - hair) ** 1.5)
    lip = tone * (np.array([0.86, 0.58, 0.60], np.float32) if app.get("lip_color", 0.5) < 0.6 else np.array([0.78, 0.46, 0.52], np.float32))
    return {"material": "skin", "base": {"color": [float(x) for x in tone], "roughness": 0.5, "metallic": 0.0},
            "skin": {"tone": [float(x) for x in tone], "redness": app.get("redness", 0.35), "freckles": app.get("freckles", 0.0) * (1 - 0.5 * mel),
                     "stubble": app.get("stubble", 0.0), "age": app.get("age", 0.3), "oil": app.get("oil", 0.5), "lip": [float(x) for x in lip],
                     "brow": [float(x) for x in brow]},
            "detail": {"scale": 1.0, "wear": 0.0, "dirt": 0.0, "relief": 1.0, "normal_rms": 0.16}}


# -- field helpers --------------------------------------------------------------------------------
def _g(P, c, r):
    return np.exp(-np.sum(((P - np.asarray(c, np.float32)) / np.asarray(r, np.float32)) ** 2, axis=1)).astype(np.float32)


def _mir(c):
    c = np.asarray(c, np.float32).copy(); c[0] = -c[0]; return c


def _g2(P, c, r):
    return np.maximum(_g(P, c, r), _g(P, _mir(c), r))


def _sx(P):
    return np.tanh(P[:, 0] / 0.012).astype(np.float32)


def _ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


class Rigged:
    """Template + analytic deformation fields."""
    def __init__(self, tpl: Template):
        self.tpl = tpl
        L = tpl.landmarks
        self.L = {k: np.asarray(v, np.float32) for k, v in L.items()}
        self.fields = self._build_fields()
        self.exprs = self._build_exprs()
        self.names = tpl.bone_names
        self.bidx = {n: i for i, n in enumerate(self.names)}
        self.rest_heads = np.array([j["head"] for j in tpl.joints], np.float32)
        self.jnames = [j["name"] for j in tpl.joints]
        self.parent = [self.jnames.index(j["parent"]) if j["parent"] else -1 for j in tpl.joints]
        assert self.jnames == list(self.names), "skin weight bone order must equal joint order"

    # -- linear fields: f(P, N) -> displacement per unit param ----------------------------------------
    def _build_fields(self):
        L = self.L
        F = {}
        def head(P): return _ramp(P[:, 1], 1.49, 1.54)
        F["head_width"] = lambda P, N: np.stack([P[:, 0] * 0.06 * head(P), 0 * P[:, 0], 0 * P[:, 0]], 1)
        F["head_depth"] = lambda P, N: np.stack([0 * P[:, 0], 0 * P[:, 0], (P[:, 2] - 0.0) * 0.07 * head(P)], 1)
        F["skull_height"] = lambda P, N: np.stack([0 * P[:, 0], (P[:, 1] - 1.58) * 0.06 * _ramp(P[:, 1], 1.58, 1.64), 0 * P[:, 0]], 1)
        def v3(x, y, z): return np.stack([x, y, z], 1)
        def zero(P): return np.zeros(len(P), np.float32)
        F["forehead_slope"] = lambda P, N: v3(zero(P), zero(P), 0.007 * _g(P, L["forehead"], (0.07, 0.04, 0.06)))
        F["face_width"] = lambda P, N: v3(_sx(P) * 0.006 * _g2(P, L["cheek_L"], (0.04, 0.045, 0.05)), zero(P), zero(P))
        F["cheek_fullness"] = lambda P, N: v3(_sx(P) * 0.003 * _g2(P, L["cheek_L"], (0.04, 0.035, 0.04)), zero(P), 0.005 * _g2(P, L["cheek_L"], (0.04, 0.035, 0.04)))
        F["jaw_width"] = lambda P, N: v3(_sx(P) * 0.007 * _g2(P, L["jaw_L"], (0.035, 0.03, 0.05)), zero(P), zero(P))
        F["chin_length"] = lambda P, N: v3(zero(P), -0.009 * _g(P, L["chin"], (0.05, 0.03, 0.05)) * (P[:, 1] < 1.56), zero(P))
        F["chin_prominence"] = lambda P, N: v3(zero(P), zero(P), 0.008 * _g(P, L["chin"], (0.04, 0.03, 0.04)))
        F["nose_length"] = lambda P, N: v3(zero(P), zero(P), 0.008 * _g(P, L["nose_tip"], (0.025, 0.025, 0.03)))
        F["nose_width"] = lambda P, N: v3(_sx(P) * 0.0045 * _g2(P, L["alar_L"], (0.02, 0.02, 0.02)), zero(P), zero(P))
        F["nose_bridge"] = lambda P, N: v3(zero(P), zero(P), 0.005 * _g(P, L["nose_bridge"], (0.02, 0.03, 0.03)))
        F["nose_tip_up"] = lambda P, N: v3(zero(P), 0.004 * _g(P, L["nose_tip"], (0.02, 0.02, 0.02)), zero(P))
        F["lip_fullness"] = lambda P, N: v3(zero(P), np.sign(P[:, 1] - L["mouth"][1]) * 0.0022 * _g(P, L["mouth"], (0.035, 0.014, 0.03)), 0.004 * _g(P, L["mouth"], (0.035, 0.016, 0.03)))
        F["mouth_width"] = lambda P, N: v3(P[:, 0] * 0.14 * _g(P, L["mouth"], (0.05, 0.02, 0.05)), zero(P), zero(P))
        F["mouth_height"] = lambda P, N: v3(zero(P), 0.006 * _g(P, L["mouth"], (0.04, 0.02, 0.04)), zero(P))
        F["eye_size"] = lambda P, N: (P - L["eye_L"]) * 0.22 * _g2(P, L["eye_L"], (0.022, 0.018, 0.03))[:, None] * np.array([1, 1, 0], np.float32)
        F["eye_spacing"] = lambda P, N: v3(_sx(P) * 0.004 * _g2(P, L["eye_L"], (0.03, 0.025, 0.04)), zero(P), zero(P))
        F["eye_height"] = lambda P, N: v3(zero(P), 0.004 * _g2(P, L["eye_L"], (0.03, 0.025, 0.04)), zero(P))
        F["eye_tilt"] = lambda P, N: v3(zero(P), (np.abs(P[:, 0]) - 0.033) * 0.25 * _g2(P, L["eye_L"], (0.03, 0.025, 0.04)), zero(P))
        F["brow_height"] = lambda P, N: v3(zero(P), 0.005 * _g2(P, L["brow_L"], (0.04, 0.018, 0.03)), zero(P))
        F["brow_depth"] = lambda P, N: v3(zero(P), zero(P), 0.005 * _g2(P, L["brow_L"], (0.045, 0.02, 0.03)))
        ear_c = L["ear_L"]
        def ear_size(P, N):
            c = np.where((P[:, 0] >= 0)[:, None], ear_c, _mir(ear_c))
            return (P - c) * 0.25 * _g2(P, ear_c, (0.035, 0.05, 0.04))[:, None]
        F["ear_size"] = ear_size
        F["ear_out"] = lambda P, N: v3(_sx(P) * 0.008 * _g2(P, ear_c, (0.03, 0.05, 0.04)), zero(P), zero(P))
        def neck(P, N):
            m = _g(P, (0, 1.47, 0.0), (1, 0.05, 1)) * (P[:, 1] < 1.55)
            return v3(P[:, 0] * 0.12 * m, zero(P), P[:, 2] * 0.12 * m)
        F["neck_thickness"] = neck
        # body (normal-driven so they bulge outward from the surface)
        def bodym(P):
            return (_ramp(P[:, 1], 0.08, 0.2) * (1 - 0.8 * _ramp(P[:, 1], 1.5, 1.56)) * (1 - _ramp(np.abs(P[:, 0]), 0.62, 0.74))).astype(np.float32)
        def weight(P, N):
            belly = _g(P, (0, 1.10, 0.06), (0.22, 0.14, 0.2)); hips = _g2(P, (0.1, 0.85, 0.0), (0.13, 0.2, 0.13)); chest = _g(P, (0, 1.30, 0.05), (0.2, 0.1, 0.15))
            return N * (0.018 * (0.4 * bodym(P) + 1.3 * belly + 0.9 * hips + 0.3 * chest) + 0.006 * _g2(P, L["cheek_L"], (0.06, 0.05, 0.06)))[:, None]
        def muscle(P, N):
            m = (_g2(P, (0.20, 1.40, 0.0), (0.08, 0.07, 0.08)) + _g2(P, (0.30, 1.30, 0.0), (0.1, 0.08, 0.06)) + _g2(P, (0.08, 1.33, 0.07), (0.1, 0.08, 0.08))
                 + _g2(P, (0.1, 0.75, 0.0), (0.07, 0.2, 0.07)) + _g2(P, (0.09, 0.32, -0.03), (0.06, 0.12, 0.06)) + _g(P, (0, 1.30, -0.08), (0.2, 0.12, 0.06)))
            return N * (0.010 * np.clip(m, 0, 1.6))[:, None]
        F["weight"] = weight; F["muscle"] = muscle
        return {k: v for k, v in F.items() if k in FACE or k in ("weight", "muscle")}

    # -- expressions (rest-space deltas, metres) -----------------------------------------------------------
    def _build_exprs(self):
        L = self.L
        def z(P): return np.zeros(len(P), np.float32)
        def v3(x, y, zz): return np.stack([x, y, zz], 1)
        E = {}
        jp = np.array([0, 1.60, -0.02], np.float32)
        def jaw(P):
            w = _ramp(L["mouth"][1] + 0.004 - P[:, 1], 0.0, 0.012) * _ramp(P[:, 2], -0.04, 0.0) * _ramp(P[:, 1], 1.46, 1.50) * (1 - _ramp(np.abs(P[:, 0]), 0.07, 0.1))
            th = 0.24
            y, zz = P[:, 1] - jp[1], P[:, 2] - jp[2]
            ny = y * np.cos(th) + zz * np.sin(th); nz = -y * np.sin(th) + zz * np.cos(th)
            return v3(z(P), (ny - y) * w, (nz - zz) * w)
        E["jawOpen"] = jaw
        c = lambda P: _g2(P, L["corner_L"], (0.022, 0.016, 0.025))
        E["mouthSmile"] = lambda P: v3(_sx(P) * 0.009 * c(P), 0.008 * c(P) + 0.003 * _g2(P, L["cheek_L"], (0.04, 0.03, 0.04)), 0.002 * c(P))
        E["mouthFrown"] = lambda P: v3(-_sx(P) * 0.002 * c(P), -0.007 * c(P), z(P))
        b = lambda P: _g2(P, L["brow_L"], (0.045, 0.02, 0.03))
        E["browUp"] = lambda P: v3(z(P), 0.008 * b(P) + 0.003 * _g(P, L["forehead"], (0.06, 0.04, 0.05)), z(P))
        E["browDown"] = lambda P: v3(-_sx(P) * 0.005 * b(P), -0.005 * b(P), 0.002 * b(P))
        E["mouthPucker"] = lambda P: v3(-_sx(P) * 0.010 * _g(P, L["mouth"], (0.04, 0.02, 0.04)), z(P), 0.007 * _g(P, L["mouth"], (0.03, 0.02, 0.03)))
        E["cheekPuff"] = lambda P: v3(_sx(P) * 0.004 * _g2(P, L["cheek_L"], (0.045, 0.035, 0.045)), z(P), 0.009 * _g2(P, L["cheek_L"], (0.045, 0.035, 0.045)))
        E["noseSneer"] = lambda P: v3(z(P), 0.005 * _g2(P, L["alar_L"], (0.02, 0.02, 0.02)) + 0.003 * _g(P, L["mouth"] + np.array([0, 0.012, 0], np.float32), (0.03, 0.01, 0.03)), z(P))
        return E

    # -- evaluate --------------------------------------------------------------------------------------
    def blend(self, P: np.ndarray, N: np.ndarray | None, dna: np.ndarray) -> np.ndarray:
        N = np.zeros_like(P) if N is None else N
        out = P.copy()
        for k, f in self.fields.items():
            a = float(dna[PIDX[k]])
            if abs(a) > 1e-6:
                out = out + a * f(P, N)
        return out

    def _bone_specs(self, dna: np.ndarray) -> dict[str, list]:
        d = lambda k: float(dna[PIDX[k]])
        S: dict[str, list] = {}
        y, x = np.array([0, 1, 0], np.float32), np.array([1, 0, 0], np.float32)
        add = lambda b, ax, k: S.setdefault(b, []).append((ax, k))
        for b in ("L_UpperLeg", "R_UpperLeg", "L_LowerLeg", "R_LowerLeg"):
            add(b, y, 0.05 * d("leg_length"))
        for b in ("Spine", "Chest"):
            add(b, y, 0.06 * d("torso_length"))
        add("Neck", y, 0.12 * d("neck_length"))
        for sd in "LR":
            heads = {j["name"]: np.array(j["head"], np.float32) for j in self.tpl.joints}
            for b, nxt in ((f"{sd}_UpperArm", f"{sd}_LowerArm"), (f"{sd}_LowerArm", f"{sd}_Hand")):
                ax = heads[nxt] - heads[b]; add(b, ax / np.linalg.norm(ax), 0.06 * d("arm_length"))
            add(f"{sd}_Shoulder", x, 0.30 * d("shoulder_width"))
            add(f"{sd}_Hand", None, 0.10 * d("hand_size")); add(f"{sd}_HandEnd", None, 0.10 * d("hand_size"))
            add(f"{sd}_Foot", None, 0.07 * d("foot_size")); add(f"{sd}_Toes", None, 0.07 * d("foot_size"))
        add("Hips", x, 0.07 * d("hip_width"))
        add("Chest", x, 0.06 * d("chest_width"))
        return S

    def deform(self, dna: np.ndarray, with_normals: bool = True) -> dict:
        dna = np.clip(np.asarray(dna, np.float32), -CLIP, CLIP)
        m = self.tpl.mesh
        V0 = m.vertices.astype(np.float32); N0 = m.vertex_normals().astype(np.float32) if with_normals else None
        V1 = self.blend(V0, N0, dna)
        H1 = self.blend(self.rest_heads, None, dna)
        # proportion LBS
        specs = self._bone_specs(dna)
        nb = len(self.jnames)
        Sm = np.tile(np.eye(3, dtype=np.float32), (nb, 1, 1))
        for b, lst in specs.items():
            i = self.bidx[b]
            for ax, k in lst:
                Sm[i] = Sm[i] + (k * (np.outer(ax, ax) if ax is not None else np.eye(3))).astype(np.float32)
        Hn = H1.copy()
        for i in range(nb):  # joints are ordered parent-first
            p = self.parent[i]
            if p >= 0:
                Hn[i] = Hn[p] + Sm[p] @ (H1[i] - H1[p])
        idx, w = self.tpl.skin_idx, self.tpl.skin_w
        V2 = np.zeros_like(V1)
        for k in range(idx.shape[1]):
            b = idx[:, k]
            rel = V1 - H1[b]
            V2 += w[:, k:k + 1] * (Hn[b] + np.einsum("vij,vj->vi", Sm[b], rel))
        # ground the feet and apply overall height
        dy = -float(V2[:, 1].min())
        V2[:, 1] += dy; Hn[:, 1] += dy
        s = 1.0 + 0.045 * float(dna[PIDX["height"]])
        V2 *= s; Hn *= s
        return {"vertices": V2, "heads": Hn, "scale": s, "ground": dy}

    def expression_deltas(self, scale: float = 1.0) -> dict[str, np.ndarray]:
        V0 = self.tpl.mesh.vertices.astype(np.float32)
        out = {}
        for k, f in self.exprs.items():
            d = f(V0).astype(np.float32) * scale
            if np.abs(d).max() > 1e-7:
                out[k] = d
        return out


# -- measurements ---------------------------------------------------------------------------------------
MEASURES = ["height", "shoulder_width", "chest_width", "waist_width", "hip_width", "leg_length", "arm_span", "head_width", "head_height", "jaw_width", "torso_depth"]


def measure(R: Rigged, verts: np.ndarray, heads: np.ndarray) -> dict:
    v = verts
    def width(y0, y1, axis=0, region=None):
        m = (v[:, 1] >= y0) & (v[:, 1] <= y1)
        if region is not None:
            m &= region
        return float(np.ptp(v[m, axis])) if m.sum() > 3 else 0.0
    H = float(v[:, 1].max())
    J = {n: heads[i] for i, n in enumerate(R.jnames)}
    hipy, chy = J["Hips"][1], J["Chest"][1]
    torso = np.abs(v[:, 0]) < 0.25
    return {"height": H, "shoulder_width": float(np.linalg.norm(J["L_UpperArm"] - J["R_UpperArm"])),
            "chest_width": width(chy - 0.02, chy + 0.06, 0, torso), "waist_width": width(hipy + 0.08, hipy + 0.14, 0, torso),
            "hip_width": width(hipy - 0.12, hipy - 0.04, 0, torso), "leg_length": float(J["Hips"][1] - J["L_Foot"][1]),
            "arm_span": float(np.ptp(v[v[:, 1] > 0.85][:, 0])), "head_width": width(J["Head"][1] + 0.06, J["Head"][1] + 0.12, 0, np.abs(v[:, 0]) < 0.12),
            "head_height": float(H - J["Neck"][1]), "jaw_width": width(J["Head"][1] - 0.03, J["Head"][1], 0, np.abs(v[:, 0]) < 0.1),
            "torso_depth": width(chy - 0.02, chy + 0.06, 2, torso)}


def _measure_vec(R, dna):
    d = R.deform(dna, with_normals=True)
    m = measure(R, d["vertices"], d["heads"])
    return np.array([m[k] for k in MEASURES], np.float64)


def fit_measurements(R: Rigged, targets: dict, ridge: float = 0.15, iters: int = 3, prior: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Fit DNA so the character matches tape-measure targets (metres). Gauss-Newton with a ridge prior toward the mean (or `prior`).
    Unspecified measurements are left free. Returns (dna, achieved)."""
    keys = [k for k in MEASURES if k in targets]
    if not keys:
        raise ValueError(f"give at least one of {MEASURES}")
    sel = [MEASURES.index(k) for k in keys]
    t = np.array([targets[k] for k in keys], np.float64)
    x = np.zeros(N_PARAMS) if prior is None else np.asarray(prior, np.float64).copy()
    x0 = x.copy()
    for _ in range(iters):
        f0 = _measure_vec(R, x.astype(np.float32))[sel]
        Jm = np.zeros((len(sel), N_PARAMS))
        for i in range(N_PARAMS):
            xp = x.copy(); xp[i] += 0.5
            Jm[:, i] = (_measure_vec(R, xp.astype(np.float32))[sel] - f0) / 0.5
        scale = 1.0 / np.maximum(np.abs(t), 1e-3)  # relative error
        A = np.vstack([Jm * scale[:, None], ridge * np.eye(N_PARAMS) * 0.02])
        b = np.concatenate([(t - f0) * scale, -ridge * 0.02 * (x - x0)])
        dx, *_ = np.linalg.lstsq(A, b, rcond=None)
        x = np.clip(x + dx, -CLIP, CLIP)
    ach = dict(zip(MEASURES, _measure_vec(R, x.astype(np.float32)).tolist()))
    return x.astype(np.float32), {k: round(v, 4) for k, v in ach.items()}

"""Rigging blueprints: a proposed skeleton + skin weights that Claude (or you) can inspect, edit and apply.

The blueprint is a PROPOSAL derived from proportions and silhouette measurements of the mesh, not a learned
auto-rigger. It is good for clean humanoid/quadruped-like assets in a rest pose (T/A pose); for odd shapes, edit
the joint positions in the JSON and re-apply. Coordinates are the model frame: Y up, +Z forward, X = character's left.

Skin weights are computed in numpy (distance to bone segments, side-aware, top-4 influences) and applied by
blender_scripts/assemble.py, which builds the armature and exports a skinned GLB/FBX.
"""
from __future__ import annotations

import numpy as np

from .mesh import Mesh

SCHEMA = "meshforge.rig/1"
ARCHETYPES = ("biped", "quadruped", "prop", "chain")


# -- analysis --------------------------------------------------------------------
def _slice_width(mesh: Mesh, y0: float, y1: float, axis: int) -> float:
    v = mesh.vertices
    m = (v[:, 1] >= y0) & (v[:, 1] <= y1)
    return float(np.ptp(v[m, axis])) if m.sum() > 3 else 0.0


def classify(mesh: Mesh) -> dict:
    """Heuristic archetype guess with the evidence, so Claude can overrule it."""
    lo, hi = mesh.bounds()
    sx, sy, sz = (hi - lo)
    horiz = max(sx, sz)
    reasons = []
    if sy >= 1.6 * horiz or (sy >= 1.15 * horiz and _slice_width(mesh, lo[1] + 0.05 * sy, lo[1] + 0.3 * sy, 0) < 0.55 * sx and sx > 0.5 * sy):
        arch, conf = "biped", 0.6
        reasons.append(f"tall (height {sy:.2f} vs footprint {horiz:.2f})")
    elif horiz >= 1.4 * sy and horiz >= 2 * min(sx, sz):
        arch, conf = "chain", 0.4
        reasons.append("long and thin: treated as a chain (tail/rope/snake)")
    elif horiz >= 1.2 * sy:
        arch, conf = "quadruped", 0.45
        reasons.append(f"long body (length {horiz:.2f}, height {sy:.2f})")
    else:
        arch, conf = "prop", 0.5
        reasons.append("compact: treated as a rigid prop")
    reasons.append("confidence is low by design: pass archetype explicitly when you know what the asset is")
    return {"archetype": arch, "confidence": conf, "reasons": reasons}


# -- joint templates ------------------------------------------------------------------
def _J(name, parent, head, side="C", role="", limits=None):
    return {"name": name, "parent": parent, "head": [round(float(c), 5) for c in head], "side": side, "role": role, "limits_deg": limits}


def _finish(joints: list[dict]) -> list[dict]:
    """Tail = head of the first child (bones follow the chain); leaves get a short extension along their parent's direction."""
    by = {j["name"]: j for j in joints}
    kids: dict[str, list[dict]] = {}
    for j in joints:
        if j["parent"]:
            kids.setdefault(j["parent"], []).append(j)
    for j in joints:
        h = np.array(j["head"])
        c = kids.get(j["name"])
        if c:
            # prefer the child that continues the chain (same side), else first
            nxt = next((k for k in c if k["side"] == j["side"]), c[0])
            j["tail"] = list(nxt["head"])
            j["connected"] = j["side"] == nxt["side"]
        else:
            p = by[j["parent"]] if j["parent"] else None
            d = h - np.array(p["head"]) if p else np.array([0, 0.05, 0.0])
            n = np.linalg.norm(d)
            d = d / n * 0.04 if n > 1e-9 else np.array([0, 0.04, 0.0])
            j["tail"] = [round(float(x), 5) for x in h + d]
            j["connected"] = False
    return joints


def _center_xz(mesh: Mesh, y0: float, y1: float) -> tuple[float, float]:
    v = mesh.vertices
    m = (v[:, 1] >= y0) & (v[:, 1] <= y1)
    return (float(v[m, 0].mean()), float(v[m, 2].mean())) if m.sum() > 3 else (0.0, 0.0)


def _biped(mesh: Mesh) -> tuple[list[dict], dict, list[dict]]:
    lo, hi = mesh.bounds()
    H = float(hi[1] - lo[1]); y0 = float(lo[1])
    cx, cz = _center_xz(mesh, y0 + 0.3 * H, y0 + 0.7 * H)
    sh_w = _slice_width(mesh, y0 + 0.70 * H, y0 + 0.82 * H, 0)
    t_pose = (hi[0] - lo[0]) > 0.7 * H
    # shoulder half-width: measured from the torso silhouette when arms are down, a fixed proportion in a T-pose
    half_sh = 0.10 * H if t_pose else float(np.clip(0.5 * sh_w if sh_w > 0 else 0.12 * H, 0.08 * H, 0.2 * H))
    arm_end = (hi[0] - lo[0]) / 2 if t_pose else half_sh + 0.02 * H
    y = lambda f: y0 + f * H
    P = lambda x, f, z=0.0: (cx + x, y(f), cz + z)
    leg_x = 0.09 * H
    J = [
        _J("Hips", None, P(0, 0.53), "C", "root/pelvis"),
        _J("Spine", "Hips", P(0, 0.60), "C", "spine", [[-35, 35], [-35, 35], [-25, 25]]),
        _J("Chest", "Spine", P(0, 0.70), "C", "chest", [[-30, 30], [-30, 30], [-20, 20]]),
        _J("Neck", "Chest", P(0, 0.82), "C", "neck", [[-45, 45], [-60, 60], [-30, 30]]),
        _J("Head", "Neck", P(0, 0.88), "C", "head", [[-50, 50], [-70, 70], [-35, 35]]),
    ]
    for sd, sg in (("L", 1), ("R", -1)):
        J += [
            _J(f"{sd}_Shoulder", "Chest", P(sg * 0.04 * H, 0.78), sd, "clavicle"),
            _J(f"{sd}_UpperArm", f"{sd}_Shoulder", P(sg * half_sh, 0.78), sd, "shoulder joint", [[-90, 90], [-90, 90], [-120, 60]]),
            _J(f"{sd}_LowerArm", f"{sd}_UpperArm", P(sg * (half_sh + (arm_end - half_sh) * 0.5), 0.78 if t_pose else 0.60), sd, "elbow", [[0, 145], [-5, 5], [-5, 5]]),
            _J(f"{sd}_Hand", f"{sd}_LowerArm", P(sg * (arm_end if t_pose else half_sh + 0.01 * H), 0.78 if t_pose else 0.46), sd, "wrist", [[-70, 70], [-30, 30], [-80, 80]]),
            _J(f"{sd}_UpperLeg", "Hips", P(sg * leg_x, 0.50), sd, "hip joint", [[-110, 40], [-40, 40], [-45, 25]]),
            _J(f"{sd}_LowerLeg", f"{sd}_UpperLeg", P(sg * leg_x, 0.28, 0.01 * H), sd, "knee", [[0, 140], [-5, 5], [-5, 5]]),
            _J(f"{sd}_Foot", f"{sd}_LowerLeg", P(sg * leg_x, 0.045), sd, "ankle", [[-45, 45], [-30, 30], [-25, 25]]),
            _J(f"{sd}_Toes", f"{sd}_Foot", P(sg * leg_x, 0.012, 0.07 * H), sd, "toe", [[-30, 60], [0, 0], [0, 0]]),
        ]
    ik = [{"name": f"{s}_arm_IK", "chain": [f"{s}_UpperArm", f"{s}_LowerArm", f"{s}_Hand"], "pole": "backward"} for s in "LR"] + [{"name": f"{s}_leg_IK", "chain": [f"{s}_UpperLeg", f"{s}_LowerLeg", f"{s}_Foot"], "pole": "forward"} for s in "LR"]
    return _finish(J), {"pose_assumption": "t_pose" if t_pose else "a_or_idle_pose", "height": round(H, 4)}, ik


def _quadruped(mesh: Mesh) -> tuple[list[dict], dict, list[dict]]:
    lo, hi = mesh.bounds()
    sx, sy, sz = hi - lo
    along = 2 if sz >= sx else 0  # body axis
    lat = 0 if along == 2 else 2
    L, H = float(hi[along] - lo[along]), float(hi[1] - lo[1])
    y0, a0 = float(lo[1]), float(lo[along])
    cl = float(mesh.vertices[:, lat].mean())

    def P(a_f, y_f, l_off=0.0):
        p = [0.0, y0 + y_f * H, 0.0]
        p[along] = a0 + a_f * L
        p[lat] = cl + l_off
        return tuple(p)

    # a_f: 0 = rear ... 1 = front (head toward +axis; flip with `flip_axis` in blueprint if the head is the other way)
    side = 0.18 * min(sx, sz)
    J = [
        _J("Root", None, P(0.5, 0.55), "C", "root"),
        _J("Hips", "Root", P(0.22, 0.60), "C", "pelvis"),
        _J("Spine", "Hips", P(0.45, 0.62), "C", "spine"),
        _J("Chest", "Spine", P(0.68, 0.62), "C", "chest"),
        _J("Neck", "Chest", P(0.82, 0.72), "C", "neck"),
        _J("Head", "Neck", P(0.90, 0.80), "C", "head"),
        _J("Tail1", "Hips", P(0.08, 0.62), "C", "tail"), _J("Tail2", "Tail1", P(0.0, 0.58), "C", "tail"),
    ]
    for sd, sg in (("L", 1), ("R", -1)):
        J += [
            _J(f"{sd}_FrontUpperLeg", "Chest", P(0.72, 0.55, sg * side), sd, "shoulder"),
            _J(f"{sd}_FrontLowerLeg", f"{sd}_FrontUpperLeg", P(0.72, 0.28, sg * side), sd, "elbow/knee", [[0, 130], [-5, 5], [-5, 5]]),
            _J(f"{sd}_FrontPaw", f"{sd}_FrontLowerLeg", P(0.72, 0.05, sg * side), sd, "paw"),
            _J(f"{sd}_HindUpperLeg", "Hips", P(0.22, 0.55, sg * side), sd, "hip"),
            _J(f"{sd}_HindLowerLeg", f"{sd}_HindUpperLeg", P(0.22, 0.30, sg * side), sd, "hock", [[-130, 0], [-5, 5], [-5, 5]]),
            _J(f"{sd}_HindPaw", f"{sd}_HindLowerLeg", P(0.22, 0.05, sg * side), sd, "paw"),
        ]
    ik = [{"name": f"{s}_{k}_IK", "chain": [f"{s}_{k}UpperLeg", f"{s}_{k}LowerLeg", f"{s}_{k}Paw"], "pole": "forward"} for s in "LR" for k in ("Front", "Hind")]
    return _finish(J), {"body_axis": "xyz"[along], "head_direction": f"+{'xyz'[along]}", "note": "if the head is at the low end of the body axis, mirror joints along that axis"}, ik


def _chain(mesh: Mesh, n: int = 6) -> tuple[list[dict], dict, list[dict]]:
    lo, hi = mesh.bounds()
    ax = int(np.argmax(hi - lo))
    v = mesh.vertices
    J, prev = [], None
    for i in range(n):
        t0, t1 = lo[ax] + (hi[ax] - lo[ax]) * i / n, lo[ax] + (hi[ax] - lo[ax]) * (i + 1) / n
        m = (v[:, ax] >= t0) & (v[:, ax] <= t1)
        c = v[m].mean(0) if m.sum() > 3 else (lo + hi) / 2
        c = c.copy(); c[ax] = t0
        J.append(_J(f"Seg{i+1}", prev, c, "C", "chain segment", [[-45, 45], [-45, 45], [-30, 30]]))
        prev = f"Seg{i+1}"
    return _finish(J), {"chain_axis": "xyz"[ax]}, []


def _prop(mesh: Mesh) -> tuple[list[dict], dict, list[dict]]:
    lo, hi = mesh.bounds()
    c = (lo + hi) / 2
    J = [_J("Root", None, (c[0], lo[1], c[2]), "C", "root (ground contact)"), _J("Body", "Root", (c[0], c[1], c[2]), "C", "rigid body / pivot")]
    return _finish(J), {"note": "rigid prop: move Root. To add hinges/doors/wheels, add joints and set `parts` weights by editing the blueprint."}, []


def blueprint(mesh: Mesh, archetype: str | None = None, name: str = "asset") -> dict:
    guess = classify(mesh)
    arch = archetype or guess["archetype"]
    if arch not in ARCHETYPES:
        raise ValueError(f"archetype must be one of {ARCHETYPES}")
    joints, extra, ik = {"biped": _biped, "quadruped": _quadruped, "chain": _chain, "prop": _prop}[arch](mesh)
    lo, hi = mesh.bounds()
    bp = {
        "schema": SCHEMA, "name": name, "archetype": arch,
        "archetype_guess": guess, "archetype_overridden": archetype is not None and archetype != guess["archetype"],
        "frame": {"up": "+Y", "forward": "+Z", "left": "+X", "units": "model units (1.0 = longest side)"},
        "bounds": {"min": lo.round(4).tolist(), "max": hi.round(4).tolist()},
        **extra,
        "joints": joints,
        "mirror_pairs": [[j["name"], j["name"].replace("L_", "R_", 1)] for j in joints if j["side"] == "L"],
        "ik_chains": ik,
        "skinning": {"method": "side_aware_inverse_distance", "max_influences": 4, "falloff_power": 4.0},
        "how_to_edit": "Move a joint by changing its `head` [x,y,z]; tails/weights are recomputed on apply. Keep names and parents. "
                       "Check the head/hand/foot joints sit inside the mesh volume, and that left/right limbs sit on the correct sides. "
                       "Then call apply_rig_blueprint with the edited JSON.",
    }
    return recompute_tails(bp)


def recompute_tails(bp: dict) -> dict:
    """Call after editing heads."""
    bp["joints"] = _finish(bp["joints"])
    return bp


def validate(bp: dict) -> list[str]:
    names = [j["name"] for j in bp["joints"]]
    errs = []
    if len(set(names)) != len(names):
        errs.append("duplicate joint names")
    roots = [j for j in bp["joints"] if not j["parent"]]
    if len(roots) != 1:
        errs.append(f"need exactly one root joint, found {len(roots)}")
    for j in bp["joints"]:
        if j["parent"] and j["parent"] not in names:
            errs.append(f"{j['name']}: unknown parent {j['parent']}")
        if len(j["head"]) != 3 or not np.isfinite(j["head"]).all():
            errs.append(f"{j['name']}: bad head")
    return errs


# -- skinning -----------------------------------------------------------------------------
def skin_weights(mesh: Mesh, bp: dict, max_influences: int | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Returns (bone_idx (V,K) int, weights (V,K) float, bone_names). Weights sum to 1."""
    K = max_influences or bp.get("skinning", {}).get("max_influences", 4)
    power = bp.get("skinning", {}).get("falloff_power", 4.0)
    joints = bp["joints"]
    names = [j["name"] for j in joints]
    v = mesh.vertices
    heads = np.array([j["head"] for j in joints], float)
    tails = np.array([j["tail"] for j in joints], float)
    d = tails - heads
    L2 = np.maximum((d ** 2).sum(1), 1e-12)
    # point-to-segment distance, (V,B)
    t = np.clip(((v[:, None, :] - heads[None]) * d[None]).sum(-1) / L2[None], 0, 1)
    closest = heads[None] + t[..., None] * d[None]
    dist = np.linalg.norm(v[:, None, :] - closest, axis=-1)
    # side awareness: limb bones on the opposite side of the body get a distance penalty
    lat = {"biped": 0, "quadruped": 0 if bp.get("body_axis") == "z" else 2}.get(bp["archetype"])
    if lat is not None:
        cx = float(np.mean([j["head"][lat] for j in joints if j["side"] == "C"] or [0.0]))
        scale = max(float(np.ptp(v[:, 1])), 1e-6)
        sign = np.where(v[:, lat] - cx > 0.02 * scale, 1, np.where(v[:, lat] - cx < -0.02 * scale, -1, 0))
        bone_side = np.array([{"L": 1, "R": -1, "C": 0}[j["side"]] for j in joints])
        wrong = (sign[:, None] * bone_side[None]) < 0
        dist = np.where(wrong, dist * 3.0, dist)
    idx = np.argsort(dist, axis=1)[:, :K]
    dk = np.take_along_axis(dist, idx, 1)
    w = 1.0 / (dk + 1e-4 * max(float(np.ptp(v)), 1e-6)) ** power
    w[dk > dk[:, :1] * 2.5 + 1e-9] = 0  # drop influences much farther than the nearest bone
    w /= w.sum(1, keepdims=True)
    return idx.astype(np.int32), w.astype(np.float32), names


def pose_vertices(mesh: Mesh, bp: dict, idx, w, rotations: dict[str, np.ndarray]) -> np.ndarray:
    """Linear-blend skinning with per-bone rotation matrices about each bone's head (children inherit). For tests/previews."""
    joints = bp["joints"]
    names = [j["name"] for j in joints]
    heads = {j["name"]: np.array(j["head"]) for j in joints}
    parent = {j["name"]: j["parent"] for j in joints}
    world = {}
    for n in names:  # joints listed parents-first
        R = rotations.get(n, np.eye(3))
        p = parent[n]
        if p is None:
            M = (R, heads[n] - R @ heads[n])
        else:
            Rp, tp = world[p]
            M = (Rp @ R, Rp @ (heads[n] - R @ heads[n]) + tp)  # parent transform ∘ rotation about this joint's head
        world[n] = M
    out = np.zeros_like(mesh.vertices)
    for k in range(idx.shape[1]):
        for b in np.unique(idx[:, k]):
            m = idx[:, k] == b
            R, t = world[names[b]]
            out[m] += w[m, k, None] * (mesh.vertices[m] @ R.T + t)
    return out

"""DNA -> finished character asset in the normal job store (mesh + UVs + skeleton + skin weights + expression morph targets +
skin PBR textures), so every existing tool (get_asset_package, finalize_asset, LODs, UI) works on it unchanged."""
from __future__ import annotations

import json
import time
import uuid
from functools import lru_cache

import numpy as np

from .. import jobs, rigging
from ..mesh import Mesh, write_obj
from .dna import N_PARAMS, PARAMS, Rigged, _g, _g2, dna_dict, sample_appearance, skin_plan
from .template import default_template

LIMITS = {"Spine": [[-35, 35], [-35, 35], [-25, 25]], "Chest": [[-30, 30], [-30, 30], [-20, 20]], "Neck": [[-45, 45], [-60, 60], [-30, 30]],
          "Head": [[-50, 50], [-70, 70], [-35, 35]], "Jaw": [[0, 28], [0, 0], [0, 0]], "UpperArm": [[-90, 90], [-90, 90], [-120, 60]],
          "LowerArm": [[0, 145], [-5, 5], [-5, 5]], "Hand": [[-70, 70], [-30, 30], [-80, 80]], "UpperLeg": [[-110, 40], [-40, 40], [-45, 25]],
          "LowerLeg": [[0, 140], [-5, 5], [-5, 5]], "Foot": [[-45, 45], [-30, 30], [-25, 25]], "Toes": [[-30, 60], [0, 0], [0, 0]]}


@lru_cache(maxsize=2)
def rigged(voxel: float = 0.006) -> Rigged:
    return Rigged(default_template(voxel))


@lru_cache(maxsize=2)
def region_masks(voxel: float = 0.006) -> dict[str, np.ndarray]:
    """Per-vertex skin regions (fixed for the template, so computed once)."""
    R = rigged(voxel); L = R.L; v = R.tpl.mesh.vertices.astype(np.float32)
    front = np.clip((v[:, 2] + 0.01) / 0.03, 0, 1)
    lips = _g(v, L["mouth"], (0.032, 0.014, 0.03))
    nose = np.maximum(_g(v, L["nose_tip"], (0.03, 0.035, 0.04)), _g2(v, L["alar_L"], (0.02, 0.02, 0.03)))
    upper_lip = _g(v, L["mouth"] + np.array([0, 0.02, 0], np.float32), (0.05, 0.014, 0.04))
    beard = np.maximum.reduce([_g(v, L["chin"], (0.06, 0.045, 0.06)), _g2(v, L["jaw_L"], (0.05, 0.04, 0.07)), upper_lip, 0.8 * _g2(v, L["cheek_L"] + np.array([0, -0.035, 0], np.float32), (0.045, 0.035, 0.05))])
    beard = beard * (v[:, 1] > 1.47) * np.clip((1.62 - v[:, 1]) / 0.06, 0, 1) * (1 - lips * 0.8)
    m = {"lips": lips, "nose": nose, "brow": _g2(v, L["brow_L"], (0.042, 0.011, 0.03)), "cheek": _g2(v, L["cheek_L"], (0.05, 0.04, 0.05)) * front,
         "ear": _g2(v, L["ear_L"], (0.03, 0.05, 0.04)), "forehead": _g(v, L["forehead"], (0.08, 0.04, 0.06)) * front, "eye": _g2(v, L["eye_L"], (0.03, 0.02, 0.035)),
         "beard": beard}
    return {k: np.clip(x, 0, 1).astype(np.float32) for k, x in m.items()}


def _blueprint(R: Rigged, heads: np.ndarray, name: str) -> dict:
    joints = []
    for j, h in zip(R.tpl.joints, heads):
        base = j["name"].split("_", 1)[-1] if "_" in j["name"] and j["name"][:2] in ("L_", "R_") else j["name"]
        joints.append({"name": j["name"], "parent": j["parent"], "head": [round(float(x), 5) for x in h], "side": j["side"], "role": j["role"], "limits_deg": LIMITS.get(base)})
    arm = [{"name": f"{s}_arm_IK", "chain": [f"{s}_UpperArm", f"{s}_LowerArm", f"{s}_Hand"], "pole": "backward"} for s in "LR"]
    leg = [{"name": f"{s}_leg_IK", "chain": [f"{s}_UpperLeg", f"{s}_LowerLeg", f"{s}_Foot"], "pole": "forward"} for s in "LR"]
    bp = {"schema": rigging.SCHEMA, "name": name, "archetype": "biped", "archetype_guess": {"archetype": "biped", "confidence": 1.0, "source": "human template"},
          "frame": {"up": "+Y", "forward": "+Z", "left": "+X", "units": "metres"}, "pose_assumption": "a_pose", "joints": joints,
          "mirror_pairs": [[j["name"], j["name"].replace("L_", "R_", 1)] for j in joints if j["side"] == "L"], "ik_chains": arm + leg,
          "skinning": {"method": "template_weights", "max_influences": 4, "falloff_power": 3.0},
          "how_to_edit": "Skeleton and skin weights come from the human template and are already fitted to this character; normally leave them as they are."}
    return rigging.recompute_tails(bp)


QUALITY = {"preview": 1024, "high": 2048, "ultra": 4096}  # bake time grows ~4x per step: ~15 s / ~1 min / ~6 min on one CPU core


def new_asset_id(prompt: str) -> str:
    asset_id = uuid.uuid4().hex[:12]
    jobs._dir(asset_id).mkdir(parents=True, exist_ok=True)
    jobs._write_status(asset_id, state="queued", prompt=prompt, profile="character")
    return asset_id


def submit_character(dna, appearance: dict | None = None, name: str = "character", prompt: str = "", quality: str = "high", **kw) -> str:
    """Queue a character build on the shared worker pool; poll jobs.status / wait_for_model. Returns the asset id immediately."""
    aid = new_asset_id(prompt or name)
    def run():
        try:
            build_character(dna, appearance, name=name, prompt=prompt, size=QUALITY.get(quality, int(quality) if str(quality).isdigit() else 2048), asset_id=aid, **kw)
        except Exception:
            pass  # build_character records the failure in status.json
    jobs._pool.submit(run)
    return aid


def build_character(dna, appearance: dict | None = None, name: str = "character", prompt: str = "", size: int = 2048, expressions: bool = True,
                    seed: int = 0, voxel: float = 0.006, bake: bool = True, asset_id: str | None = None) -> dict:
    """Create a character asset. Returns {asset_id, dna, appearance, stats, files}. size = skin texture resolution (<=4096)."""
    t0 = time.time()
    R = rigged(voxel)
    dna = np.clip(np.asarray(dna, np.float32), -3, 3)
    app = appearance or sample_appearance(np.random.default_rng(seed))
    asset_id = asset_id or new_asset_id(prompt or name)
    d = jobs._dir(asset_id)
    jobs._write_status(asset_id, state="generating", prompt=prompt or name, profile="character")
    try:
        out = R.deform(dna)
        mesh = Mesh(out["vertices"], R.tpl.mesh.faces.copy(), R.tpl.mesh.uvs.copy() if R.tpl.mesh.uvs is not None else None)
        write_obj(Mesh(mesh.vertices, mesh.faces), d / "model.obj"); write_obj(mesh, d / "textured.obj")
        bp = _blueprint(R, out["heads"], name)
        (d / "rig.json").write_text(json.dumps(bp, indent=1))
        np.savez_compressed(d / "weights.npz", idx=R.tpl.skin_idx, w=R.tpl.skin_w, names=np.array(R.tpl.bone_names))
        if expressions:
            np.savez_compressed(d / "expressions.npz", **R.expression_deltas(out["scale"]))
        plan = skin_plan(app, seed)
        (d / "dna.json").write_text(json.dumps({"dna": dna_dict(dna), "appearance": app, "prompt": prompt, "template_voxel": voxel}, indent=1))
        info = {"state": "texturing" if bake else "done", "units": "metres", "stats": mesh.stats(), "files": sorted(p.name for p in d.iterdir() if p.name.startswith("model.")),
                "rigged": True, "rig_archetype": "biped", "character": {"height_m": round(float(out["vertices"][:, 1].max()), 3), "expressions": list(R.exprs) if expressions else [],
                                                                          "dna_params": N_PARAMS}}
        jobs._write_status(asset_id, **info)
        if bake:
            from ..texturing import bake_plan
            maps = bake_plan(mesh, plan, d, size=int(min(max(size, 256), 4096)), seed=seed, extra_attrs=region_masks(voxel))
            jobs.save_texture_plan(asset_id, plan)
            jobs._write_status(asset_id, textured=True, texture_style="skin", state="done")
        return {"asset_id": asset_id, "dna": dna_dict(dna), "appearance": app, "height_m": info["character"]["height_m"], "stats": mesh.stats(),
                "seconds": round(time.time() - t0, 1), "files": sorted(p.name for p in d.iterdir())}
    except Exception as e:
        import traceback
        jobs._write_status(asset_id, state="failed", error=str(e), trace=traceback.format_exc()[-1500:])
        raise


def plan_character(description: str = "", dna: dict | None = None, appearance: dict | None = None, measurements: dict | None = None,
                   seed: int = 0, ckpt: str | None = None, macros: dict | None = None) -> dict:
    """Resolve text / tape measurements / explicit DNA into (dna vector, appearance). Precedence (later wins per param):
    text -> macro sliders (sex/age/weight/muscle/height replace what the text implied) -> measurement fit -> explicit `dna` overrides.
    Returns {dna, appearance, info}."""
    from .dna import dna_from_dict, fit_measurements, sample_appearance
    from .learn import predict
    info: dict = {}
    if description.strip():
        v, app, info = predict(description, ckpt)
        info = {k: (round(float(x), 2) if isinstance(x, float) else x) for k, x in info.items() if k != "macros"} | {"macros": {k: round(float(x), 2) for k, x in info.get("macros", {}).items()}}
    else:
        v, app = np.zeros(N_PARAMS, np.float32), dict(sample_appearance(np.random.default_rng(seed)))
    if macros:
        from .dna import MACRO_M, MACROS
        had = info.get("macros", {})
        for k, x in macros.items():
            if k not in MACROS:
                raise ValueError(f"unknown macro {k}; valid: {MACROS}")
            v = v + MACRO_M[:, MACROS.index(k)] * (float(x) - float(had.get(k, 0.0)))
        if "age" in macros and "age" not in (appearance or {}):
            app = {**app, "age": float(np.clip(0.5 + 0.28 * float(macros["age"]), 0, 1))}
    if measurements:
        v, ach = fit_measurements(rigged(), measurements, prior=v)
        info["measurements"] = {"targets": measurements, "achieved": ach}
    if dna:
        bad = [k for k in dna if k not in PARAMS]
        if bad:
            raise ValueError(f"unknown dna params {bad}; valid: {PARAMS}")
        for k, x in dna.items():
            v[PARAMS.index(k)] = float(x)
    app = {**app, **(appearance or {})}
    return {"dna": np.clip(v, -3, 3).astype(np.float32), "appearance": app, "info": info}

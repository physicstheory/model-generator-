"""Finishing steps that turn a generated mesh into a complete game asset: texture -> rig -> assemble -> package.
Everything is addressable by asset_id and persisted next to the mesh, so Claude (via MCP) and the web UI see the same state."""
from __future__ import annotations

import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import blender_bridge, jobs, rigging
from .heatmap import build_heatmap
from .mesh import read_obj, write_obj
from .texturing import bake_plan
from .topology import LOD_RATIOS, make_lods
from .uv import unwrap

STYLES = {  # zone colours are RGB 0-255; same zone vocabulary as the heat map
    "wood": {"material": "wood", "base": {"color": [139, 94, 60], "roughness": 0.75, "metallic": 0.0}, "zones": {"exposed_top": {"color": [165, 120, 80]}, "crevice": {"color": [70, 45, 28], "roughness": 0.95}, "edge_wear": {"color": [196, 160, 120], "roughness": 0.6}}},
    "metal": {"material": "metal", "base": {"color": [150, 154, 160], "roughness": 0.4, "metallic": 1.0}, "zones": {"exposed_top": {"color": [175, 178, 184]}, "crevice": {"color": [60, 62, 66], "roughness": 0.85, "metallic": 0.6}, "edge_wear": {"color": [215, 217, 222], "roughness": 0.2}}},
    "stone": {"material": "stone", "base": {"color": [128, 126, 120], "roughness": 0.9, "metallic": 0.0}, "zones": {"exposed_top": {"color": [110, 128, 90]}, "crevice": {"color": [55, 54, 50], "roughness": 1.0}, "edge_wear": {"color": [170, 168, 160]}}},
    "painted": {"material": "painted", "base": {"color": [196, 60, 52], "roughness": 0.5, "metallic": 0.0}, "zones": {"crevice": {"color": [90, 28, 24], "roughness": 0.8}, "edge_wear": {"color": [190, 190, 185], "roughness": 0.35, "metallic": 0.7}}},
    "fabric": {"material": "fabric", "base": {"color": [70, 90, 140], "roughness": 0.95, "metallic": 0.0}, "zones": {"crevice": {"color": [35, 45, 75]}, "exposed_top": {"color": [95, 115, 165]}}},
    "plastic": {"material": "plastic", "base": {"color": [235, 235, 238], "roughness": 0.35, "metallic": 0.0}, "zones": {"crevice": {"color": [170, 170, 175], "roughness": 0.6}}},
    "leather": {"material": "leather", "base": {"color": [96, 58, 36], "roughness": 0.6, "metallic": 0.0}, "zones": {"edge_wear": {"color": [150, 105, 75], "roughness": 0.5}, "crevice": {"color": [50, 30, 20]}}},
    "concrete": {"material": "concrete", "base": {"color": [140, 138, 134], "roughness": 0.9, "metallic": 0.0}, "zones": {"crevice": {"color": [60, 58, 55], "roughness": 1.0}, "exposed_top": {"color": [120, 130, 110]}}},
    "rusted_iron": {"material": "metal", "base": {"color": [96, 92, 90], "roughness": 0.65, "metallic": 1.0}, "detail": {"wear": 0.8, "dirt": 0.9, "scale": 1.2}, "zones": {"crevice": {"color": [110, 52, 28], "roughness": 0.95, "metallic": 0.1}, "edge_wear": {"color": [170, 172, 176], "roughness": 0.3, "metallic": 1.0}, "exposed_top": {"color": [128, 64, 34]}}},
    "gold": {"material": "metal", "base": {"color": [212, 175, 55], "roughness": 0.3, "metallic": 1.0}, "zones": {"crevice": {"color": [110, 85, 25], "roughness": 0.7}, "edge_wear": {"color": [245, 220, 130], "roughness": 0.15}}},
}


def _d(asset_id: str) -> Path:
    return jobs._dir(asset_id)


def _require_done(asset_id: str) -> dict:
    s = jobs.status(asset_id)
    if s["state"] != "done":
        raise RuntimeError(f"asset {asset_id} is {s['state']}; wait_for_model first")
    return s


def textured_mesh(asset_id: str):
    """The UV-unwrapped mesh used for baking, rigging and export. The unwrap is computed once and cached in
    textured.obj (same vertex order as model.obj), so UVs, textures and skin weights always agree."""
    _require_done(asset_id)
    d = _d(asset_id)
    p = d / "textured.obj"
    if p.exists():
        m = read_obj(p, with_uv=True)
        if m.uvs is not None:
            return m
    m = unwrap(jobs.load_mesh(asset_id))
    write_obj(m, p)
    return m


# -- texturing ----------------------------------------------------------------------------
def texture(asset_id: str, plan: dict | None = None, style: str | None = None, size: int = 1024) -> dict:
    if plan is None:
        if style not in STYLES:
            raise ValueError(f"give a plan, or style in {sorted(STYLES)}")
        plan = STYLES[style]
    m = textured_mesh(asset_id)
    maps = bake_plan(m, plan, _d(asset_id), size=int(min(max(size, 64), 4096)))
    jobs.save_texture_plan(asset_id, plan)
    jobs._write_status(asset_id, textured=True, texture_style=style)
    return {"maps": maps, "plan": plan}


def has_textures(asset_id: str) -> bool:
    return all((_d(asset_id) / f"{n}.png").exists() for n in ("albedo", "roughness", "metallic"))


# -- LODs ---------------------------------------------------------------------------------------
def lods(asset_id: str, ratios=LOD_RATIOS) -> dict:
    """LOD chain as OBJ files (lod0 = full). Rigged LOD GLBs are not generated: transfer weights in your engine/DCC."""
    m = jobs.load_mesh(asset_id)
    d = _d(asset_id)
    out = {}
    for i, lm in enumerate(make_lods(m, ratios)):
        write_obj(lm, d / f"lod{i}.obj")
        out[f"lod{i}"] = {"triangles": int(len(lm.faces)), "ratio": ratios[i], "file": str(d.resolve() / f"lod{i}.obj")}
    (d / "lods.json").write_text(json.dumps(out, indent=1))
    jobs._write_status(asset_id, lods=out)
    return out


# -- rigging ------------------------------------------------------------------------------
def rig(asset_id: str, archetype: str | None = None, blueprint: dict | None = None) -> dict:
    """Without `blueprint`: propose one. With an (edited) blueprint: validate, recompute tails, compute skin weights, persist."""
    m = textured_mesh(asset_id)
    if blueprint is None:
        bp = rigging.blueprint(m, archetype, name=jobs.status(asset_id).get("prompt", "asset")[:40])
        apply = False
    else:
        errs = rigging.validate(blueprint)  # validate BEFORE touching it: tail recomputation assumes a sane hierarchy
        if errs:
            raise ValueError("invalid blueprint: " + "; ".join(errs))
        bp = rigging.recompute_tails(blueprint)
        apply = True
    errs = rigging.validate(bp)
    if errs:
        raise ValueError("invalid blueprint: " + "; ".join(errs))
    idx, w, names = rigging.skin_weights(m, bp)
    d = _d(asset_id)
    (d / "rig.json").write_text(json.dumps(bp, indent=1))
    np.savez_compressed(d / "weights.npz", idx=idx, w=w, names=np.array(names))
    jobs._write_status(asset_id, rigged=True, rig_archetype=bp["archetype"])
    stats = {"bones": len(names), "mean_influences": float((w > 1e-4).sum(1).mean()), "max_weight_mean": float(w.max(1).mean())}
    return {"blueprint": bp, "skin": stats, "applied": apply}


def get_rig(asset_id: str) -> dict | None:
    p = _d(asset_id) / "rig.json"
    return json.loads(p.read_text()) if p.exists() else None


# -- assemble (Blender) -----------------------------------------------------------------------
def finalize(asset_id: str, fbx: bool = False, timeout: int = 600) -> dict:
    """Textured + rigged GLB (and optional FBX) via headless Blender. Requires Blender (BLENDER_BIN / bpy)."""
    textured_mesh(asset_id)
    d = _d(asset_id)
    if not blender_bridge.available():
        raise RuntimeError("Blender not available: set BLENDER_BIN or MESHFORGE_BPY_PYTHON (see deploy/bootstrap_cloud.sh). OBJ/PNG/rig.json are still usable.")
    cfg = {"obj": str(d / "textured.obj"), "name": "asset", "outputs": {"glb": str(d / "final.glb")}, "report": str(d / "assemble_report.json")}
    if fbx:
        cfg["outputs"]["fbx"] = str(d / "final.fbx")
    if has_textures(asset_id):
        cfg["textures"] = {n: str(d / f"{n}.png") for n in ("albedo", "roughness", "metallic", "normal") if (d / f"{n}.png").exists()}
    if (d / "expressions.npz").exists():
        cfg["shape_keys"] = {"npz": str(d / "expressions.npz")}
    if (d / "rig.json").exists() and (d / "weights.npz").exists():
        z = np.load(d / "weights.npz")
        cfg["blueprint"] = json.loads((d / "rig.json").read_text())
        cfg["weights"] = {"idx": z["idx"].tolist(), "w": z["w"].round(5).tolist(), "names": [str(n) for n in z["names"]]}
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "cfg.json"; cp.write_text(json.dumps(cfg))
        p = subprocess.run(blender_bridge.command(blender_bridge.script_path("assemble.py"), cp), capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0 or not (d / "assemble_report.json").exists():
        raise RuntimeError(f"Blender assemble failed: {(p.stderr or p.stdout)[-600:]}")
    rep = json.loads((d / "assemble_report.json").read_text())
    jobs._write_status(asset_id, finalized=True, assemble=rep)
    return {"glb": str(d / "final.glb"), "report": rep}


# -- the whole file -----------------------------------------------------------------------------
GUIDE = """# MeshForge asset package

Everything needed to texture, rig and ship this asset is in `manifest.json` (and the files beside it).

## Coordinate frame
Y up, +Z forward, +X = the character's left, units: longest side = 1.0. Convert to your engine's scale on import.

## Files
- `final.glb`      textured + rigged + skinned asset (present once finalized; needs Blender)
- `model.obj`      clean geometry; `textured.obj` has box-projected UVs (3x2 atlas) matching the PNGs
- `albedo.png roughness.png metallic.png`  baked from texture_plan.json (512px default)
- `rig.json`       skeleton blueprint (joints, hierarchy, limits, IK chains, mirror pairs); `weights.npz` skin weights (idx, w, names)
- `heatmap.json`   UV-space surface signals (curvature, ao, height, up_facing, edge_wear) + suggested material zones
- `model.stl`      print export (print_3d profile; millimetres)

## How to finish it yourself (MCP tools)
1. `get_asset_package(asset_id)`            this document + heat maps + rig blueprint in one call
2. Read `heatmap.channels` and `heatmap.zones`; decide materials per zone.
3. `apply_texture_plan(asset_id, plan)`     plan = {"base": {...}, "zones": {"exposed_top"|"crevice"|"edge_wear"|"flat_body": {"color":[r,g,b],"roughness":0-1,"metallic":0-1}}}
   or `auto_texture(asset_id, style)` for a preset ({styles}).
4. Check `rig` against the mesh: are Hands/Feet/Head inside the volume? Left on +X? Edit `joints[].head`, then `apply_rig_blueprint(asset_id, blueprint)`.
5. `finalize_asset(asset_id)`                builds final.glb and refreshes bundle.zip.

## Honest limits
Texturing is zone-based procedural baking on a box-projected atlas (no seams painting). The rig is proportion-derived and assumes a rest pose;
it is a starting point to verify, not a guarantee. No animations are included.
"""


def package(asset_id: str, heatmap_res: int = 24) -> dict:
    s = _require_done(asset_id)
    d = _d(asset_id)
    m = textured_mesh(asset_id)
    hm = build_heatmap(m, ["curvature", "ao", "up_facing", "edge_wear"], heatmap_res)
    (d / "heatmap.json").write_text(json.dumps(hm))
    rg = get_rig(asset_id)
    plan = json.loads((d / "texture_plan.json").read_text()) if (d / "texture_plan.json").exists() else None
    files = sorted(p.name for p in d.iterdir() if p.suffix in {".glb", ".fbx", ".obj", ".stl", ".png", ".json", ".npz"} and p.name not in {"status.json", "raw.obj", "assemble_report.json"})
    pkg = {
        "schema": "meshforge.package/1", "asset_id": asset_id, "prompt": s.get("prompt"), "profile": s.get("profile"),
        "stats": s.get("stats"), "state": {"textured": has_textures(asset_id), "rigged": rg is not None, "finalized": (d / "final.glb").exists()},
        "frame": {"up": "+Y", "forward": "+Z", "left": "+X", "units": s.get("units", "longest side = 1.0")},
        "files": {f: str(d.resolve() / f) for f in files},
        "heatmap": hm, "texture_plan": plan, "styles_available": sorted(STYLES),
        "rig": rg, "rig_proposal_needed": rg is None, "archetypes": list(rigging.ARCHETYPES),
        "next_steps": [t for t, ok in (("texture (apply_texture_plan or auto_texture)", has_textures(asset_id)), ("rig (get_rig_blueprint / apply_rig_blueprint)", rg is not None), ("finalize_asset", (d / "final.glb").exists())) if not ok],
        "guide": GUIDE.replace("{styles}", ", ".join(sorted(STYLES))),
    }
    (d / "AGENT_GUIDE.md").write_text(pkg["guide"])
    (d / "manifest.json").write_text(json.dumps({k: v for k, v in pkg.items() if k not in ("guide", "heatmap", "rig")}, indent=1))
    with zipfile.ZipFile(d / "bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in dict.fromkeys(files + ["AGENT_GUIDE.md", "manifest.json"]):
            if (d / f).exists():
                z.write(d / f, f)
    pkg["bundle"] = str((d / "bundle.zip").resolve())
    return pkg


def create_asset(prompt: str, profile: str = "game_prop", style: str = "painted", rig_archetype: str | None = "auto", image_b64: str | None = None, seed: int = 0, timeout: float = 300) -> dict:
    """One-shot autopilot: generate -> texture preset -> rig proposal -> finalize (if Blender) -> package. Claude can then refine any step."""
    aid = jobs.submit_generate(prompt, profile, image_b64, seed)
    s = jobs.wait(aid, timeout)
    if s["state"] != "done":
        return {"asset_id": aid, "state": s["state"], "error": s.get("error")}
    out = {"asset_id": aid, "steps": {}}
    texture(aid, style=style)
    out["steps"]["texture"] = f"preset '{style}'"
    if rig_archetype and profile != "print_3d":
        r = rig(aid, None if rig_archetype == "auto" else rig_archetype)
        out["steps"]["rig"] = f"{r['blueprint']['archetype']} (guess confidence {r['blueprint']['archetype_guess']['confidence']}), {r['skin']['bones']} bones"
    try:
        finalize(aid)
        out["steps"]["finalize"] = "final.glb"
    except Exception as e:
        out["steps"]["finalize"] = f"skipped: {str(e)[:160]}"
    try:
        out["steps"]["lods"] = {k: v["triangles"] for k, v in lods(aid).items()}
    except Exception as e:
        out["steps"]["lods"] = f"skipped: {str(e)[:120]}"
    out["package"] = package(aid)
    return out

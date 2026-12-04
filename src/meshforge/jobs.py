"""Asset store + async job runner. Generation can take 10s-minutes on GPU, so tools return a job id."""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import blender_bridge
from .backends import get_backend
from .heatmap import build_heatmap
from .mesh import Mesh, read_obj, write_obj, write_stl
from .topology import PROFILES, fix_for_print, refine_to_budget
from .uv import box_unwrap

DATA = Path(os.environ.get("MESHFORGE_DATA", "meshforge_data"))
_pool = ThreadPoolExecutor(max_workers=int(os.environ.get("MESHFORGE_WORKERS", "2")))
_lock = threading.Lock()


def _dir(asset_id: str) -> Path:
    if not asset_id.isalnum():
        raise ValueError("invalid asset id")
    return DATA / asset_id


def _write_status(asset_id: str, /, **kw) -> dict:
    with _lock:
        p = _dir(asset_id) / "status.json"
        cur = json.loads(p.read_text()) if p.exists() else {"asset_id": asset_id}
        cur.update(kw, updated=time.time())
        tmp = p.with_name(f"status.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(cur, indent=2))
        tmp.replace(p)  # atomic: concurrent readers (UI polling, MCP) never see a half-written file
        return cur


def status(asset_id: str) -> dict:
    p = _dir(asset_id) / "status.json"
    if not p.exists():
        raise KeyError(f"unknown asset {asset_id}")
    return json.loads(p.read_text())


def list_assets() -> list[dict]:
    if not DATA.exists():
        return []
    out = []
    for d in sorted(DATA.iterdir()):
        if (d / "status.json").exists():
            s = json.loads((d / "status.json").read_text())
            out.append({k: s.get(k) for k in ("asset_id", "state", "prompt", "profile", "stats")})
    return out


def load_mesh(asset_id: str) -> Mesh:
    return read_obj(_dir(asset_id) / "model.obj")


def submit_generate(prompt: str, profile: str = "game_prop", image_b64: str | None = None, seed: int = 0, formats: list[str] | None = None) -> str:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile}; choose from {sorted(PROFILES)}")
    asset_id = uuid.uuid4().hex[:12]
    _dir(asset_id).mkdir(parents=True, exist_ok=True)
    _write_status(asset_id, state="queued", prompt=prompt, profile=profile)
    _pool.submit(_run, asset_id, prompt, profile, image_b64, seed, formats or (["stl", "obj"] if profile == "print_3d" else ["glb", "obj"]))
    return asset_id


def _run(asset_id, prompt, profile, image_b64, seed, formats):
    try:
        prof = PROFILES[profile]
        d = _dir(asset_id)
        _write_status(asset_id, state="generating")
        mesh = get_backend().generate(prompt, image_b64, seed).normalized(1.0)
        _write_status(asset_id, state="optimizing", raw_triangles=int(len(mesh.faces)))
        stage = "numpy"
        outputs = {f: str(d / f"model.{f}") for f in formats}
        if blender_bridge.available():
            write_obj(mesh, d / "raw.obj")
            scale = 100.0 if prof.watertight else 1.0  # 1 unit = 10 cm default -> 100 mm for prints
            try:
                rep = blender_bridge.run_pipeline(mesh, outputs, prof.target_tris, prof.quad_dominant, prof.watertight, stl_scale=scale)
                stage = "blender"
                from .mesh import read_obj as _r
                if "obj" in outputs:
                    mesh = _r(outputs["obj"])
                _write_status(asset_id, blender_report=rep)
            except Exception as e:
                _write_status(asset_id, blender_error=str(e)[:500])
        if stage == "numpy":
            if prof.watertight:
                mesh, rep = fix_for_print(mesh); _write_status(asset_id, print_report=rep)
            else:
                mesh = refine_to_budget(mesh, prof.target_tris)
            write_obj(mesh, d / "model.obj")
            if "stl" in formats:
                write_stl(mesh, d / "model.stl", scale_to_mm=100.0)
        (d / "model.obj").exists() or write_obj(mesh, d / "model.obj")
        files = sorted(p.name for p in d.iterdir() if p.name.startswith("model."))
        _write_status(asset_id, state="done", optimizer=stage, stats=mesh.stats(), files=files, profile_spec=PROFILES[profile].__dict__)
    except Exception as e:
        _write_status(asset_id, state="failed", error=str(e), trace=traceback.format_exc()[-1500:])


def wait(asset_id: str, timeout: float = 120) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = status(asset_id)
        if s["state"] in ("done", "failed"):
            return s
        time.sleep(0.25)
    return status(asset_id)


def heatmap(asset_id: str, channels: list[str] | None, resolution: int) -> dict:
    from . import finishing  # the heat map must live on the same UVs the textures are baked on
    return build_heatmap(finishing.textured_mesh(asset_id), channels, resolution)


def save_texture_plan(asset_id: str, plan: dict) -> str:
    p = _dir(asset_id) / "texture_plan.json"
    p.write_text(json.dumps(plan, indent=2))
    return str(p)

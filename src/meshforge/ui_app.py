"""Web interface + REST API.  `meshforge-ui` -> http://127.0.0.1:8080

Shares the asset store (MESHFORGE_DATA) with the MCP server, so what Claude builds appears here and vice versa."""
from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import blender_bridge, finishing, jobs
from .heatmap import build_heatmap
from .topology import PROFILES

STATIC = Path(__file__).parent / "ui" / "static"
FILE_RE = re.compile(r"^[A-Za-z0-9_.\-]+\.(glb|fbx|obj|stl|png|json|npz|zip|md)$")
MAX_BODY = 25 * 1024 * 1024


def _err(msg: str, code: int = 400):
    return JSONResponse({"error": msg}, status_code=code)


async def _body(request: Request) -> dict:
    raw = await request.body()
    if len(raw) > MAX_BODY:
        raise HTTPException(413, "body too large")
    return json.loads(raw or b"{}")


def _asset(request: Request) -> str:
    aid = request.path_params["aid"]
    try:
        jobs.status(aid)
    except (KeyError, ValueError):
        raise HTTPException(404, "unknown asset")
    return aid


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


async def info(request):
    import os as _os
    return JSONResponse({"backend": "remote" if _os.environ.get("MESHFORGE_WORKER_URL") else "procedural", "blender": bool(blender_bridge.available()),
                         "profiles": {k: {"target_tris": v.target_tris, "notes": v.notes} for k, v in PROFILES.items()}, "styles": sorted(finishing.STYLES)})


async def character(request):
    from .human import build as B
    from .human.dna import dna_dict
    b = await _body(request)
    try:
        plan = B.plan_character(str(b.get("description", "")), b.get("dna"), b.get("appearance"), b.get("measurements"), int(b.get("seed", 0)), macros=b.get("macros"))
        q = b.get("quality", "high")
        if q not in B.QUALITY:
            return _err(f"quality must be one of {sorted(B.QUALITY)}")
        aid = B.submit_character(plan["dna"], plan["appearance"], name=(b.get("description") or "character")[:40], prompt=str(b.get("description") or "character"), quality=q, seed=int(b.get("seed", 0)))
    except (ValueError, KeyError) as e:
        return _err(str(e))
    return JSONResponse({"asset_id": aid, "dna": dna_dict(plan["dna"]), "appearance": plan["appearance"], "interpretation": plan["info"]})


async def character_controls(request):
    from .human import dna as D, text as T
    return JSONResponse({"macros": D.MACROS, "dna_params": D.PARAMS, "appearance": T.APP_KEYS, "measurements": D.MEASURES})


async def assets(request):
    return JSONResponse(jobs.list_assets()[::-1])


async def generate(request):
    b = await _body(request)
    prompt = str(b.get("prompt", "")).strip()
    if not prompt:
        return _err("prompt required")
    try:
        aid = jobs.submit_generate(prompt, b.get("profile", "game_prop"), b.get("image_b64"), int(b.get("seed", 0)))
    except ValueError as e:
        return _err(str(e))
    if b.get("autopilot"):
        import threading

        def run():
            s = jobs.wait(aid, 600)
            if s["state"] == "done":
                try:
                    finishing.texture(aid, style=b.get("style", "painted"))
                    if b.get("profile") != "print_3d" and b.get("rig", "auto") not in (None, "none"):
                        finishing.rig(aid, None if b.get("rig") == "auto" else b.get("rig"))
                    try:
                        finishing.finalize(aid)
                    except Exception as e:  # no Blender: everything else still done
                        jobs._write_status(aid, finalize_error=str(e)[:200])
                    finishing.package(aid)
                except Exception as e:
                    jobs._write_status(aid, autopilot_error=str(e)[:300])
        threading.Thread(target=run, daemon=True).start()
    return JSONResponse({"asset_id": aid})


async def asset(request):
    aid = _asset(request)
    s = jobs.status(aid)
    d = jobs._dir(aid)
    s["flags"] = {"textured": finishing.has_textures(aid), "rigged": (d / "rig.json").exists(), "finalized": (d / "final.glb").exists()}
    return JSONResponse(s)


async def mesh(request):
    aid = _asset(request)
    try:
        m = finishing.textured_mesh(aid)
    except RuntimeError as e:
        return _err(str(e), 409)
    pos = m.vertices[m.faces].reshape(-1, 3)
    vn = m.vertex_normals()[m.faces].reshape(-1, 3)
    uv = m.uvs.reshape(-1, 2)
    lo, hi = m.bounds()
    return JSONResponse({"n": len(pos), "pos": _b64(pos), "nrm": _b64(vn), "uv": _b64(uv), "bounds": [lo.tolist(), hi.tolist()], "stats": m.stats()})


async def heatmap(request):
    aid = _asset(request)
    res = int(request.query_params.get("res", 32))
    return JSONResponse(build_heatmap(finishing.textured_mesh(aid), None, res))


async def texture(request):
    aid = _asset(request)
    b = await _body(request)
    try:
        return JSONResponse(finishing.texture(aid, b.get("plan"), b.get("style"), int(b.get("size", 512))))
    except (ValueError, RuntimeError) as e:
        return _err(str(e))


async def rig_get(request):
    aid = _asset(request)
    return JSONResponse(finishing.get_rig(aid) or {})


async def rig_post(request):
    aid = _asset(request)
    b = await _body(request)
    try:
        r = finishing.rig(aid, b.get("archetype") or None, b.get("blueprint"))
    except (ValueError, RuntimeError) as e:
        return _err(str(e))
    return JSONResponse({"blueprint": r["blueprint"], "skin": r["skin"], "applied": r["applied"]})


async def finalize(request):
    aid = _asset(request)
    try:
        out = finishing.finalize(aid)
        finishing.package(aid)
        return JSONResponse(out)
    except Exception as e:
        return _err(str(e), 500)


async def package(request):
    aid = _asset(request)
    try:
        return JSONResponse(finishing.package(aid))
    except RuntimeError as e:
        return _err(str(e), 409)


async def file(request):
    aid = _asset(request)
    name = request.path_params["name"]
    if not FILE_RE.match(name):
        raise HTTPException(404)
    p = jobs._dir(aid) / name
    if not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, filename=name if name.endswith((".zip", ".glb", ".fbx", ".stl", ".obj")) else None)


async def index(request):
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


app = Starlette(routes=[
    Route("/", index),
    Route("/api/info", info), Route("/api/assets", assets), Route("/api/generate", generate, methods=["POST"]),
    Route("/api/character", character, methods=["POST"]), Route("/api/character/controls", character_controls),
    Route("/api/assets/{aid}", asset), Route("/api/assets/{aid}/mesh", mesh), Route("/api/assets/{aid}/heatmap", heatmap),
    Route("/api/assets/{aid}/texture", texture, methods=["POST"]),
    Route("/api/assets/{aid}/rig", rig_get), Route("/api/assets/{aid}/rig", rig_post, methods=["POST"]),
    Route("/api/assets/{aid}/finalize", finalize, methods=["POST"]), Route("/api/assets/{aid}/package", package),
    Route("/api/assets/{aid}/files/{name}", file),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
])


def main():
    import uvicorn
    host = os.environ.get("MESHFORGE_UI_HOST", "127.0.0.1")  # loopback by default: the API can run Blender and write files
    uvicorn.run(app, host=host, port=int(os.environ.get("MESHFORGE_UI_PORT", "8080")))


if __name__ == "__main__":
    main()

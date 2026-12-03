"""GPU worker: runs on a free cloud GPU (Colab/Kaggle/HF Space). Serves POST /generate.
Plug the MeshForge model in via MESHFORGE_MODEL (module:function returning (verts, faces))."""
from __future__ import annotations

import base64
import importlib
import os
import tempfile
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .mesh import Mesh, write_obj

TOKEN = os.environ.get("MESHFORGE_WORKER_TOKEN")


def _load_model():
    spec = os.environ.get("MESHFORGE_MODEL")
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


async def generate(request: Request):
    if TOKEN and request.headers.get("authorization") != f"Bearer {TOKEN}":
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    fn = _load_model()
    if fn is None:
        return JSONResponse({"error": "no model configured; set MESHFORGE_MODEL=module:function"}, status_code=501)
    body = await request.json()
    verts, faces = fn(body["prompt"], body.get("image_b64"), body.get("seed", 0))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "o.obj"; write_obj(Mesh(verts, faces), p)
        return JSONResponse({"obj_b64": base64.b64encode(p.read_bytes()).decode()})


async def health(_):
    return JSONResponse({"ok": True, "model": os.environ.get("MESHFORGE_MODEL")})


app = Starlette(routes=[Route("/generate", generate, methods=["POST"]), Route("/health", health)])


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8100")))

"""Generator backends. The MeshForge model runs on a GPU worker (RemoteBackend); the
ProceduralBackend is an offline, deterministic stand-in so the whole pipeline (topology,
UV, heatmap, export, MCP) works and is testable with no GPU or weights."""
from __future__ import annotations

import base64
import os
from typing import Protocol

import httpx

from . import mesh as M
from .mesh import Mesh, read_obj


class Backend(Protocol):
    name: str
    def generate(self, prompt: str, image_b64: str | None = None, seed: int = 0) -> Mesh: ...


class ProceduralBackend:
    """Keyword -> primitive assembly. NOT an AI model; a placeholder for local dev/CI."""
    name = "procedural"

    def generate(self, prompt: str, image_b64: str | None = None, seed: int = 0) -> Mesh:
        p = prompt.lower()
        parts: list[Mesh] = []
        if any(k in p for k in ("ring", "donut", "torus", "bracelet")):
            parts.append(M.torus())
        if any(k in p for k in ("barrel", "can", "cup", "pillar", "column", "vase", "cylinder")):
            parts.append(M.cylinder(0.4, 1.0, 48))
        if any(k in p for k in ("ball", "orb", "sphere", "planet")):
            parts.append(M.uv_sphere(0.5, 48, 32))
        if any(k in p for k in ("crate", "box", "chest", "cube", "block")):
            parts.append(M.box((1, 0.8, 1), 12))
        if "table" in p:
            top = M.box((1.2, 0.08, 0.8), 8)
            top.vertices[:, 1] += 0.7
            legs = []
            for x in (-0.5, 0.5):
                for z in (-0.3, 0.3):
                    leg = M.box((0.08, 0.7, 0.08), 2); leg.vertices[:, 0] += x; leg.vertices[:, 1] += 0.35; leg.vertices[:, 2] += z
                    legs.append(leg)
            parts.append(M.combine([top, *legs]))
        if not parts:
            parts.append(M.uv_sphere(0.5, 64, 40))
        out = parts[0] if len(parts) == 1 else M.combine(parts)
        out.meta.update(backend=self.name, prompt=prompt)
        return out


class RemoteBackend:
    """Calls the MeshForge GPU worker (worker_app.py) running on a free cloud GPU (Colab/Kaggle/HF)."""
    name = "remote"

    def __init__(self, url: str, token: str | None = None, timeout: float = 600):
        self.url, self.token, self.timeout = url.rstrip("/"), token, timeout

    def generate(self, prompt: str, image_b64: str | None = None, seed: int = 0) -> Mesh:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        r = httpx.post(f"{self.url}/generate", json={"prompt": prompt, "image_b64": image_b64, "seed": seed}, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        import tempfile, pathlib
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "m.obj"
            p.write_bytes(base64.b64decode(data["obj_b64"]))
            m = read_obj(p)
        m.meta.update(backend=self.name, prompt=prompt)
        return m


def get_backend() -> Backend:
    url = os.environ.get("MESHFORGE_WORKER_URL")
    if url:
        return RemoteBackend(url, os.environ.get("MESHFORGE_WORKER_TOKEN"))
    return ProceduralBackend()

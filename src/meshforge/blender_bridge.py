"""Headless Blender bridge. Auto-detects Blender; on a fresh cloud box it can fetch a portable build."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

from .mesh import Mesh, write_obj

BLENDER_VERSION_URL = "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz"


def find_blender() -> str | None:
    return os.environ.get("BLENDER_BIN") or shutil.which("blender")


def available() -> bool:
    return find_blender() is not None


def run_pipeline(mesh: Mesh, outputs: dict[str, str], target_tris: int, quad_dominant: bool, watertight: bool, stl_scale: float = 1.0, timeout: int = 900) -> dict:
    exe = find_blender()
    if not exe:
        raise RuntimeError("Blender not found. Set BLENDER_BIN or run deploy/bootstrap_cloud.sh")
    script = Path(str(resources.files("meshforge") / "blender_scripts" / "pipeline.py"))
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.obj"; write_obj(mesh, inp)
        rep = Path(td) / "report.json"
        cfg = Path(td) / "job.json"
        cfg.write_text(json.dumps({"input": str(inp), "outputs": outputs, "target_tris": target_tris, "quad_dominant": quad_dominant, "watertight": watertight, "stl_scale": stl_scale, "report": str(rep)}))
        proc = subprocess.run([exe, "-b", "--factory-startup", "-P", str(script), "--", str(cfg)], capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not rep.exists():
            raise RuntimeError(f"Blender failed ({proc.returncode}): {proc.stderr[-800:] or proc.stdout[-800:]}")
        return json.loads(rep.read_text())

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


def bpy_python() -> str | None:
    """Python interpreter that has the `bpy` wheel installed (alternative to a Blender binary)."""
    return os.environ.get("MESHFORGE_BPY_PYTHON")


def available() -> bool:
    return find_blender() is not None or bpy_python() is not None


def command(script: str | Path, cfg: str | Path) -> list[str]:
    exe = find_blender()
    if exe:
        return [exe, "-b", "--factory-startup", "-P", str(script), "--", str(cfg)]
    py = bpy_python()
    if py:
        return [py, str(script), "--", str(cfg)]
    raise RuntimeError("Blender not found. Set BLENDER_BIN, MESHFORGE_BPY_PYTHON, or run deploy/bootstrap_cloud.sh")


def script_path(name: str) -> Path:
    return Path(str(resources.files("meshforge") / "blender_scripts" / name))


def run_pipeline(mesh: Mesh, outputs: dict[str, str], target_tris: int, quad_dominant: bool, watertight: bool, stl_scale: float = 1.0, timeout: int = 900) -> dict:
    script = script_path("pipeline.py")
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.obj"; write_obj(mesh, inp)
        rep = Path(td) / "report.json"
        cfg = Path(td) / "job.json"
        cfg.write_text(json.dumps({"input": str(inp), "outputs": outputs, "target_tris": target_tris, "quad_dominant": quad_dominant, "watertight": watertight, "stl_scale": stl_scale, "report": str(rep)}))
        proc = subprocess.run(command(script, cfg), capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not rep.exists():
            raise RuntimeError(f"Blender failed ({proc.returncode}): {proc.stderr[-800:] or proc.stdout[-800:]}")
        return json.loads(rep.read_text())

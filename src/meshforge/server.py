"""MeshForge MCP server. Add to Claude (Claude Code / Desktop / Projects connector):
    claude mcp add meshforge -- meshforge-mcp
or run remote:  meshforge-mcp --http  (streamable-http on :8000/mcp)"""
from __future__ import annotations

import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import blender_bridge, jobs
from .texturing import bake_plan
from .topology import PROFILES

mcp = MCPServer(
    "meshforge",
    instructions=(
        "3D asset generation for games and 3D printing. Workflow: generate_model -> wait_for_model -> "
        "get_texture_heatmap -> write a texture plan -> apply_texture_plan -> export paths in get_model. "
        "Profiles: " + ", ".join(f"{p.name} (~{p.target_tris} tris)" for p in PROFILES.values()) + ". "
        "Use profile=print_3d for printable parts (watertight, STL in mm)."
    ),
)


@mcp.tool()
def generate_model(prompt: str, profile: str = "game_prop", image_b64: str | None = None, seed: int = 0) -> dict:
    """Start generating a 3D model from text (and optional base64 reference image). Returns an asset_id immediately."""
    return {"asset_id": jobs.submit_generate(prompt, profile, image_b64, seed), "poll_with": "wait_for_model"}


@mcp.tool()
def wait_for_model(asset_id: str, timeout_s: float = 120) -> dict:
    """Block until the asset is done/failed (or timeout) and return its status, stats and files."""
    return jobs.wait(asset_id, timeout_s)


@mcp.tool()
def get_model(asset_id: str) -> dict:
    """Status, mesh stats, optimizer used (blender or numpy fallback) and absolute file paths."""
    s = jobs.status(asset_id)
    d = Path(jobs.DATA / asset_id).resolve()
    s["paths"] = {f: str(d / f) for f in s.get("files", [])}
    return s


@mcp.tool()
def list_models() -> list[dict]:
    """List all generated assets."""
    return jobs.list_assets()


@mcp.tool()
def get_texture_heatmap(asset_id: str, channels: list[str] | None = None, resolution: int = 32) -> dict:
    """Copyable UV-space heat maps (ascii grids + zones) of curvature, ao, height, up_facing, edge_wear.
    Read them, then author a texture plan."""
    return jobs.heatmap(asset_id, channels, resolution)


@mcp.tool()
def apply_texture_plan(asset_id: str, plan: dict, size: int = 512) -> dict:
    """Bake a texture plan into albedo/roughness/metallic PNGs.
    plan = {"base": {"color":[r,g,b],"roughness":0.6,"metallic":0},
            "zones": {"exposed_top": {...}, "crevice": {...}, "edge_wear": {...}, "flat_body": {...}}}"""
    out = Path(jobs.DATA / asset_id).resolve()
    maps = bake_plan(jobs.load_mesh(asset_id), plan, out, size=int(min(max(size, 64), 4096)))
    jobs.save_texture_plan(asset_id, plan)
    return {"maps": maps}


@mcp.tool()
def service_info() -> dict:
    """Capabilities: backend, whether Blender is available, profiles."""
    import os
    return {"backend": "remote" if os.environ.get("MESHFORGE_WORKER_URL") else "procedural (no model attached)", "blender": blender_bridge.find_blender(), "profiles": {k: v.__dict__ for k, v in PROFILES.items()}}


def main():
    if "--http" in sys.argv:
        mcp.run("streamable-http")
    else:
        mcp.run()


if __name__ == "__main__":
    main()

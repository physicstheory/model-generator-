"""MeshForge MCP server. Add to Claude (Claude Code / Desktop / Projects connector):
    claude mcp add meshforge -- meshforge-mcp
or run remote:  meshforge-mcp --http  (streamable-http on :8000/mcp)"""
from __future__ import annotations

import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from . import blender_bridge, finishing, jobs
from .topology import PROFILES

mcp = MCPServer(
    "meshforge",
    instructions=(
        "3D asset generation for games and 3D printing. Workflow: generate_model -> wait_for_model -> "
        "get_texture_heatmap -> write a texture plan -> apply_texture_plan -> get_rig_blueprint/apply_rig_blueprint -> finalize_asset. "
        "Shortcut: create_asset does everything with presets; get_asset_package returns the whole file for you to finish. "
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
def apply_texture_plan(asset_id: str, plan: dict, size: int = 1024) -> dict:
    """Bake a texture plan into a full PBR set (albedo, normal, roughness, metallic, ao, height; up to 4096px).
    plan = {"material": "wood|metal|stone|leather|fabric|plastic|painted|concrete|generic",   # procedural detail model
            "base": {"color":[r,g,b],"roughness":0.6,"metallic":0},
            "zones": {"exposed_top": {...}, "crevice": {...}, "edge_wear": {...}},          # each {"color","roughness","metallic"}
            "detail": {"scale":1.0,"wear":0.5,"dirt":0.5,"relief":1.0}}                        # optional knobs"""
    return {"maps": finishing.texture(asset_id, plan=plan, size=size)["maps"]}


@mcp.tool()
def create_asset(prompt: str, profile: str = "game_prop", style: str = "painted", rig: str | None = "auto", seed: int = 0) -> dict:
    """ONE-SHOT: generate -> preset texture -> rig proposal -> textured+rigged GLB (if Blender) -> package. Returns the full
    asset package; then refine texture/rig with apply_texture_plan / apply_rig_blueprint and call finalize_asset again.
    style: wood|metal|stone|painted|fabric|plastic|leather|gold.  rig: auto|biped|quadruped|prop|chain|null (none)."""
    return finishing.create_asset(prompt, profile, style, rig, None, seed)


@mcp.tool()
def character_controls() -> dict:
    """Everything you can set when building a human: DNA parameters (standardised, ~N(0,1), clipped to +-3), macro controls, appearance
    keys, expression names, measurement keys, and the description vocabulary the text model understands."""
    from .human import dna as D, text as T
    return {"dna_params": {"face": D.FACE, "body": D.BODY}, "macros": D.MACROS, "appearance": {k: "0..1" for k in T.APP_KEYS},
            "measurements_m": D.MEASURES, "expressions": ["jawOpen", "mouthSmile", "mouthFrown", "browUp", "browDown", "mouthPucker", "cheekPuff", "noseSneer"],
            "vocabulary": {"macro": sorted(T.MACRO_WORDS), "features": sorted(T.MICRO_WORDS), "appearance": sorted(T.APP_WORDS)},
            "notes": "Unknown words are ignored. Base body is an unclothed neutral mannequin: no hair, eyes, teeth or clothing, simple hands (no fingers)."}


@mcp.tool()
def create_character(description: str = "", dna: dict | None = None, appearance: dict | None = None, measurements: dict | None = None,
                     macros: dict | None = None, quality: str = "high", seed: int = 0, wait: bool = True) -> dict:
    """Build a rigged, UV'd, skin-textured HUMANOID (MetaHuman-style: one fixed template deformed by a DNA vector; ~138k tris, 24-bone
    skeleton, expression morph targets, 2k PBR skin maps). Give any of: `description` (e.g. "tall muscular old man, broad jaw, pale, bearded"),
    `measurements` in metres (height, shoulder_width, chest_width, waist_width, hip_width, leg_length, arm_span, head_width, head_height, jaw_width,
    torso_depth), explicit `dna` overrides ({param: value}, see character_controls), `appearance` ({melanin, redness, freckles, stubble, age, oil,
    hair_melanin, lip_color: 0..1}), `macros` ({sex -1..1, age/weight/muscle/height ~-2..2}). quality: preview(1k, ~15s)|high(2k, ~1min)|ultra(4k, ~6min). Then use get_asset_package / finalize_asset for GLB."""
    from .human import build as B
    from .human.dna import dna_dict
    plan = B.plan_character(description, dna, appearance, measurements, seed, macros=macros)
    aid = B.submit_character(plan["dna"], plan["appearance"], name=(description or "character")[:40], prompt=description or "character", quality=quality, seed=seed)
    out = {"asset_id": aid, "plan": {"dna": dna_dict(plan["dna"]), "appearance": plan["appearance"], "interpretation": plan["info"]}}
    if wait:
        out["status"] = jobs.wait(aid, timeout=900)
        out["next"] = "get_asset_package(asset_id) for the whole file; finalize_asset(asset_id) for textured+rigged GLB with morph targets"
    return out


@mcp.tool()
def get_asset_package(asset_id: str) -> dict:
    """THE WHOLE FILE in one call: stats, file paths, heat maps + material zones, texture plan, rig blueprint, what is still
    missing, and a how-to guide. Everything needed to texture, rig and finish the asset yourself."""
    return finishing.package(asset_id)


@mcp.tool()
def auto_texture(asset_id: str, style: str = "painted", size: int = 512) -> dict:
    """Bake a preset material style (wood|metal|stone|painted|fabric|plastic|leather|gold) with wear/crevice zones."""
    return finishing.texture(asset_id, style=style, size=size)


@mcp.tool()
def build_lods(asset_id: str) -> dict:
    """Write an LOD chain (lod0..lod3 = 100%/50%/25%/10% triangles) as OBJ files and return triangle counts."""
    return finishing.lods(asset_id)


@mcp.tool()
def get_rig_blueprint(asset_id: str, archetype: str | None = None) -> dict:
    """Propose a skeleton (joints, hierarchy, limits, IK chains) from the mesh. archetype: biped|quadruped|prop|chain (default: guessed,
    low confidence). Edit joint `head` positions if needed, then call apply_rig_blueprint."""
    r = finishing.rig(asset_id, archetype)
    return {"blueprint": r["blueprint"], "skin": r["skin"]}


@mcp.tool()
def apply_rig_blueprint(asset_id: str, blueprint: dict) -> dict:
    """Validate your (edited) blueprint, recompute bone tails, compute skin weights, and save them. Then call finalize_asset."""
    r = finishing.rig(asset_id, blueprint=blueprint)
    return {"skin": r["skin"], "bones": len(r["blueprint"]["joints"])}


@mcp.tool()
def finalize_asset(asset_id: str, fbx: bool = False) -> dict:
    """Assemble the textured + rigged + skinned GLB (and optional FBX) with headless Blender, refresh bundle.zip, return the package."""
    out = finishing.finalize(asset_id, fbx)
    return {**out, "package": finishing.package(asset_id)}


@mcp.prompt()
def finish_asset(asset_id: str) -> str:
    """Instructions for taking a generated asset all the way to a textured, rigged, game-ready file."""
    return (f"Finish asset {asset_id}: call get_asset_package, read the heat map zones and design a texture plan, apply it with "
            "apply_texture_plan, inspect the rig blueprint (are head/hands/feet inside the mesh, left on +X?), fix joints and "
            "apply_rig_blueprint, then finalize_asset. Report the final file paths and any limits you noticed.")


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

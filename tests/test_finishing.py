import os, tempfile
os.environ["MESHFORGE_DATA"] = tempfile.mkdtemp()
import json, zipfile
import numpy as np
import pytest
from meshforge import blender_bridge, finishing, jobs


def _asset(prompt="a wooden crate", profile="game_prop"):
    a = jobs.submit_generate(prompt, profile)
    assert jobs.wait(a, 60)["state"] == "done"
    return a


def test_package_texture_rig_flow_without_blender():
    a = _asset()
    p = finishing.package(a)
    assert p["rig_proposal_needed"] and "texture (apply_texture_plan or auto_texture)" in p["next_steps"]
    finishing.texture(a, style="wood")
    r = finishing.rig(a, "prop")
    assert r["skin"]["bones"] == 2
    bp = r["blueprint"]; bp["joints"][1]["head"][1] += 0.05          # edit + re-apply
    assert finishing.rig(a, blueprint=bp)["applied"]
    with pytest.raises(ValueError):
        finishing.rig(a, blueprint={**bp, "joints": [bp["joints"][0], {**bp["joints"][1], "parent": "nope"}]})
    p = finishing.package(a)
    assert p["state"]["textured"] and p["state"]["rigged"] and p["next_steps"] == ["finalize_asset"]
    z = zipfile.ZipFile(p["bundle"]).namelist()
    assert {"manifest.json", "AGENT_GUIDE.md", "albedo.png", "rig.json", "weights.npz", "heatmap.json"} <= set(z)


def test_mcp_exposes_finishing_tools():
    import asyncio
    from meshforge.server import mcp
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"create_asset", "get_asset_package", "auto_texture", "get_rig_blueprint", "apply_rig_blueprint", "finalize_asset"} <= names


@pytest.mark.skipif(not blender_bridge.available(), reason="needs Blender")
def test_finalize_builds_skinned_textured_glb():
    import struct
    a = _asset("a standing statue pillar", "game_prop")
    finishing.texture(a, style="metal"); finishing.rig(a, "chain")
    out = finishing.finalize(a)
    b = open(out["glb"], "rb").read()
    j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    assert len(j["skins"][0]["joints"]) == 6 and j["images"] and "JOINTS_0" in j["meshes"][0]["primitives"][0]["attributes"]

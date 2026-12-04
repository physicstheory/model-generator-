import os, tempfile
os.environ["MESHFORGE_DATA"] = tempfile.mkdtemp()
import numpy as np
from meshforge import jobs, mesh as M
from meshforge.topology import decimate_cluster
from meshforge.heatmap import build_heatmap
from meshforge.uv import box_unwrap


def test_primitives_watertight_positive_volume():
    for m in (M.box((1, 1, 1), 3), M.uv_sphere(), M.cylinder(), M.torus()):
        assert m.is_watertight()
        assert m.volume() > 0


def test_decimate_hits_budget():
    s = M.uv_sphere(0.5, 96, 64)
    d = decimate_cluster(s, 2000)
    assert 0 < len(d.faces) <= 2000


def test_heatmap_has_channels_and_zones():
    h = build_heatmap(M.combine([M.box((1, 1, 1), 4)]), resolution=16)
    assert set(h["channels"]) >= {"curvature", "ao", "up_facing"}
    rows = h["channels"]["ao"]["ascii"].split("\n")
    assert len(rows) == 16 and all(len(r) == 16 for r in rows)


def test_end_to_end_game_and_print_and_texture():
    a = jobs.submit_generate("a wooden barrel", "game_prop")
    s = jobs.wait(a, 60)
    assert s["state"] == "done", s
    assert s["stats"]["triangles"] <= 15000
    from meshforge.texturing import bake_plan
    from pathlib import Path
    maps = bake_plan(jobs.load_mesh(a), {"base": {"color": [120, 80, 40]}, "zones": {"edge_wear": {"color": [200, 200, 200], "metallic": 1}}}, Path(jobs.DATA) / a, 64)
    assert all(Path(p).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in maps.values())
    b = jobs.wait(jobs.submit_generate("a sphere", "print_3d"), 60)
    assert b["state"] == "done" and b["stats"]["watertight"]
    assert "model.stl" in b["files"]


def test_mcp_tools_registered():
    import asyncio
    from meshforge.server import mcp
    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert {"generate_model", "get_texture_heatmap", "apply_texture_plan"} <= names


def test_subdivide_preserves_shape_and_budget():
    from meshforge.topology import refine_to_budget, subdivide, make_lods
    b = M.box((1, 1, 1), 2)
    s = subdivide(b, 2)
    assert len(s.faces) == len(b.faces) * 16 and s.is_watertight() and abs(s.volume() - b.volume()) < 1e-9
    r = refine_to_budget(b, 20000)
    assert 8000 < len(r.faces) <= 20000
    lods = make_lods(r)
    assert [len(x.faces) for x in lods] == sorted((len(x.faces) for x in lods), reverse=True)

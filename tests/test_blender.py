import json
import numpy as np
import pytest
from meshforge import blender_bridge

pytestmark = pytest.mark.skipif(not blender_bridge.available(), reason="needs BLENDER_BIN or MESHFORGE_BPY_PYTHON")


def test_ingest_render_matches_training_camera(tmp_path):
    """Blender view silhouette must agree with the numpy renderer used for training (same R, same frame)."""
    from PIL import Image
    from meshforge import mesh as M
    from meshforge.sourcing.ingest import ingest_asset
    from meshforge.train.data import read_any, render_view, sample_surface
    m = M.combine([M.box((1.0, 0.4, 0.6), 4), M.cylinder(0.15, 1.0, 24)])  # asymmetric on purpose
    M.write_obj(m, tmp_path / "a.obj")
    rec = ingest_asset({"uid": "local:a", "path": str(tmp_path / "a.obj")}, tmp_path / "out", n_views=2, res=96, samples=4)
    assert rec is not None
    g = read_any(rec["path"])
    lo, hi = g.bounds()
    assert np.allclose((hi - lo).max(), 1.9, atol=1e-3) and np.allclose((lo + hi) / 2, 0, atol=1e-3)
    surf = sample_surface(g, 80000, np.random.default_rng(0))
    info = json.loads((tmp_path / "out/local_a/views.json").read_text())
    for v in info["views"]:
        a = np.asarray(Image.open(tmp_path / "out/local_a" / v["file"]).convert("RGBA"))[..., 3] > 127
        s = render_view(surf, np.array(v["R"], np.float32), 96).min(0) < 0.999
        assert (a & s).sum() / (a | s).sum() > 0.85

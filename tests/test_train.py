import json
import numpy as np
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
from meshforge.train import cli
from meshforge.train.data import curate, winding_number, geometry_hash, read_any
from meshforge.train.config import load_config
from meshforge.train.trainer import train_vae, train_flow
from meshforge import mesh as M


def test_winding_number_inside_outside():
    s = M.uv_sphere(0.5, 24, 16)
    tris = torch.tensor(s.vertices[s.faces], dtype=torch.float32)
    w = winding_number(torch.tensor([[0, 0, 0], [0.2, 0.1, 0], [1.5, 0, 0]], dtype=torch.float32), tris)
    assert w[0] > 0.9 and w[1] > 0.9 and abs(w[2]) < 0.1


def test_curate_drops_bad_licenses_and_duplicates(tmp_path):
    from meshforge.mesh import write_obj
    a = M.uv_sphere(0.5, 24, 16); write_obj(a, tmp_path / "a.obj"); write_obj(a, tmp_path / "dup.obj")
    write_obj(M.cylinder(0.4, 1.0, 32), tmp_path / "c.obj"); write_obj(M.torus(0.5, 0.2, 24, 12), tmp_path / "nc.obj")
    man = tmp_path / "m.jsonl"
    man.write_text("\n".join(json.dumps(r) for r in [
        {"path": str(tmp_path / "a.obj"), "license": "cc0"}, {"path": str(tmp_path / "dup.obj"), "license": "CC-BY"},
        {"path": str(tmp_path / "c.obj"), "license": "own"}, {"path": str(tmp_path / "nc.obj"), "license": "cc-by-nc"}]))
    rep = curate(man, tmp_path / "out.jsonl", min_faces=100)
    assert rep["kept"] == 2 and rep["rejected"] == {"duplicate": 1, "license_not_allowed": 1}


def test_end_to_end_train_vae_flow_sample(tmp_path):
    man = tmp_path / "synth"; cli.main(["synth", str(man), "-n", "12"])
    cli.main(["curate", str(man / "manifest.jsonl"), str(tmp_path / "cur.jsonl")])
    cli.main(["preprocess", str(tmp_path / "cur.jsonl"), str(tmp_path / "shards"), "--n-surface", "4000", "--n-query", "6000"])
    cfg = load_config("configs/tiny.json", data_dir=str(tmp_path / "shards"), out_dir=str(tmp_path / "run"), steps=150, log_every=1000, ckpt_every=150)
    h = train_vae(cfg)["history"]
    assert np.mean([x["bce"] for x in h[-20:]]) < np.mean([x["bce"] for x in h[:20]]) * 0.8  # it learns
    cfg.train.steps = 40
    f = train_flow(cfg)["history"]
    assert np.isfinite([x["loss"] for x in f]).all()
    from meshforge.train.sample import Generator
    g = Generator(tmp_path / "run")
    z = g.sample_latent(torch.ones(3, 64, 64), steps=4)
    assert z.shape == (1, 32, 8)
    from meshforge.train.evaluate import eval_vae
    r = eval_vae(tmp_path / "run", tmp_path / "shards", max_items=4, grid=24)
    assert 0 <= r["iou"] <= 1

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


def test_text_conditioning_and_pack_views(tmp_path):
    import numpy as np
    from PIL import Image
    man = tmp_path / "synth"; cli.main(["synth", str(man), "-n", "24"])
    cli.main(["curate", str(man / "manifest.jsonl"), str(tmp_path / "cur.jsonl")])
    # fake a render dir for the first asset so ShardDataset takes the renders path
    rec = json.loads((tmp_path / "cur.jsonl").read_text().splitlines()[0])
    rd = tmp_path / "rd"; rd.mkdir()
    R = np.eye(3).tolist()
    Image.fromarray((np.random.rand(40, 40, 4) * 255).astype("uint8"), "RGBA").save(rd / "view_00.png")
    (rd / "views.json").write_text(json.dumps({"views": [{"file": "view_00.png", "R": R}], "pbr": {}}))
    rec["render_dir"] = str(rd)
    lines = (tmp_path / "cur.jsonl").read_text().splitlines(); lines[0] = json.dumps(rec)
    (tmp_path / "cur.jsonl").write_text("\n".join(lines) + "\n")
    cli.main(["preprocess", str(tmp_path / "cur.jsonl"), str(tmp_path / "shards"), "--n-surface", "3000", "--n-query", "4000"])
    assert len(list((tmp_path / "shards").glob("*.views.npz"))) == 1
    from meshforge.train.data import ShardDataset
    ds = ShardDataset(tmp_path / "shards", "flow", 512, image_res=32)
    items = [ds[i] for i in range(len(ds))]
    assert all(it["image"].shape == (3, 32, 32) and it["caption"].startswith("a 3D model made of") for it in items)
    cfg = load_config("configs/tiny_text.json", data_dir=str(tmp_path / "shards"), out_dir=str(tmp_path / "run"), steps=60, log_every=1000, ckpt_every=60)
    train_vae(cfg)
    cfg.train.steps = 30
    train_flow(cfg)
    from meshforge.train.sample import Generator
    g = Generator(tmp_path / "run")
    zt = g.sample_latent(text="a 3D model made of sphere", steps=3)          # text only
    zi = g.sample_latent(image=torch.ones(3, 64, 64), steps=3)               # image only
    zb = g.sample_latent(image=torch.ones(3, 64, 64), text="box", steps=3)   # both
    assert zt.shape == zi.shape == zb.shape == (1, 32, 8)
    assert not torch.allclose(zt, zi)

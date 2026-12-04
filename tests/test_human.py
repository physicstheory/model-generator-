import os, tempfile
os.environ["MESHFORGE_DATA"] = tempfile.mkdtemp()
import json, time
import numpy as np
import pytest
from meshforge import blender_bridge, finishing, jobs
from meshforge.human import build as B, dna as D, learn, text as T
from meshforge.human.template import build_template


@pytest.fixture(scope="module")
def R():
    return B.rigged()


def test_template_is_a_proper_rigged_uv_mesh(R):
    t = R.tpl; m = t.mesh
    assert m.is_watertight() and m.volume() > 0 and 1.70 < m.vertices[:, 1].max() < 1.78
    assert len(m.faces) > 100_000                       # AAA-density base body
    assert m.uvs is not None and m.uvs.shape == (len(m.faces), 3, 2) and m.uvs.min() >= 0 and m.uvs.max() <= 1.0001
    assert np.allclose(t.skin_w.sum(1), 1, atol=1e-4) and t.skin_idx.max() < len(t.bone_names)
    assert R.jnames == list(t.bone_names)
    for k in ("nose_tip", "mouth", "chin", "eye_L", "eye_R", "ear_L", "ear_R"):
        assert k in t.landmarks


def test_dna_deformation_is_sane_and_controls_do_what_they_say(R):
    z = np.zeros(D.N_PARAMS, np.float32)
    base = R.deform(z); mb = D.measure(R, base["vertices"], base["heads"])
    assert np.abs(base["vertices"] - R.tpl.mesh.vertices).max() < 0.01   # zero DNA = template (only the ground snap)
    for name, key, sign in (("height", "height", 1), ("shoulder_width", "shoulder_width", 1), ("hip_width", "hip_width", 1), ("leg_length", "leg_length", 1),
                            ("head_width", "head_width", 1), ("jaw_width", "jaw_width", 1)):
        up = D.dna_from_dict({name: 2}); dn = D.dna_from_dict({name: -2})
        a = D.measure(R, *(lambda d: (d["vertices"], d["heads"]))(R.deform(up)))[key]; b = D.measure(R, *(lambda d: (d["vertices"], d["heads"]))(R.deform(dn)))[key]
        assert a > mb[key] > b, (name, a, mb[key], b)
    rng = np.random.default_rng(0)
    for _ in range(5):
        dna, mac, app = D.sample_dna(rng)
        d = R.deform(dna)
        assert np.isfinite(d["vertices"]).all() and np.isfinite(d["heads"]).all()
        assert abs(d["vertices"][:, 1].min()) < 1e-4 and 1.3 < d["vertices"][:, 1].max() < 2.2
        from meshforge.mesh import Mesh
        assert Mesh(d["vertices"], R.tpl.mesh.faces).volume() > 0
    sym = R.deform(D.dna_from_dict({"jaw_width": 1.5, "shoulder_width": 1, "nose_width": 1, "eye_spacing": 1, "ear_out": 1}))
    L, Rt = sym["heads"][R.jnames.index("L_UpperArm")], sym["heads"][R.jnames.index("R_UpperArm")]
    assert abs(L[0] + Rt[0]) < 1e-4 and abs(L[1] - Rt[1]) < 1e-4
    ex = R.expression_deltas()
    assert {"jawOpen", "mouthSmile", "browUp"} <= set(ex) and all(np.isfinite(v).all() and np.abs(v).max() < 0.08 for v in ex.values())


def test_measurement_fit_hits_targets(R):
    dna, ach = D.fit_measurements(R, {"height": 1.62, "shoulder_width": 0.33, "hip_width": 0.40})
    assert abs(ach["height"] - 1.62) < 0.02 and abs(ach["shoulder_width"] - 0.33) < 0.02 and abs(ach["hip_width"] - 0.40) < 0.02
    with pytest.raises(ValueError):
        D.fit_measurements(R, {"nonsense": 1})


def test_text_vocabulary_and_learned_model():
    dna, app, info = T.parse("a very tall muscular old man with a broad nose, wide-set eyes, pale and bearded")
    d = D.dna_dict(dna)
    assert d["height"] > 1.5 and d["muscle"] > 1.0 and d["nose_width"] > 1.5 and d["eye_spacing"] > 1.5 and d["shoulder_width"] > 0
    assert app["melanin"] < 0.2 and app["stubble"] > 0.9 and app["age"] > 0.8
    f, _, _ = T.parse("a short thin woman")
    assert D.dna_dict(f)["height"] < -1 and D.dna_dict(f)["weight"] < -1 and D.dna_dict(f)["shoulder_width"] < 0
    assert T.parse("gibberish qwerty")[2]["matched"] == []
    pytest.importorskip("torch")
    ck = os.path.join(os.environ["MESHFORGE_DATA"], "t2d.pt")
    rep = learn.train(steps=250, batch=64, out=ck, verbose=False)
    assert rep["dna_mae_model"] < rep["dna_mae_zero"] * 0.95            # beats the prior-mean baseline
    dn, ap, inf = learn.predict("a tall muscular man", ck)
    assert inf["engine"] == "learned" and D.dna_dict(dn)["height"] > 0.3 and D.dna_dict(dn)["muscle"] > 0.3


def test_build_character_end_to_end_with_rest_and_package():
    plan = B.plan_character("a tall old woman, big nose, freckled", macros={"weight": 1.0}, measurements={"height": 1.7}, dna={"jaw_width": -1})
    assert plan["info"]["measurements"]["achieved"]["height"] == pytest.approx(1.7, abs=0.02) and D.dna_dict(plan["dna"])["jaw_width"] == -1
    with pytest.raises(ValueError):
        B.plan_character("x", dna={"nope": 1})
    aid = B.submit_character(plan["dna"], plan["appearance"], prompt="test woman", quality="preview")
    s = jobs.wait(aid, 240)
    assert s["state"] == "done", s
    d = jobs._dir(aid)
    for f in ("model.obj", "textured.obj", "rig.json", "weights.npz", "expressions.npz", "albedo.png", "normal.png", "roughness.png", "metallic.png", "dna.json"):
        assert (d / f).exists(), f
    m = finishing.textured_mesh(aid)
    z = np.load(d / "weights.npz"); bp = json.loads((d / "rig.json").read_text())
    assert len(z["idx"]) == len(m.vertices) and len(bp["joints"]) == 24 and bp["frame"]["units"] == "metres"
    from meshforge import rigging
    assert rigging.validate(bp) == []
    from PIL import Image
    alb = np.asarray(Image.open(d / "albedo.png").convert("RGB"), np.float32)
    assert alb.shape[0] == 1024 and alb.std() > 4          # not a flat fill
    pkg = finishing.package(aid)
    assert pkg["state"]["rigged"] and pkg["state"]["textured"] and pkg["frame"]["units"] == "metres"
    ids = {e["asset_id"]: e for e in jobs.list_assets()}
    assert ids[aid]["profile"] == "character"
    if blender_bridge.available():
        r = finishing.finalize(aid)
        assert r["report"]["bones"] == 24 and len(r["report"]["shape_keys"]) >= 6 and r["report"]["textured"]
        import struct
        b = open(r["glb"], "rb").read(); n = struct.unpack("<I", b[12:16])[0]; gj = json.loads(b[20:20 + n])
        assert gj["meshes"][0]["primitives"][0].get("targets") and len(gj["skins"][0]["joints"]) == 24


def test_character_rest_and_mcp_tools():
    from starlette.testclient import TestClient
    from meshforge.ui_app import app
    c = TestClient(app)
    assert c.post("/api/character", json={"description": "a man", "quality": "bogus"}).status_code == 400
    assert c.post("/api/character", json={"dna": {"nope": 1}}).status_code == 400
    r = c.post("/api/character", json={"description": "a short slim woman", "quality": "preview", "macros": {"age": -1}}).json()
    for _ in range(600):
        if c.get(f"/api/assets/{r['asset_id']}").json()["state"] in ("done", "failed"):
            break
        time.sleep(0.4)
    a = c.get(f"/api/assets/{r['asset_id']}").json()
    assert a["state"] == "done" and a["flags"]["rigged"] and a["flags"]["textured"] and r["dna"]["height"] < 0
    from meshforge import server
    ctl = server.character_controls()
    assert "height" in ctl["dna_params"]["body"] and "jawOpen" in ctl["expressions"] and "broad nose" in ctl["vocabulary"]["features"]

import os, tempfile
os.environ["MESHFORGE_DATA"] = tempfile.mkdtemp()
import base64, time
import numpy as np
from starlette.testclient import TestClient
from meshforge.ui_app import app

c = TestClient(app)


def _make():
    aid = c.post("/api/generate", json={"prompt": "a barrel", "profile": "game_prop"}).json()["asset_id"]
    for _ in range(200):
        if c.get(f"/api/assets/{aid}").json()["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    return aid


def test_ui_flow_and_safety():
    assert c.get("/").status_code == 200 and "MeshForge" in c.get("/").text
    assert c.get("/static/app.js").status_code == 200 and c.get("/static/vendor/three.module.min.js").status_code == 200
    assert "wood" in c.get("/api/info").json()["styles"]
    assert c.post("/api/generate", json={"prompt": ""}).status_code == 400
    assert c.post("/api/generate", json={"prompt": "x", "profile": "nope"}).status_code == 400
    aid = _make()
    a = c.get(f"/api/assets/{aid}").json()
    assert a["state"] == "done" and a["flags"] == {"textured": False, "rigged": False, "finalized": False}
    m = c.get(f"/api/assets/{aid}/mesh").json()
    pos = np.frombuffer(base64.b64decode(m["pos"]), "<f4").reshape(-1, 3)
    assert len(pos) == m["n"] == len(np.frombuffer(base64.b64decode(m["uv"]), "<f4")) // 2
    assert "ao" in c.get(f"/api/assets/{aid}/heatmap?res=16").json()["channels"]
    assert c.post(f"/api/assets/{aid}/texture", json={"style": "wood"}).status_code == 200
    assert c.post(f"/api/assets/{aid}/texture", json={"style": "nope"}).status_code == 400
    r = c.post(f"/api/assets/{aid}/rig", json={"archetype": "prop"}).json()
    assert r["applied"] is False and r["skin"]["bones"] == 2
    bp = r["blueprint"]; bp["joints"][1]["head"][1] += 0.02
    assert c.post(f"/api/assets/{aid}/rig", json={"blueprint": bp}).json()["applied"] is True
    bp["joints"][1]["parent"] = "ghost"
    assert c.post(f"/api/assets/{aid}/rig", json={"blueprint": bp}).status_code == 400
    p = c.get(f"/api/assets/{aid}/package").json()
    assert p["state"]["textured"] and p["state"]["rigged"]
    assert c.get(f"/api/assets/{aid}/files/albedo.png").content[:4] == b"\x89PNG"
    assert c.get(f"/api/assets/{aid}/files/bundle.zip").status_code == 200
    # path traversal / unknown ids / disallowed names
    assert c.get(f"/api/assets/{aid}/files/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert c.get(f"/api/assets/{aid}/files/status.json").status_code == 200  # allowed type, inside asset dir only
    assert c.get("/api/assets/..%2F..%2Fx").status_code == 404
    assert c.get("/api/assets/doesnotexist").status_code == 404

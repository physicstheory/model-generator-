import gzip, io, json
import httpx
import pytest
from meshforge.sourcing import sources as S


def _transport():
    meta = {"u1": {"license": "by", "name": "chair", "tags": [{"name": "wood"}], "user": {"displayName": "Ann"}, "viewerUrl": "http://x/u1"},
            "u2": {"license": "by-nc", "name": "nc thing", "tags": []}, "u3": {"license": "cc0", "name": "rock", "tags": []}}
    paths = {k: f"glbs/000-000/{k}.glb" for k in meta}
    gz = lambda o: gzip.compress(json.dumps(o).encode())
    def h(req: httpx.Request):
        u = str(req.url)
        if u.endswith("metadata/000-000.json.gz"): return httpx.Response(200, content=gz(meta))
        if u.endswith("object-paths.json.gz"): return httpx.Response(200, content=gz(paths))
        if u.endswith(".glb"): return httpx.Response(200, content=b"glTFdata" + u.encode())
        if u.endswith("/assets?t=models") or "assets" in u and "t=models" in u: return httpx.Response(200, json={"Chair_01": {"name": "Chair 01", "tags": ["wood"], "categories": ["furniture"], "authors": {"Bob": "All"}}})
        if "/files/Chair_01" in u: return httpx.Response(200, json={"gltf": {"1k": {"gltf": {"url": "https://dl/x/Chair_01.gltf", "include": {"c.bin": {"url": "https://dl/x/c.bin", "md5": "d41d8cd98f00b204e9800998ecf8427e"}}}}}})
        if u.startswith("https://dl/"): return httpx.Response(200, content=b"" if u.endswith(".bin") else b"{}")
        return httpx.Response(404)
    return httpx.MockTransport(h)


def test_objaverse_filters_license_before_download(tmp_path):
    recs = list(S.objaverse(tmp_path, limit=10, licenses=("cc0", "cc-by"), transport=_transport()))
    assert {r["uid"] for r in recs} == {"objaverse:u1", "objaverse:u3"}  # by-nc never downloaded
    assert not (tmp_path / "objaverse" / "u2.glb").exists()
    assert recs[0]["license"] == "cc-by" and recs[0]["author"] == "Ann" and "wood" in recs[0]["caption"]


def test_polyhaven_cc0_and_checksum(tmp_path):
    r = list(S.polyhaven(tmp_path, transport=_transport()))
    assert r[0]["license"] == "cc0" and (tmp_path / "polyhaven/Chair_01/c.bin").exists()


def test_manifest_dedupe_and_attribution(tmp_path):
    recs = list(S.objaverse(tmp_path, transport=_transport()))
    m = tmp_path / "m.jsonl"
    assert S.write_manifest(iter(recs), m) == 2 and S.write_manifest(iter(recs), m) == 0
    assert S.write_attribution(m, tmp_path / "A.md") == 2 and "Ann" in (tmp_path / "A.md").read_text()


def test_local_requires_license(tmp_path):
    (tmp_path / "a.glb").write_bytes(b"x"); (tmp_path / "b.glb").write_bytes(b"x")
    (tmp_path / "licenses.json").write_text(json.dumps({"a.glb": {"license": "OWN"}}))
    assert [r["uid"] for r in S.local(tmp_path)] == ["local:a"]

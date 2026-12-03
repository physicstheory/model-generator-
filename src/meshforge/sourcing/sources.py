"""Open-source mesh connectors. Each yields manifest records:
   {uid, source, path, license, author, url, name, tags, caption}
License strings are normalised to the vocabulary used by train.data.ALLOWED_LICENSES
('cc0', 'cc-by', 'cc-by-sa', 'cc-by-nc', ...). Only records passing the allowlist ever reach training.
Downloads are resumable (skip existing), checksum-verified where the source provides hashes."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Iterator

import httpx

HF = "https://huggingface.co/datasets/allenai/objaverse/resolve/main"
OBJAVERSE_LICENSES = {"cc0": "cc0", "by": "cc-by", "by-sa": "cc-by-sa", "by-nc": "cc-by-nc", "by-nc-sa": "cc-by-nc-sa", "by-nd": "cc-by-nd", "by-nc-nd": "cc-by-nc-nd"}


def _client(transport=None, timeout=120.0) -> httpx.Client:
    return httpx.Client(follow_redirects=True, timeout=timeout, transport=transport, headers={"User-Agent": "meshforge-dataset-builder"})


def _download(c: httpx.Client, url: str, dest: Path, md5: str | None = None) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.md5()
    with c.stream("GET", url) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk); h.update(chunk)
    if md5 and h.hexdigest() != md5:
        tmp.unlink(missing_ok=True)
        raise IOError(f"checksum mismatch for {url}")
    tmp.replace(dest)
    return dest


def caption_from(name: str, tags: list[str], category: str | None = None) -> str:
    """Fallback caption from metadata. Replace/augment with a VLM captioner (captions.py)."""
    words = [name.strip()] + [t for t in tags if t.lower() not in name.lower()][:4]
    s = ", ".join(w for w in words if w)
    return f"a 3D model of {s}" if s else "a 3D model"


# -- Poly Haven: every model is CC0 -------------------------------------------------
def polyhaven(out_dir: str | Path, limit: int | None = None, res: str = "1k", transport=None) -> Iterator[dict]:
    out = Path(out_dir) / "polyhaven"
    with _client(transport) as c:
        assets = c.get("https://api.polyhaven.com/assets", params={"t": "models"}).json()
        for i, (aid, meta) in enumerate(sorted(assets.items())):
            if limit is not None and i >= limit:
                return
            try:
                files = c.get(f"https://api.polyhaven.com/files/{aid}").json()["gltf"][res]["gltf"]
                d = out / aid
                main = _download(c, files["url"], d / Path(files["url"]).name)
                for rel, info in files.get("include", {}).items():
                    _download(c, info["url"], d / rel, info.get("md5"))
            except Exception as e:  # keep going; one bad asset must not kill a crawl
                print(f"[polyhaven] skip {aid}: {e}")
                continue
            tags = meta.get("tags", []) + meta.get("categories", [])
            yield {"uid": f"polyhaven:{aid}", "source": "polyhaven", "path": str(main), "license": "cc0", "author": ", ".join(meta.get("authors", {})), "url": f"https://polyhaven.com/a/{aid}", "name": meta["name"], "tags": tags, "caption": caption_from(meta["name"], tags)}


# -- Objaverse (HF mirror): per-asset licenses, mostly CC-BY ------------------------
def objaverse(out_dir: str | Path, limit: int = 1000, shard: str = "000-000", licenses: tuple[str, ...] = ("cc0", "cc-by"), transport=None) -> Iterator[dict]:
    """Streams assets from one metadata shard (5000 assets each). License is filtered BEFORE download."""
    out = Path(out_dir) / "objaverse"
    with _client(transport) as c:
        meta = json.load(gzip.open(io.BytesIO(c.get(f"{HF}/metadata/{shard}.json.gz").content)))
        paths = json.load(gzip.open(io.BytesIO(c.get(f"{HF}/object-paths.json.gz").content)))
        n = 0
        for uid, m in meta.items():
            lic = OBJAVERSE_LICENSES.get(str(m.get("license")), "unknown")
            if lic not in licenses or uid not in paths:
                continue
            if n >= limit:
                return
            try:
                p = _download(c, f"{HF}/{paths[uid]}", out / f"{uid}.glb")
            except Exception as e:
                print(f"[objaverse] skip {uid}: {e}")
                continue
            n += 1
            tags = [t["name"] for t in m.get("tags", [])]
            cats = [t["name"] for t in m.get("categories", [])]
            yield {"uid": f"objaverse:{uid}", "source": "objaverse", "path": str(p), "license": lic, "author": (m.get("user") or {}).get("displayName", ""), "url": m.get("viewerUrl", ""), "name": m.get("name", ""), "tags": tags + cats, "caption": caption_from(m.get("name", ""), tags + cats)}


# -- Sketchfab: downloadable CC models, needs SKETCHFAB_TOKEN ------------------------
SKETCHFAB_LICENSES = {"cc0": "cc0", "by": "cc-by", "by-sa": "cc-by-sa", "by-nc": "cc-by-nc", "by-nd": "cc-by-nd", "by-nc-sa": "cc-by-nc-sa", "by-nc-nd": "cc-by-nc-nd"}


def sketchfab(out_dir: str | Path, query: str, limit: int = 100, licenses: tuple[str, ...] = ("cc0", "cc-by"), token: str | None = None, transport=None) -> Iterator[dict]:
    token = token or os.environ.get("SKETCHFAB_TOKEN")
    if not token:
        raise RuntimeError("set SKETCHFAB_TOKEN (free account API token). Respect Sketchfab's API terms for bulk use.")
    out = Path(out_dir) / "sketchfab"
    hdr = {"Authorization": f"Token {token}"}
    inv = {v: k for k, v in SKETCHFAB_LICENSES.items()}
    with _client(transport) as c:
        n = 0
        for lic_name in licenses:
            slug = inv.get(lic_name)
            url, params = "https://api.sketchfab.com/v3/search", {"type": "models", "q": query, "downloadable": "true", "count": 24, "license": slug}
            while url and n < limit:
                r = c.get(url, params={k: v for k, v in params.items() if v}, headers=hdr).json()
                for m in r.get("results", []):
                    lic = SKETCHFAB_LICENSES.get((m.get("license") or {}).get("slug"), "unknown")
                    if lic not in licenses or n >= limit:
                        continue
                    try:
                        dl = c.get(f"https://api.sketchfab.com/v3/models/{m['uid']}/download", headers=hdr).json()["glb"]["url"]
                        p = _download(c, dl, out / f"{m['uid']}.glb")
                    except Exception as e:
                        print(f"[sketchfab] skip {m['uid']}: {e}")
                        continue
                    n += 1
                    tags = [t["name"] for t in m.get("tags", [])]
                    yield {"uid": f"sketchfab:{m['uid']}", "source": "sketchfab", "path": str(p), "license": lic, "author": (m.get("user") or {}).get("displayName", ""), "url": m.get("viewerUrl", ""), "name": m.get("name", ""), "tags": tags, "caption": caption_from(m.get("name", ""), tags)}
                url, params = r.get("next"), {}


# -- Local directory with a licenses.json sidecar ({"file.glb": {"license": "own", ...}}) --
def local(root: str | Path, default_license: str | None = None) -> Iterator[dict]:
    root = Path(root)
    side = json.loads((root / "licenses.json").read_text()) if (root / "licenses.json").exists() else {}
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in {".glb", ".gltf", ".obj", ".fbx", ".ply", ".stl", ".blend"}:
            continue
        info = side.get(p.name, {})
        lic = info.get("license", default_license)
        if not lic:
            print(f"[local] skip {p.name}: no license declared")
            continue
        yield {"uid": f"local:{p.stem}", "source": "local", "path": str(p), "license": lic.lower(), "author": info.get("author", ""), "url": info.get("url", ""), "name": p.stem, "tags": info.get("tags", []), "caption": info.get("caption") or caption_from(p.stem.replace("_", " "), info.get("tags", []))}


def write_manifest(records: Iterator[dict], manifest: str | Path, append: bool = True) -> int:
    seen = set()
    manifest = Path(manifest)
    if append and manifest.exists():
        seen = {json.loads(l)["uid"] for l in manifest.read_text().splitlines() if l.strip()}
    n = 0
    with open(manifest, "a" if append else "w") as f:
        for r in records:
            if r["uid"] in seen:
                continue
            f.write(json.dumps(r) + "\n"); f.flush(); n += 1
    return n


def write_attribution(manifest: str | Path, out: str | Path) -> int:
    """ATTRIBUTIONS.md for CC-BY assets: who made what, under which license, where from."""
    rows = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    lines = ["# Dataset attributions", "", "| Asset | Author | License | Source |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.get('name','')} | {r.get('author','')} | {r['license']} | {r.get('url') or r['source']} |")
    Path(out).write_text("\n".join(lines) + "\n")
    return len(rows)

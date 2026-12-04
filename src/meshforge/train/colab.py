"""Helpers for the Colab notebook (notebooks/meshforge_train_colab.ipynb). Pure functions, testable off Colab.

Design for free Colab: sessions die without warning, so everything is idempotent and resumable.
Raw data, renders, shards and checkpoints all live under WORK (put it on Google Drive); re-running any
cell skips finished work and training resumes from the last checkpoint.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

BLENDER_URL = "https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz"


def in_colab() -> bool:
    return "google.colab" in sys.modules


def gpu_info() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"gpu": p.name, "gb": round(p.total_memory / 2**30, 1), "bf16": torch.cuda.is_bf16_supported()}
    except ImportError:
        pass
    return {"gpu": None, "gb": 0, "bf16": False}


def pick_config(info: dict, repo: str | Path = ".") -> str:
    """tiny on CPU (pipeline check only), colab for <=24 GB GPUs (T4/L4), base above."""
    c = Path(repo) / "configs"
    if not info["gpu"]:
        return str(c / "tiny_text.json")
    return str(c / ("colab.json" if info["gb"] <= 24 else "base.json"))


def install_blender(dest: str = "/opt") -> str:
    """Portable Blender (no apt needed beyond runtime libs). Sets BLENDER_BIN. ~350 MB download, cached under dest."""
    exe = Path(dest) / "blender-4.2.3-linux-x64" / "blender"
    if not exe.exists():
        subprocess.run("apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libsm6 libxkbcommon0 xz-utils", shell=True, check=False)
        tgz = Path("/tmp/blender.tar.xz")
        urllib.request.urlretrieve(BLENDER_URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(dest)
        tgz.unlink()
    os.environ["BLENDER_BIN"] = str(exe)
    return str(exe)


def authed_repo_url(url: str, token: str | None) -> str:
    """Inject a token for private repos without printing it. Use a Colab Secret named GITHUB_TOKEN."""
    return re.sub(r"^https://", f"https://x-access-token:{token}@", url) if token else url


def stage_done(work: Path, name: str) -> bool:
    return (work / f".done_{name}").exists()


def mark_done(work: Path, name: str) -> None:
    (work / f".done_{name}").write_text("ok")


def build_dataset(work: str | Path, sources: dict, views=8, res=256, samples=32, workers=2, require_pbr=False, hdri_dir=None, force=False) -> dict:
    """source -> Blender PBR ingest -> caption -> curate -> preprocess. Idempotent per stage.

    sources = {"polyhaven": {"limit": 300}, "objaverse": {"limit": 2000, "shard": "000-000", "licenses": ["cc0","cc-by"]},
               "sketchfab": {"query": "...", "limit": 200}, "local": {"root": "...", "license": "own"}}
    """
    from ..sourcing import sources as S
    from ..sourcing.captions import caption_manifest
    from ..sourcing.ingest import ingest_manifest
    from .data import curate, preprocess_all
    w = Path(work); (w / "raw").mkdir(parents=True, exist_ok=True)
    man, ing, cap, cur, shards = w / "raw/manifest.jsonl", w / "ingested.jsonl", w / "captioned.jsonl", w / "curated.jsonl", w / "shards"
    out: dict = {}
    if force or not stage_done(w, "source"):
        n = 0
        for kind, kw in sources.items():
            kw = dict(kw)
            lic = tuple(kw.pop("licenses", ("cc0", "cc-by")))
            gen = {"polyhaven": lambda: S.polyhaven(w / "raw", **kw), "objaverse": lambda: S.objaverse(w / "raw", licenses=lic, **kw),
                   "sketchfab": lambda: S.sketchfab(w / "raw", licenses=lic, **kw), "local": lambda: S.local(kw["root"], kw.get("license"))}[kind]()
            n += S.write_manifest(gen, man)
        out["downloaded_new"] = n; mark_done(w, "source")
    if force or not stage_done(w, "ingest"):
        out["ingest"] = ingest_manifest(man, ing, w / "ing", workers, require_pbr, n_views=views, res=res, samples=samples, hdri_dir=hdri_dir); mark_done(w, "ingest")
    if force or not stage_done(w, "caption"):
        out["caption"] = caption_manifest(ing, cap); mark_done(w, "caption")
    if force or not stage_done(w, "curate"):
        out["curate"] = curate(cap, cur); mark_done(w, "curate")
    if force or not stage_done(w, "preprocess"):
        out["shards"] = preprocess_all(cur, shards, device="cuda" if gpu_info()["gpu"] else "cpu"); mark_done(w, "preprocess")
    out["total_shards"] = len([p for p in shards.glob("*.npz") if not p.name.endswith(".views.npz")]) if shards.exists() else 0
    return out


def smoke_dataset(work: str | Path, n: int = 24) -> dict:
    """No network, no Blender: synthetic shapes. Verifies the notebook end to end; the result is not a useful model."""
    from .data import curate, preprocess_all
    from .synth import make_dataset
    w = Path(work); w.mkdir(parents=True, exist_ok=True)
    man = make_dataset(w / "synth", n)
    rep = curate(man, w / "curated.jsonl")
    preprocess_all(w / "curated.jsonl", w / "shards", n_surface=4000, n_query=6000)
    return rep


def train(work: str | Path, config: str, stage: str, steps: int, max_minutes: float, **overrides) -> dict:
    from .config import load_config
    from .trainer import train_flow, train_vae
    w = Path(work)
    cfg = load_config(config, data_dir=str(w / "shards"), out_dir=str(w / "run"), steps=steps, max_minutes=max_minutes, **overrides)
    r = (train_vae if stage == "vae" else train_flow)(cfg)
    h = r["history"]
    return {"steps_this_session": len(h), "last": h[-1] if h else None, "ckpt": r["ckpt"]}


def package_run(work: str | Path, out_zip: str | Path) -> str:
    """Bundle checkpoints + training manifest for download / the GPU worker (MESHFORGE_RUN)."""
    run = Path(work) / "run"
    stage = Path(work) / "_package"; shutil.rmtree(stage, ignore_errors=True); stage.mkdir()
    for f in ("vae.pt", "flow.pt"):
        if (run / f).exists():
            shutil.copy(run / f, stage / f)
    if (Path(work) / "curated.jsonl").exists():
        shutil.copy(Path(work) / "curated.jsonl", stage / "training_manifest.jsonl")  # provenance + licenses of everything trained on
    return shutil.make_archive(str(out_zip).removesuffix(".zip"), "zip", stage)


def start_tunnel(port: int = 8100) -> str | None:
    """Free public URL via cloudflared quick tunnel (no account). Returns https://*.trycloudflare.com or None."""
    exe = Path("/tmp/cloudflared")
    if not exe.exists():
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", exe)
        exe.chmod(0o755)
    p = subprocess.Popen([str(exe), "tunnel", "--url", f"http://localhost:{port}", "--no-autoupdate"], stderr=subprocess.PIPE, text=True)
    for line in p.stderr:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m:
            return m.group(0)
    return None


def split_val(work: str | Path, frac: float = 0.05, min_val: int = 1) -> dict:
    """Move a deterministic held-out slice of shards to shards_val/ (idempotent). Never trained on; used by eval."""
    w = Path(work); tr, va = w / "shards", w / "shards_val"
    if va.exists():
        return {"train": len(_n(tr)), "val": len(_n(va)), "note": "already split"}
    files = _n(tr)
    if len(files) < 10:
        return {"train": len(files), "val": 0, "note": "too few shards to hold any out"}
    k = max(min_val, int(len(files) * frac))
    va.mkdir()
    for f in files[-k:]:  # shard names are content hashes, so this is an arbitrary but fixed subset
        for g in (f, f.with_suffix(".views.npz")):
            if g.exists():
                shutil.move(str(g), va / g.name)
    return {"train": len(files) - k, "val": k}


def _n(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*.npz") if not p.name.endswith(".views.npz")) if d.exists() else []

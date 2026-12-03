"""Blender ingest: raw downloaded asset -> normalised geometry.obj + PBR-lit views + views.json,
then packs the views into the shard format the trainer reads."""
from __future__ import annotations

import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import blender_bridge
from ..licenses import ALLOWED_LICENSES


def ingest_asset(rec: dict, root: str | Path, n_views: int = 8, res: int = 256, samples: int = 48, hdri_dir: str | None = None, seed: int = 0, timeout: int = 1200) -> dict | None:
    """Returns the updated record (with geometry/render_dir/pbr) or None if the asset failed."""
    uid = rec["uid"].replace(":", "_").replace("/", "_")
    out = Path(root) / uid
    if (out / "views.json").exists():
        info = json.loads((out / "views.json").read_text())
    else:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "cfg.json"
            cfg.write_text(json.dumps({"input": rec["path"], "out_dir": str(out), "n_views": n_views, "res": res, "samples": samples, "hdri_dir": hdri_dir, "seed": seed}))
            try:
                p = subprocess.run(blender_bridge.command(blender_bridge.script_path("prepare_asset.py"), cfg), capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                print(f"[ingest] timeout {rec['uid']}"); return None
        if p.returncode != 0 or not (out / "views.json").exists():
            print(f"[ingest] failed {rec['uid']}: {(p.stderr or p.stdout)[-300:]}"); return None
        info = json.loads((out / "views.json").read_text())
    rec = dict(rec, path=str(out / "geometry.obj"), original_path=rec["path"], render_dir=str(out), pbr=info["pbr"])
    return rec


def ingest_manifest(manifest: str | Path, out_manifest: str | Path, root: str | Path, workers: int = 2, require_pbr: bool = False, allow=ALLOWED_LICENSES, **kw) -> dict:
    recs = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    n_in = len(recs)
    recs = [r for r in recs if str(r.get("license", "")).lower() in {a.lower() for a in allow}]  # never spend Blender time on unusable licenses
    with ThreadPoolExecutor(workers) as ex:
        done = list(ex.map(lambda r: ingest_asset(r, root, **kw), recs))
    ok = [r for r in done if r]
    if require_pbr:
        ok = [r for r in ok if r["pbr"]["pbr_ready"]]
    Path(out_manifest).write_text("".join(json.dumps(r) + "\n" for r in ok))
    return {"input": n_in, "license_filtered": n_in - len(recs), "ingested": len(ok), "failed": sum(r is None for r in done)}


def pack_views(render_dir: str | Path, out_npz: str | Path, image_res: int) -> int:
    """PNG views -> uint8 (V,3,H,W) on a WHITE background + rotations (V,3,3) in one npz."""
    from PIL import Image
    info = json.loads((Path(render_dir) / "views.json").read_text())
    imgs, rots = [], []
    for v in info["views"]:
        im = Image.open(Path(render_dir) / v["file"]).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
        imgs.append(np.asarray(bg.convert("RGB").resize((image_res, image_res), Image.LANCZOS)).transpose(2, 0, 1))
        rots.append(v["R"])
    np.savez_compressed(out_npz, images=np.stack(imgs).astype(np.uint8), rots=np.array(rots, dtype=np.float32))
    return len(imgs)

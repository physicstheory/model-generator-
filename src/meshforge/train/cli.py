"""meshforge-train <command>  — end-to-end training pipeline.

  source      download open-license meshes: polyhaven | objaverse | sketchfab | local  -> manifest.jsonl
  ingest      Blender: normalise + PBR-render views for every asset (headless, parallel)
  caption     captions for text-to-3D (VLM hook or metadata fallback)
  attribution write ATTRIBUTIONS.md for a manifest
  synth       make a synthetic toy dataset (smoke test only)
  curate      license/quality filter + dedupe a manifest.jsonl
  preprocess  curated.jsonl -> npz shards (surface points, occupancy queries)
  vae         stage 1: train the shape VAE
  flow        stage 2: train the image-conditioned flow transformer
  eval        VAE reconstruction metrics + release gate
  sample      image -> mesh with a trained run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="meshforge-train")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source"); s.add_argument("kind", choices=["polyhaven", "objaverse", "sketchfab", "local"]); s.add_argument("out_dir"); s.add_argument("--manifest", default=None); s.add_argument("--limit", type=int, default=100); s.add_argument("--shard", default="000-000"); s.add_argument("--query", default="furniture"); s.add_argument("--root", default=None); s.add_argument("--license", default=None); s.add_argument("--licenses", nargs="*", default=["cc0", "cc-by"])
    s = sub.add_parser("ingest"); s.add_argument("manifest"); s.add_argument("out_manifest"); s.add_argument("root"); s.add_argument("--views", type=int, default=8); s.add_argument("--res", type=int, default=256); s.add_argument("--samples", type=int, default=48); s.add_argument("--workers", type=int, default=2); s.add_argument("--hdri-dir", default=None); s.add_argument("--require-pbr", action="store_true")
    s = sub.add_parser("caption"); s.add_argument("manifest"); s.add_argument("out")
    s = sub.add_parser("attribution"); s.add_argument("manifest"); s.add_argument("out")
    s = sub.add_parser("synth"); s.add_argument("out"); s.add_argument("-n", type=int, default=64)
    s = sub.add_parser("curate"); s.add_argument("manifest"); s.add_argument("out"); s.add_argument("--allow", nargs="*")
    s = sub.add_parser("preprocess"); s.add_argument("curated"); s.add_argument("shards"); s.add_argument("--n-surface", type=int, default=40000); s.add_argument("--n-query", type=int, default=40000); s.add_argument("--device", default="cpu")
    for name in ("vae", "flow"):
        s = sub.add_parser(name); s.add_argument("--config", required=True); s.add_argument("--set", nargs="*", default=[], help="train overrides key=value")
    s = sub.add_parser("eval"); s.add_argument("run"); s.add_argument("shards")
    s = sub.add_parser("sample"); s.add_argument("run"); s.add_argument("image"); s.add_argument("out"); s.add_argument("--grid", type=int, default=128); s.add_argument("--steps", type=int, default=50); s.add_argument("--guidance", type=float, default=5.0)
    a = ap.parse_args(argv)

    if a.cmd == "source":
        from ..sourcing import sources as S
        man = a.manifest or f"{a.out_dir}/manifest.jsonl"
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        lic = tuple(a.licenses)
        gen = {"polyhaven": lambda: S.polyhaven(a.out_dir, a.limit), "objaverse": lambda: S.objaverse(a.out_dir, a.limit, a.shard, lic), "sketchfab": lambda: S.sketchfab(a.out_dir, a.query, a.limit, lic), "local": lambda: S.local(a.root or a.out_dir, a.license)}[a.kind]()
        print(S.write_manifest(gen, man), "new assets ->", man)
    elif a.cmd == "ingest":
        from ..sourcing.ingest import ingest_manifest
        print(json.dumps(ingest_manifest(a.manifest, a.out_manifest, a.root, a.workers, a.require_pbr, n_views=a.views, res=a.res, samples=a.samples, hdri_dir=a.hdri_dir)))
    elif a.cmd == "caption":
        from ..sourcing.captions import caption_manifest
        print(json.dumps(caption_manifest(a.manifest, a.out)))
    elif a.cmd == "attribution":
        from ..sourcing.sources import write_attribution
        print(write_attribution(a.manifest, a.out), "entries")
    elif a.cmd == "synth":
        from .synth import make_dataset
        print(make_dataset(a.out, a.n))
    elif a.cmd == "curate":
        from .data import ALLOWED_LICENSES, curate
        print(json.dumps(curate(a.manifest, a.out, set(a.allow) if a.allow else ALLOWED_LICENSES)))
    elif a.cmd == "preprocess":
        from .data import preprocess_all
        print(preprocess_all(a.curated, a.shards, n_surface=a.n_surface, n_query=a.n_query, device=a.device), "shards")
    elif a.cmd in ("vae", "flow"):
        from .config import load_config
        from .trainer import train_flow, train_vae
        ov = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            ov[k] = json.loads(v) if v[:1] in "0123456789-[{tf" else v
        cfg = load_config(a.config, **ov)
        (train_vae if a.cmd == "vae" else train_flow)(cfg)
    elif a.cmd == "eval":
        from .evaluate import eval_vae, release_gate
        print(json.dumps(release_gate(eval_vae(a.run, a.shards)), indent=2))
    elif a.cmd == "sample":
        from ..mesh import write_obj
        from .sample import Generator, prepare_image
        g = Generator(a.run)
        m = g.generate(prepare_image(open(a.image, "rb").read(), g.fc.image_res), None, a.steps, a.guidance, a.grid)
        write_obj(m, a.out); print(m.stats())


if __name__ == "__main__":
    sys.exit(main())

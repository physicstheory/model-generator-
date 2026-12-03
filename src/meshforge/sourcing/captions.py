"""Captions for text-to-3D training. Priority: VLM captioner hook on a rendered view -> source metadata fallback.

MESHFORGE_CAPTIONER=module:function  with  function(png_bytes: bytes, hint: str) -> str
(e.g. a Qwen2.5-VL wrapper; ask for: object type, materials, colours, style, no background/camera words.)
Several diverse captions per asset (short + long) improve prompt robustness; this stores one, extend as needed."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path


def _hook():
    spec = os.environ.get("MESHFORGE_CAPTIONER")
    if not spec:
        return None
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def caption_manifest(manifest: str | Path, out: str | Path) -> dict:
    fn = _hook()
    recs = [json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    n_vlm = 0
    for r in recs:
        view = Path(r.get("render_dir", "")) / "view_00.png"
        if fn and view.exists():
            hint = f"{r.get('name','')}; tags: {', '.join(r.get('tags', [])[:8])}"
            try:
                cap = fn(view.read_bytes(), hint).strip()
                if cap:
                    r["caption"] = cap; r["caption_source"] = "vlm"; n_vlm += 1
                    continue
            except Exception as e:
                print(f"[caption] {r['uid']}: {e}")
        r.setdefault("caption_source", "metadata")
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in recs))
    return {"total": len(recs), "vlm": n_vlm, "metadata_fallback": len(recs) - n_vlm}

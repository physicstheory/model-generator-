"""Metrics: volumetric IoU, Chamfer distance, F-score. Used to gate checkpoints before release."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..mesh import Mesh
from .data import sample_surface
from .model import ShapeVAE, VAEConfig


def chamfer_fscore(a: np.ndarray, b: np.ndarray, tau: float = 0.02) -> dict:
    A, B = torch.tensor(a), torch.tensor(b)
    d = torch.cdist(A, B)
    da, db = d.min(1).values, d.min(0).values
    p, r = (da < tau).float().mean().item(), (db < tau).float().mean().item()
    return {"chamfer_l2": (da.pow(2).mean() + db.pow(2).mean()).item(), "fscore": 2 * p * r / max(p + r, 1e-9)}


@torch.no_grad()
def eval_vae(run_dir: str | Path, shard_dir: str | Path, max_items: int = 64, grid: int = 64) -> dict:
    from skimage.measure import marching_cubes
    run = Path(run_dir)
    ck = torch.load(run / "vae.pt", map_location="cpu")
    vae = ShapeVAE(VAEConfig(**ck["cfg"]["VAEConfig"])).eval(); vae.load_state_dict(ck["model"])
    ious, cds, fs = [], [], []
    rng = np.random.default_rng(0)
    for f in sorted(Path(shard_dir).glob("*.npz"))[:max_items]:
        d = np.load(f)
        s = torch.from_numpy(d["surface"][rng.choice(len(d["surface"]), 4096)])[None]
        z, _ = vae.encode(s, sample=False)
        q = torch.from_numpy(d["queries"])[None]
        pred = vae.decode(z, q)[0] > 0
        gt = torch.from_numpy(d["occ"])
        ious.append(((pred & gt).sum() / (pred | gt).sum().clamp(min=1)).item())
        ax = torch.linspace(-1, 1, grid)
        g = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(1, -1, 3)
        vol = vae.decode(z, g).reshape(grid, grid, grid).numpy()
        if vol.min() < 0 < vol.max():
            v, fc, _, _ = marching_cubes(vol, 0.0)
            m = Mesh(v / (grid - 1) * 2 - 1, fc)
            m_s = sample_surface(m, 8000, rng)[:, :3]
            r = chamfer_fscore(m_s, d["surface"][:8000, :3])
            cds.append(r["chamfer_l2"]); fs.append(r["fscore"])
    return {"n": len(ious), "iou": float(np.mean(ious)), "chamfer_l2": float(np.mean(cds)) if cds else None, "fscore@0.02": float(np.mean(fs)) if fs else None}


def release_gate(report: dict, min_iou: float = 0.90, min_fscore: float = 0.90) -> dict:
    """Suggested internal bar for the VAE (an upper bound on what stage 2 can reach). Tune on your own data."""
    ok = report["iou"] >= min_iou and (report.get("fscore@0.02") or 0) >= min_fscore
    return {"pass": bool(ok), "min_iou": min_iou, "min_fscore": min_fscore, **report}

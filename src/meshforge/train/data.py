"""Data curation, preprocessing and datasets for training.

Stages:  manifest.jsonl --curate--> curated.jsonl --preprocess--> shards/*.npz --> ShardDataset
Every record keeps its license; curate() drops anything not on the allowlist so no
non-commercial / unknown-license asset can reach the training set.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..mesh import Mesh, read_obj

from ..licenses import ALLOWED_LICENSES  # noqa: F401  (re-exported)


def read_any(path: str | Path) -> Mesh:
    p = Path(path)
    if p.suffix.lower() == ".obj":
        return read_obj(p)
    try:
        import trimesh  # optional: GLB/FBX/PLY/STL
    except ImportError as e:
        raise RuntimeError(f"{p.suffix} needs `pip install trimesh`") from e
    t = trimesh.load(p, force="mesh")
    return Mesh(np.asarray(t.vertices), np.asarray(t.faces))


def geometry_hash(m: Mesh) -> str:
    """Rotation-sensitive but scale/translation-invariant fingerprint for exact-duplicate removal."""
    v = m.normalized(1.0).vertices
    key = np.round(np.sort(v, axis=0)[:: max(1, len(v) // 64)], 2)
    return hashlib.sha1(key.tobytes() + str(len(m.faces)).encode()).hexdigest()


def curate(manifest: str | Path, out: str | Path, allow=ALLOWED_LICENSES, min_faces=200, max_faces=2_000_000) -> dict:
    """Filter by license + basic quality + dedupe. Writes curated.jsonl and returns a rejection report."""
    allow = {a.lower() for a in allow}
    seen, kept, rej = set(), [], {}

    def reject(why):
        rej[why] = rej.get(why, 0) + 1

    for line in Path(manifest).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if str(rec.get("license", "")).lower() not in allow:
            reject("license_not_allowed"); continue
        try:
            m = read_any(rec["path"])
        except Exception:
            reject("unreadable"); continue
        if not (min_faces <= len(m.faces) <= max_faces):
            reject("face_count"); continue
        if not np.isfinite(m.vertices).all():
            reject("non_finite"); continue
        h = geometry_hash(m)
        if h in seen:
            reject("duplicate"); continue
        seen.add(h)
        rec["hash"] = h
        kept.append(rec)
    Path(out).write_text("\n".join(json.dumps(r) for r in kept) + ("\n" if kept else ""))
    return {"kept": len(kept), "rejected": rej}


# -- inside/outside --------------------------------------------------------------
@torch.no_grad()
def winding_number(points: torch.Tensor, tris: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Generalized winding number (van Oosterom-Strackee). Robust to overlaps and small holes."""
    out = []
    for i in range(0, len(points), chunk):
        p = points[i : i + chunk, None, :]
        a, b, c = (tris[None, :, k, :] - p for k in range(3))
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out.append((2 * torch.atan2(num, den)).sum(-1) / (4 * math.pi))
    return torch.cat(out)


def sample_surface(m: Mesh, n: int, rng: np.random.Generator) -> np.ndarray:
    areas = m.face_areas()
    f = rng.choice(len(areas), n, p=areas / areas.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    pts = np.einsum("nb,nbc->nc", w, m.vertices[m.faces[f]])
    return np.hstack([pts, m.face_normals()[f]]).astype(np.float32)


def preprocess(path: str | Path, out: str | Path, n_surface=40000, n_query=40000, seed=0, device="cpu", caption: str = "", render_dir: str | Path | None = None, view_res: int = 256) -> dict:
    rng = np.random.default_rng(seed)
    m = read_any(path)
    lo, hi = m.bounds()
    v = (m.vertices - (lo + hi) / 2) / max(float((hi - lo).max()) / 2, 1e-9) * 0.95  # fits in [-0.95, 0.95]^3
    m = Mesh(v, m.faces)
    surf = sample_surface(m, n_surface, rng)
    # 50% near-surface (two noise scales), 50% uniform: gives sharp decision boundary + global coverage
    nq = n_query // 4
    base = surf[rng.integers(0, len(surf), 2 * nq), :3]
    near = np.vstack([base[:nq] + rng.normal(0, 0.01, (nq, 3)), base[nq:] + rng.normal(0, 0.05, (nq, 3))])
    uni = rng.uniform(-1, 1, (n_query - 2 * nq, 3))
    q = np.clip(np.vstack([near, uni]), -1, 1).astype(np.float32)
    tris = torch.tensor(m.vertices[m.faces], dtype=torch.float32, device=device)
    occ = (winding_number(torch.tensor(q, device=device), tris).abs() > 0.5).cpu().numpy()
    np.savez_compressed(out, surface=surf, queries=q, occ=occ, caption=np.array(caption or ""))
    n_views = 0
    if render_dir and (Path(render_dir) / "views.json").exists():  # Blender PBR renders -> <shard>.views.npz
        from ..sourcing.ingest import pack_views
        n_views = pack_views(render_dir, Path(out).with_suffix(".views.npz"), view_res)
    return {"inside_fraction": float(occ.mean()), "views": n_views}


def preprocess_all(curated: str | Path, shard_dir: str | Path, **kw) -> int:
    Path(shard_dir).mkdir(parents=True, exist_ok=True)
    n = 0
    for line in Path(curated).read_text().splitlines():
        rec = json.loads(line)
        out = Path(shard_dir) / f"{rec['hash'][:16]}.npz"
        if not out.exists():
            preprocess(rec["path"], out, caption=rec.get("caption", ""), render_dir=rec.get("render_dir"), **kw)
        n += 1
    return n


# -- rendering conditioning views --------------------------------------------------
def rot_yaw_pitch(yaw: float, pitch: float) -> np.ndarray:
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return (rx @ ry).astype(np.float32)


def render_view(surface: np.ndarray, R: np.ndarray, res: int = 128) -> np.ndarray:
    """Normal-shaded orthographic splat render (view frame: +x right, +y up, +z toward camera). White bg."""
    p = surface[:, :3] @ R.T
    n = surface[:, 3:] @ R.T
    shade = np.clip(0.25 + 0.75 * np.abs(n[:, 2]), 0, 1)
    px = ((p[:, 0] * 0.5 + 0.5) * (res - 1)).round().astype(int)
    py = ((0.5 - p[:, 1] * 0.5) * (res - 1)).round().astype(int)
    img = np.ones((res, res, 3), np.float32)
    zbuf = np.full((res, res), -9.0, np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            x, y = np.clip(px + dx, 0, res - 1), np.clip(py + dy, 0, res - 1)
            np.maximum.at(zbuf, (y, x), p[:, 2])
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            x, y = np.clip(px + dx, 0, res - 1), np.clip(py + dy, 0, res - 1)
            vis = p[:, 2] >= zbuf[y, x] - 1e-4
            img[y[vis], x[vis]] = shade[vis, None]
    return img.transpose(2, 0, 1)  # (3,H,W)


class ShardDataset(torch.utils.data.Dataset):
    """mode='vae' -> surface + occupancy queries.  mode='flow' -> surface in view frame + image."""

    def __init__(self, shard_dir, mode="vae", n_surface=2048, n_query=4096, image_res=128, repeat=1, require_renders=False):
        self.files = sorted(p for p in Path(shard_dir).glob("*.npz") if not p.name.endswith(".views.npz")) * repeat
        self.require_renders = require_renders
        if not self.files:
            raise FileNotFoundError(f"no shards in {shard_dir}; run `meshforge-train preprocess`")
        self.mode, self.ns, self.nq, self.res = mode, n_surface, n_query, image_res

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        rng = np.random.default_rng()
        s = d["surface"][rng.choice(len(d["surface"]), self.ns, replace=len(d["surface"]) < self.ns)]
        if self.mode == "vae":
            qi = rng.choice(len(d["queries"]), self.nq, replace=len(d["queries"]) < self.nq)
            return {"surface": torch.from_numpy(s), "queries": torch.from_numpy(d["queries"][qi]), "occ": torch.from_numpy(d["occ"][qi].astype(np.float32))}
        caption = str(d["caption"]) if "caption" in d.files else ""
        vf = self.files[i].with_suffix(".views.npz")
        if vf.exists():  # Blender PBR renders: realistic lighting/materials, rotation stored per view
            v = np.load(vf)
            k = rng.integers(len(v["images"]))
            R = v["rots"][k]
            img = torch.from_numpy(v["images"][k].astype(np.float32) / 255)
            if img.shape[-1] != self.res:
                img = torch.nn.functional.interpolate(img[None], size=(self.res, self.res), mode="bilinear", antialias=True, align_corners=False)[0]
        else:
            if self.require_renders:
                raise FileNotFoundError(f"{vf.name} missing: run ingest to render PBR views")
            R = rot_yaw_pitch(rng.uniform(-math.pi, math.pi), rng.uniform(-0.35, 0.7))
            full = d["surface"][rng.choice(len(d["surface"]), 30000, replace=len(d["surface"]) < 30000)]
            img = torch.from_numpy(render_view(full, R, self.res))  # fallback: untextured normal shading
        sv = np.hstack([s[:, :3] @ R.T, s[:, 3:] @ R.T]).astype(np.float32)  # shape expressed in the camera frame
        return {"surface": torch.from_numpy(sv), "image": img, "caption": caption}

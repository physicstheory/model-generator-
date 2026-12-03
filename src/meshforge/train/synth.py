"""Synthetic dataset (random primitive assemblies) for smoke tests and pipeline validation ONLY."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import mesh as M
from ..mesh import Mesh, write_obj


def _rot(rng):
    a, b, c = rng.uniform(0, 2 * np.pi, 3)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rx @ ry @ rz


NAMES = ["box", "sphere", "cylinder", "ring"]


def random_shape(rng: np.random.Generator, parts=(1, 4), names: list | None = None) -> Mesh:
    ms = []
    for _ in range(rng.integers(*parts)):
        k = rng.integers(0, 4)
        if names is not None:
            names.append(NAMES[k])
        base = [lambda: M.box(rng.uniform(0.3, 1.0, 3), 2), lambda: M.uv_sphere(rng.uniform(0.2, 0.5), 16, 12), lambda: M.cylinder(rng.uniform(0.15, 0.4), rng.uniform(0.4, 1.0), 20), lambda: M.torus(rng.uniform(0.25, 0.5), rng.uniform(0.08, 0.18), 20, 10)][k]()
        base.vertices = base.vertices - base.vertices.mean(0)
        base.vertices = base.vertices @ _rot(rng).T + rng.uniform(-0.3, 0.3, 3)
        ms.append(base)
    return M.combine(ms)


def make_dataset(out_dir: str | Path, n: int, seed: int = 0) -> Path:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(n):
        p = out / f"synth_{i:05d}.obj"
        names: list = []
        write_obj(random_shape(rng, names=names), p)
        cap = "a 3D model made of " + " and ".join(sorted(set(names)))
        lines.append(json.dumps({"uid": f"synth:{i}", "path": str(p), "license": "own", "source": "synthetic", "caption": cap}))
    man = out / "manifest.jsonl"
    man.write_text("\n".join(lines) + "\n")
    return man

"""Inference: image -> latent (rectified flow + CFG) -> occupancy grid -> marching cubes -> Mesh."""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path

import numpy as np
import torch

from ..mesh import Mesh
from .model import FlowConfig, FlowDiT, ShapeVAE, VAEConfig


class Generator:
    def __init__(self, run_dir: str | Path, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        run = Path(run_dir)
        v = torch.load(run / "vae.pt", map_location=self.dev)
        f = torch.load(run / "flow.pt", map_location=self.dev)
        vc, fc = VAEConfig(**f["cfg"]["VAEConfig"]), FlowConfig(**f["cfg"]["FlowConfig"])
        self.vae = ShapeVAE(vc).to(self.dev).eval(); self.vae.load_state_dict(v["model"])
        self.flow = FlowDiT(fc, vc.latent_ch, vc.n_latents).to(self.dev).eval(); self.flow.load_state_dict(f["ema"])  # EMA weights
        self.scale, self.vc, self.fc = f["latent_scale"], vc, fc

    @torch.no_grad()
    def sample_latent(self, image: torch.Tensor, steps=50, guidance=5.0, seed=0) -> torch.Tensor:
        g = torch.Generator(self.dev).manual_seed(seed)
        x = torch.randn(1, self.vc.n_latents, self.vc.latent_ch, device=self.dev, generator=g)
        c = self.flow.cond(image.to(self.dev)[None])
        u = self.flow.null.expand_as(c)
        for i in range(steps):
            t = torch.full((1,), i / steps, device=self.dev)
            vc, vu = self.flow(x, t, c), self.flow(x, t, u)
            x = x + (vu + guidance * (vc - vu)) / steps
        return x / self.scale

    @torch.no_grad()
    def to_mesh(self, z: torch.Tensor, grid=96, level=0.0) -> Mesh:
        from skimage.measure import marching_cubes
        ax = torch.linspace(-1, 1, grid, device=self.dev)
        q = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(1, -1, 3)
        vol = self.vae.decode(z, q).reshape(grid, grid, grid).float().cpu().numpy()
        if not (vol.min() < level < vol.max()):
            raise RuntimeError("model produced an empty/solid field; checkpoint is undertrained or conditioning is off-distribution")
        v, f, _, _ = marching_cubes(vol, level)
        m = Mesh(v / (grid - 1) * 2 - 1, f)
        if m.volume() < 0:
            m.faces = m.faces[:, ::-1].copy()
        return m

    def generate(self, image: np.ndarray, steps=50, guidance=5.0, grid=96, seed=0) -> Mesh:
        """image: (3,H,W) float in [0,1] on white background, object centred (see prepare_image)."""
        return self.to_mesh(self.sample_latent(torch.from_numpy(image).float(), steps, guidance, seed), grid)


def prepare_image(data: bytes, res: int) -> np.ndarray:
    """Decode PNG/JPEG, composite alpha onto white, square-pad, resize. Remove backgrounds upstream (e.g. rembg) for photos."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
    im = bg.convert("RGB"); s = max(im.size)
    sq = Image.new("RGB", (s, s), (255, 255, 255)); sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return (np.asarray(sq.resize((res, res))).astype(np.float32) / 255).transpose(2, 0, 1)


_gen: Generator | None = None


def generate(prompt: str, image_b64: str | None, seed: int = 0):
    """Entry point for the GPU worker:  MESHFORGE_MODEL=meshforge.train.sample:generate  MESHFORGE_RUN=runs/xyz"""
    global _gen
    if _gen is None:
        _gen = Generator(os.environ["MESHFORGE_RUN"])
    if image_b64:
        raw = base64.b64decode(image_b64)
    else:  # text path = text->image hook (any image model you are licensed to use) then image->3D
        hook = os.environ.get("MESHFORGE_T2I")
        if not hook:
            raise RuntimeError("text-only request needs MESHFORGE_T2I=module:function(prompt, seed)->PNG bytes")
        import importlib
        mod, fn = hook.split(":"); raw = getattr(importlib.import_module(mod), fn)(prompt, seed)
    m = _gen.generate(prepare_image(raw, _gen.fc.image_res), seed=seed)
    return m.vertices, m.faces

"""Two-stage 3D generator (own implementation: vector-set latents + rectified-flow transformer).

Stage 1  ShapeVAE : surface points+normals -> M latent tokens -> occupancy field (any resolution)
Stage 2  FlowDiT  : image tokens -> latent tokens via rectified flow, with classifier-free guidance

The architecture follows published ideas (set latents, DiT, flow matching) implemented from
scratch here; no third-party weights are loaded unless you choose the DINOv2 image encoder.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VAEConfig:
    d: int = 512
    heads: int = 8
    n_latents: int = 512
    latent_ch: int = 32
    enc_layers: int = 6
    dec_layers: int = 12
    fourier_bands: int = 8


@dataclass
class FlowConfig:
    d: int = 1024
    heads: int = 16
    layers: int = 24
    cond_dim: int = 1024
    image_res: int = 128
    cond_dropout: float = 0.1  # P(all conditioning dropped) -> unconditional branch for CFG
    text_only_prob: float = 0.25  # P(image dropped, text kept): teaches direct text-to-3D
    image_only_prob: float = 0.15  # P(text dropped, image kept)
    image_encoder: str = "tiny"  # "tiny" (trained from scratch) or "dinov2" (frozen, recommended)
    dinov2_name: str = "dinov2_vitl14"  # vits14 / vitb14 / vitl14 / vitg14; smaller = fits free GPUs
    text_encoder: str = "none"  # "none" | "tiny" (byte-level, from scratch) | "clip" (frozen OpenAI CLIP ViT-L/14, MIT)


def fourier(x: torch.Tensor, bands: int) -> torch.Tensor:
    f = (2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)) * math.pi
    a = x[..., None] * f
    return torch.cat([x, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


class MHA(nn.Module):
    def __init__(self, d, heads, d_kv=None):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d_kv or d, 2 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Pre-norm transformer block; optional cross-attention and adaLN timestep modulation."""

    def __init__(self, d, heads, cross=False, d_ctx=None, adaln=False):
        super().__init__()
        self.n1 = nn.LayerNorm(d, elementwise_affine=not adaln)
        self.n3 = nn.LayerNorm(d, elementwise_affine=not adaln)
        self.attn = MHA(d, heads)
        self.cross = MHA(d, heads, d_ctx) if cross else None
        self.nc = nn.LayerNorm(d) if cross else None
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d)) if adaln else None
        if adaln:
            nn.init.zeros_(self.mod[1].weight)
            nn.init.zeros_(self.mod[1].bias)

    def forward(self, x, ctx=None, t=None):
        if self.mod is not None:
            s1, b1, g1, s2, b2, g2 = self.mod(t)[:, None].chunk(6, -1)
        else:
            s1 = b1 = s2 = b2 = 0.0
            g1 = g2 = 1.0
        x = x + g1 * self.attn(self.n1(x) * (1 + s1) + b1)
        if self.cross is not None:
            x = x + self.cross(self.nc(x), ctx)
        return x + g2 * self.mlp(self.n3(x) * (1 + s2) + b2)


class ShapeVAE(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        d, fb = cfg.d, cfg.fourier_bands
        self.embed = nn.Linear(3 + 3 * 2 * fb + 3, d)
        self.latents = nn.Parameter(torch.randn(cfg.n_latents, d) * 0.02)
        self.enc_cross = Block(d, cfg.heads, cross=True)
        self.enc = nn.ModuleList(Block(d, cfg.heads) for _ in range(cfg.enc_layers))
        self.to_stats = nn.Linear(d, 2 * cfg.latent_ch)
        self.from_lat = nn.Linear(cfg.latent_ch, d)
        self.dec = nn.ModuleList(Block(d, cfg.heads) for _ in range(cfg.dec_layers))
        self.q_embed = nn.Linear(3 + 3 * 2 * fb, d)
        self.q_block = Block(d, cfg.heads, cross=True)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def encode(self, surface, sample=True):
        fb = self.cfg.fourier_bands
        pts = self.embed(torch.cat([fourier(surface[..., :3], fb), surface[..., 3:]], -1))
        z = self.enc_cross(self.latents[None].expand(len(surface), -1, -1), pts)
        for b in self.enc:
            z = b(z)
        mean, logvar = self.to_stats(z).chunk(2, -1)
        logvar = logvar.clamp(-20, 4)
        kl = 0.5 * (mean.pow(2) + logvar.exp() - 1 - logvar).mean()
        zz = mean + torch.randn_like(mean) * (0.5 * logvar).exp() if sample else mean
        return zz, kl

    def decode(self, z, queries, chunk=16384):
        h = self.from_lat(z)
        for b in self.dec:
            h = b(h)
        outs = []
        for i in range(0, queries.shape[1], chunk):
            q = self.q_embed(fourier(queries[:, i : i + chunk], self.cfg.fourier_bands))
            outs.append(self.head(self.q_block(q, h)).squeeze(-1))
        return torch.cat(outs, 1)  # occupancy logits

    def forward(self, surface, queries):
        z, kl = self.encode(surface)
        return self.decode(z, queries), kl


class TinyImageEncoder(nn.Module):
    """Small trainable ViT for smoke tests and from-scratch runs."""

    def __init__(self, d, res=128, patch=16, layers=4, heads=4):
        super().__init__()
        self.patch = nn.Conv2d(3, d, patch, patch)
        self.pos = nn.Parameter(torch.randn((res // patch) ** 2, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out_dim = d

    def forward(self, img):
        x = self.patch(img).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        return x


class Dinov2Encoder(nn.Module):
    """Frozen DINOv2 (Apache-2.0) features. Needs a one-time weight download via torch.hub."""

    def __init__(self, name="dinov2_vitl14"):
        super().__init__()
        self.m = torch.hub.load("facebookresearch/dinov2", name).eval().requires_grad_(False)
        self.out_dim = self.m.embed_dim
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, img):
        img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
        return self.m.forward_features((img - self.mean) / self.std)["x_prenorm"]


class TinyTextEncoder(nn.Module):
    """Byte-level transformer, trained from scratch. Enough for smoke tests; use CLIP for real runs."""

    def __init__(self, d, max_len=64, layers=2, heads=4):
        super().__init__()
        self.max_len, self.out_dim, self.n_tokens = max_len, d, max_len
        self.emb = nn.Embedding(257, d)  # 256 bytes + pad
        self.pos = nn.Parameter(torch.randn(max_len, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))

    def forward(self, texts, device):
        ids = torch.full((len(texts), self.max_len), 256, dtype=torch.long)
        for i, t in enumerate(texts):
            b = t.lower().encode("utf-8")[: self.max_len]
            ids[i, : len(b)] = torch.tensor(list(b), dtype=torch.long)
        x = self.emb(ids.to(device)) + self.pos
        for b in self.blocks:
            x = b(x)
        return x


class ClipTextEncoder(nn.Module):
    """Frozen CLIP ViT-L/14 text tower (MIT license). Needs `transformers` and a one-time weight download."""

    def __init__(self, name="openai/clip-vit-large-patch14"):
        super().__init__()
        from transformers import CLIPTextModel, CLIPTokenizer
        self.tok = CLIPTokenizer.from_pretrained(name)
        self.m = CLIPTextModel.from_pretrained(name).eval().requires_grad_(False)
        self.out_dim, self.n_tokens = self.m.config.hidden_size, 77

    @torch.no_grad()
    def forward(self, texts, device):
        t = self.tok(list(texts), padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        return self.m(t.input_ids.to(device)).last_hidden_state


def make_text_encoder(cfg: FlowConfig):
    if cfg.text_encoder == "clip":
        return ClipTextEncoder()
    if cfg.text_encoder == "tiny":
        return TinyTextEncoder(min(cfg.cond_dim, 256))
    return None


def make_image_encoder(cfg: FlowConfig) -> nn.Module:
    if cfg.image_encoder == "dinov2":
        return Dinov2Encoder(cfg.dinov2_name)
    return TinyImageEncoder(min(cfg.cond_dim, 256), cfg.image_res)


class FlowDiT(nn.Module):
    def __init__(self, cfg: FlowConfig, latent_ch: int, n_latents: int):
        super().__init__()
        self.cfg = cfg
        self.img = make_image_encoder(cfg)
        self.txt = make_text_encoder(cfg)
        cd = cfg.cond_dim
        self.img_proj = nn.Linear(self.img.out_dim, cd)
        self.txt_proj = nn.Linear(self.txt.out_dim, cd) if self.txt is not None else None
        with torch.no_grad():  # token counts are fixed per encoder; needed to build null tokens
            self.n_img = self.img(torch.zeros(1, 3, cfg.image_res, cfg.image_res)).shape[1]
        self.n_txt = self.txt.n_tokens if self.txt is not None else 0
        self.null_img = nn.Parameter(torch.zeros(1, 1, cd))
        self.null_txt = nn.Parameter(torch.zeros(1, 1, cd))
        self.mod_emb = nn.Parameter(torch.randn(2, cd) * 0.02)  # image / text modality embeddings
        self.inp = nn.Linear(latent_ch, cfg.d)
        self.pos = nn.Parameter(torch.randn(n_latents, cfg.d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, cfg.d), nn.SiLU(), nn.Linear(cfg.d, cfg.d))
        self.blocks = nn.ModuleList(Block(cfg.d, cfg.heads, cross=True, d_ctx=cd, adaln=True) for _ in range(cfg.layers))
        self.out = nn.Sequential(nn.LayerNorm(cfg.d), nn.Linear(cfg.d, latent_ch))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def cond(self, image=None, texts=None, drop_image=None, drop_text=None, batch=None, device=None):
        """Conditioning tokens (B, n_img + n_txt, cond_dim). A missing or dropped modality becomes learned null tokens,
        so the sequence length is constant and one model serves image-only, text-only, both, and unconditional."""
        B = batch or (len(image) if image is not None else len(texts))
        dev = device or next(self.parameters()).device
        if image is not None:
            ti = self.img_proj(self.img(image))
            if drop_image is not None:
                ti = torch.where(drop_image[:, None, None], self.null_img.expand_as(ti), ti)
        else:
            ti = self.null_img.expand(B, self.n_img, -1)
        parts = [ti + self.mod_emb[0]]
        if self.txt is not None:
            if texts is not None:
                tt = self.txt_proj(self.txt(texts, dev))
                if drop_text is not None:
                    tt = torch.where(drop_text[:, None, None], self.null_txt.expand_as(tt), tt)
            else:
                tt = self.null_txt.expand(B, self.n_txt, -1)
            parts.append(tt + self.mod_emb[1])
        return torch.cat(parts, 1)

    def null_cond(self, batch=1, device=None):
        return self.cond(batch=batch, device=device)

    def forward(self, x, t, cond):
        fr = torch.exp(-math.log(10000) * torch.arange(128, device=x.device) / 128)
        a = (t[:, None] * 1000) * fr[None]
        temb = self.t_mlp(torch.cat([a.sin(), a.cos()], -1))
        h = self.inp(x) + self.pos
        for b in self.blocks:
            h = b(h, cond, temb)
        return self.out(h)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def cfg_dict(*cfgs) -> dict:
    return {type(c).__name__: asdict(c) for c in cfgs}

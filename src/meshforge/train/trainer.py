"""Training loops for the VAE and the flow transformer. Single GPU, CPU, or multi-GPU via torchrun."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from .config import Config
from .data import ShardDataset
from .model import FlowDiT, ShapeVAE, cfg_dict, count_params


def _setup():
    rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else torch.device("cpu")
    return rank, world, dev


def _loader(ds, cfg, world, rank):
    sampler = torch.utils.data.DistributedSampler(ds, world, rank, shuffle=True) if world > 1 else None
    return torch.utils.data.DataLoader(ds, cfg.batch, shuffle=sampler is None, sampler=sampler, num_workers=cfg.workers, drop_last=True, persistent_workers=cfg.workers > 0)


def _forever(dl):
    ep = 0
    while True:
        if hasattr(dl.sampler, "set_epoch"):
            dl.sampler.set_epoch(ep)
        got = False
        for b in dl:
            got = True
            yield b
        if not got:  # drop_last with fewer samples than one batch would otherwise spin forever
            raise ValueError(f"dataset has fewer samples than batch size {dl.batch_size}; add data or lower train.batch")
        ep += 1


def _lr(step, cfg):
    return cfg.lr * min(1.0, (step + 1) / max(cfg.warmup, 1))


def _save(path, **kw):
    tmp = Path(str(path) + ".tmp")
    torch.save(kw, tmp)
    tmp.replace(path)  # atomic: a killed run never leaves a corrupt checkpoint


def _amp(dev, on):
    """(autocast ctx factory, GradScaler). bf16 where the GPU supports it (A100/L4/H100), fp16+scaler on T4-class GPUs."""
    use = on and dev.type == "cuda"
    bf16 = use and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use and not bf16)
    return (lambda: torch.autocast(dev.type, dtype=dtype, enabled=use)), scaler


def _step(loss, opt, scaler, params, clip):
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, clip)
    scaler.step(opt)
    scaler.update()


def _time_up(t, t0):
    return t.max_minutes > 0 and (time.time() - t0) / 60 >= t.max_minutes


def train_vae(cfg: Config) -> dict:
    t = cfg.train
    rank, world, dev = _setup()
    torch.manual_seed(t.seed + rank)
    out = Path(t.out_dir); out.mkdir(parents=True, exist_ok=True)
    model = ShapeVAE(cfg.vae).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=t.lr, betas=(0.9, 0.99), weight_decay=0.01)
    step = 0
    ck = out / "vae.pt"
    if ck.exists():
        s = torch.load(ck, map_location=dev); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
    net = DDP(model) if world > 1 else model
    dl = _forever(_loader(ShardDataset(t.data_dir, "vae", t.n_surface, t.n_query), t, world, rank))
    if rank == 0:
        print(f"[vae] params={count_params(model)/1e6:.1f}M device={dev} world={world} resume_step={step}")
    hist, t0 = [], time.time()
    autocast, scaler = _amp(dev, t.amp)
    while step < t.steps:
        b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in next(dl).items()}
        for g in opt.param_groups:
            g["lr"] = _lr(step, t)
        with autocast():
            logits, kl = net(b["surface"], b["queries"])
            bce = F.binary_cross_entropy_with_logits(logits.float(), b["occ"])
            loss = bce + t.kl_weight * kl.float()
        _step(loss, opt, scaler, model.parameters(), t.grad_clip); step += 1
        stop = _time_up(t, t0)
        if rank == 0:
            pred = logits.detach() > 0; gt = b["occ"] > 0.5
            iou = ((pred & gt).sum() / ((pred | gt).sum().clamp(min=1))).item()
            hist.append({"step": step, "bce": bce.item(), "kl": kl.item(), "iou": iou})
            if step % t.log_every == 0:
                print(f"[vae] step {step} bce={bce.item():.4f} kl={kl.item():.3f} iou={iou:.3f} {(time.time()-t0)/step:.2f}s/it")
            if step % t.ckpt_every == 0 or step == t.steps or stop:
                _save(ck, model=model.state_dict(), opt=opt.state_dict(), step=step, cfg=cfg_dict(cfg.vae))
        if stop:
            if rank == 0: print(f"[vae] time limit reached at step {step}; checkpoint saved, rerun to resume")
            break
    return {"history": hist, "ckpt": str(ck)}


@torch.no_grad()
def _ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1 - decay)


def train_flow(cfg: Config) -> dict:
    t = cfg.train
    rank, world, dev = _setup()
    torch.manual_seed(t.seed + rank)
    out = Path(t.out_dir); out.mkdir(parents=True, exist_ok=True)
    vae = ShapeVAE(cfg.vae).to(dev).eval().requires_grad_(False)
    vae.load_state_dict(torch.load(out / "vae.pt", map_location=dev)["model"])
    model = FlowDiT(cfg.flow, cfg.vae.latent_ch, cfg.vae.n_latents).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t.lr, betas=(0.9, 0.99), weight_decay=0.01)
    step, ck = 0, out / "flow.pt"
    scale = None
    if ck.exists():
        s = torch.load(ck, map_location=dev)
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); step = s["step"]; scale = s["latent_scale"]
    net = DDP(model) if world > 1 else model
    dl = _forever(_loader(ShardDataset(t.data_dir, "flow", t.n_surface, image_res=cfg.flow.image_res), t, world, rank))
    if rank == 0:
        print(f"[flow] params={count_params(model)/1e6:.1f}M device={dev} world={world} resume_step={step}")
    hist, t0 = [], time.time()
    autocast, scaler = _amp(dev, t.amp)
    while step < t.steps:
        b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in next(dl).items()}
        with torch.no_grad():
            z, _ = vae.encode(b["surface"], sample=False)
            if scale is None:  # normalize latents to unit variance (computed once, stored in ckpt)
                scale = (1.0 / z.std().clamp(min=1e-6)).item()
            z = z * scale
        noise = torch.randn_like(z)
        tt = torch.sigmoid(torch.randn(len(z), device=dev))  # logit-normal timestep sampling
        xt = (1 - tt)[:, None, None] * noise + tt[:, None, None] * z
        for g in opt.param_groups:
            g["lr"] = _lr(step, t)
        with autocast():
            fc = cfg.flow
            u = torch.rand(len(z), device=dev)
            has_txt = model.txt is not None
            null = u < fc.cond_dropout  # unconditional
            txt_only = (u >= fc.cond_dropout) & (u < fc.cond_dropout + fc.text_only_prob) & has_txt
            img_only = (u >= fc.cond_dropout + fc.text_only_prob) & (u < fc.cond_dropout + fc.text_only_prob + fc.image_only_prob) & has_txt
            cond = model.cond(b["image"], list(b["caption"]) if has_txt else None, drop_image=null | txt_only, drop_text=(null | img_only) if has_txt else None)
            v = net(xt, tt, cond)
            loss = F.mse_loss(v.float(), z - noise)
        _step(loss, opt, scaler, model.parameters(), t.grad_clip); step += 1
        stop = _time_up(t, t0)
        _ema_update(ema, model, min(t.ema, (1 + step) / (10 + step)))
        if rank == 0:
            hist.append({"step": step, "loss": loss.item()})
            if step % t.log_every == 0:
                print(f"[flow] step {step} loss={loss.item():.4f} {(time.time()-t0)/step:.2f}s/it")
            if step % t.ckpt_every == 0 or step == t.steps or stop:
                _save(ck, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, latent_scale=scale, cfg=cfg_dict(cfg.vae, cfg.flow))
        if stop:
            if rank == 0: print(f"[flow] time limit reached at step {step}; checkpoint saved, rerun to resume")
            break
    return {"history": hist, "ckpt": str(ck)}

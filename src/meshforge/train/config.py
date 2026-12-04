from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

from .model import FlowConfig, VAEConfig


@dataclass
class TrainConfig:
    data_dir: str = "meshforge_data/shards"
    out_dir: str = "runs/default"
    batch: int = 8
    lr: float = 1e-4
    steps: int = 100000
    warmup: int = 1000
    grad_clip: float = 1.0
    ema: float = 0.9999
    kl_weight: float = 1e-3
    n_surface: int = 4096
    n_query: int = 8192
    ckpt_every: int = 2000
    log_every: int = 50
    workers: int = 4
    amp: bool = True
    seed: int = 0
    max_minutes: float = 0.0  # stop gracefully (with a checkpoint) after this long; 0 = no limit. For Colab session limits


@dataclass
class Config:
    vae: VAEConfig = field(default_factory=VAEConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _fill(cls, d):
    names = {f.name for f in fields(cls)}
    bad = set(d) - names
    if bad:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(bad)}")
    return cls(**d)


def load_config(path: str | Path, **overrides) -> Config:
    raw = json.loads(Path(path).read_text())
    cfg = Config(_fill(VAEConfig, raw.get("vae", {})), _fill(FlowConfig, raw.get("flow", {})), _fill(TrainConfig, {**raw.get("train", {}), **overrides}))
    return cfg

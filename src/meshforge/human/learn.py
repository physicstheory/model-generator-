"""Train text -> DNA on synthetic (caption, DNA) pairs, with a heteroscedastic Gaussian head (mean + variance per output),
and evaluate against the rule parser and a zero (prior-mean) baseline. Needs the `train` extra (torch).

    python -m meshforge.human.learn --steps 3000          # trains, evaluates, saves $MESHFORGE_DATA/human/text2dna.pt
"""
from __future__ import annotations

import argparse
import json
import os
import zlib
from pathlib import Path

import numpy as np

from .dna import N_PARAMS, sample_dna
from .text import APP_KEYS, TARGET_DIM, caption, parse, split_target, target_vector

NB = 8192


def _words(text: str) -> list[str]:
    return [w for w in "".join(c if c.isalpha() or c == "-" else " " for c in text.lower()).split() if w not in ("a", "an", "and", "with", "the")]


def featurise(text: str) -> list[int]:
    w = _words(text)
    toks = w + [a + "_" + b for a, b in zip(w, w[1:])] + [a + "_" + b + "_" + c for a, b, c in zip(w, w[1:], w[2:])]
    return [zlib.crc32(t.encode()) % NB for t in toks] or [0]


def make_batch(n: int, rng: np.random.Generator):
    texts, ys = [], []
    for _ in range(n):
        dna, mac, app = sample_dna(rng)
        texts.append(caption(dna, mac, app, rng)); ys.append(target_vector(dna, app))
    return texts, np.stack(ys)


def _model(torch, dim=192):
    nn = torch.nn
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.EmbeddingBag(NB, dim, mode="sum")
            self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 384), nn.GELU(), nn.Linear(384, 384), nn.GELU(), nn.Linear(384, TARGET_DIM * 2))
        def forward(self, flat, offs):
            h = self.net(self.emb(flat, offs))
            return h[:, :TARGET_DIM], h[:, TARGET_DIM:].clamp(-6, 3)
    return M()


def _pack(torch, texts):
    ids = [featurise(t) for t in texts]
    offs = np.cumsum([0] + [len(i) for i in ids[:-1]])
    return torch.tensor(np.concatenate(ids), dtype=torch.long), torch.tensor(offs, dtype=torch.long)


def train(steps: int = 3000, batch: int = 128, lr: float = 2e-3, seed: int = 0, out: str | Path | None = None, verbose: bool = True) -> dict:
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = _model(torch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    for s in range(steps):
        t, y = make_batch(batch, rng)
        flat, offs = _pack(torch, t); y = torch.tensor(y)
        mu, lv = model(flat, offs)
        loss = (0.5 * (lv + (y - mu) ** 2 * torch.exp(-lv))).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if verbose and s % 500 == 0:
            print(f"step {s} nll {loss.item():.3f}", flush=True)
    rep = evaluate(model)
    path = Path(out) if out else default_ckpt()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "report": rep, "nb": NB}, path)
    rep["checkpoint"] = str(path)
    return rep


def default_ckpt() -> Path:
    return Path(os.environ.get("MESHFORGE_DATA", "meshforge_data")) / "human" / "text2dna.pt"


@__import__("functools").lru_cache(maxsize=2)
def _load(path: str):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = _model(torch); m.load_state_dict(ck["state"]); m.eval()
    return m


def evaluate(model, n: int = 1500, seed: int = 123) -> dict:
    """Held-out comparison (fresh seed): MAE of DNA params vs zero baseline and rule parser; and calibration of predicted sigma."""
    import torch
    rng = np.random.default_rng(seed)
    t, y = make_batch(n, rng)
    with torch.no_grad():
        mu, lv = model(*_pack(torch, t))
    mu, sd = mu.numpy(), np.exp(0.5 * lv.numpy())
    rule = np.stack([target_vector(*parse(x)[:2]) for x in t])
    P = slice(0, N_PARAMS)
    cover = float((np.abs(y - mu) <= sd).mean())
    return {"n": n, "dna_mae_model": float(np.abs(y[:, P] - mu[:, P]).mean()), "dna_mae_rule_parser": float(np.abs(y[:, P] - rule[:, P]).mean()),
            "dna_mae_zero": float(np.abs(y[:, P]).mean()), "appearance_mae_model": float(np.abs(y[:, N_PARAMS:] - mu[:, N_PARAMS:]).mean()),
            "appearance_mae_rule_parser": float(np.abs(y[:, N_PARAMS:] - rule[:, N_PARAMS:]).mean()), "sigma_coverage_1sd": cover,
            "note": "synthetic captions from the project's own vocabulary; measures vocabulary combination only, not real-world language"}


def predict(text: str, ckpt: str | Path | None = None):
    """-> (dna, appearance, info). Uses the trained model if a checkpoint exists, else the rule parser."""
    path = Path(ckpt) if ckpt else default_ckpt()
    rule_dna, rule_app, info = parse(text)
    if path.exists():
        try:
            import torch
            m = _load(str(path))
            with torch.no_grad():
                mu, lv = m(*_pack(torch, [text]))
            dna, app = split_target(mu[0].numpy())
            info = {**info, "engine": "learned"}
            info["uncertainty"] = float(np.exp(0.5 * lv[0, :N_PARAMS].numpy()).mean())
            return dna, app, info
        except Exception as e:  # pragma: no cover - torch missing/corrupt checkpoint
            info = {**info, "engine_error": str(e)}
    return rule_dna, rule_app, {**info, "engine": "rules"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=128); ap.add_argument("--out")
    a = ap.parse_args()
    print(json.dumps(train(a.steps, a.batch, out=a.out), indent=2))

# Training the MeshForge generator

```
manifest.jsonl ─curate─▶ curated.jsonl ─preprocess─▶ shards/*.npz ─▶ [1] vae ─▶ [2] flow ─▶ eval ─▶ worker
 (path, license)   license allowlist,     surface pts + normals,       shape      image→latent    IoU / chamfer /
                   quality, dedupe        occupancy queries            latents    rectified flow  F-score gate
```

```bash
pip install -e ".[train]"
meshforge-train synth data/synth -n 64                      # toy data, pipeline check only
meshforge-train curate data/synth/manifest.jsonl data/curated.jsonl
meshforge-train preprocess data/curated.jsonl data/shards --device cuda
meshforge-train vae  --config configs/base.json --set data_dir=data/shards out_dir=runs/v1
meshforge-train flow --config configs/base.json --set data_dir=data/shards out_dir=runs/v1
meshforge-train eval runs/v1 data/shards_val
MESHFORGE_MODEL=meshforge.train.sample:generate MESHFORGE_RUN=runs/v1 meshforge-worker
```
Multi-GPU: `torchrun --nproc_per_node=8 -m meshforge.train.cli vae --config ...` (DDP code is untested here).
Runs resume automatically from `out_dir/*.pt`.

## Model
* **Stage 1, ShapeVAE:** surface points + normals → cross-attention into M learned set-latents → KL bottleneck → transformer → occupancy decoder queried at any resolution (so 128³–512³ meshes come from one latent).
* **Stage 2, FlowDiT:** image tokens (DINOv2 frozen, or a small ViT from scratch) cross-attended by a DiT with adaLN timestep modulation; rectified flow, logit-normal timesteps, EMA, classifier-free guidance.
* Shapes are generated in the **camera frame** of the input image (front view, +Z toward camera, Y up).
* Output goes to the existing Blender stage, which produces the quad-dominant topology, UVs and exports. Learned topology is not part of this model.

## Status: what was verified and what was not
Verified on CPU with the `tiny` config on synthetic primitives: curation, winding-number occupancy, both training loops (VAE BCE falls ≥20%), checkpoint → sampling latents, evaluation metrics. **That proves the plumbing, not quality.** No real-data run, no GPU run, no DDP run, no DINOv2 run, and no end-to-end image→mesh on a trained model has been done. A tiny model on toy data cannot produce usable assets.

## What "Meshy-level" actually requires (not something code alone provides)
| Need | Rough scale | Notes |
|---|---|---|
| Data | 100k–1M+ **licensed** clean meshes | Filter to CC0/CC-BY/own. Objaverse(-XL) is mixed-license per asset; the curate step enforces the allowlist. Commissioning or buying assets is the cleanest route. Meshy-class systems also use large proprietary sets. |
| Conditioning images | Textured, varied lighting, many views per asset | Built-in renderer is untextured normal shading (smoke tests). Production needs Blender renders with PBR materials, HDRIs and background removal on real photos, or the model will not transfer to real inputs. |
| Compute | VAE: days on 8×A100-class; flow: 1–3 weeks on 8–64 GPUs for `base`/`large` | Free Colab/Kaggle GPUs run `tiny` only. |
| Texturing | A separate PBR texture model (multiview diffusion + baking) | Today texturing is Claude's heat-map plan → procedural bake, not a learned texture generator. |
| Evaluation | Held-out set + blind human A/B vs. a reference | Metrics in `evaluate.py` are necessary, not sufficient. Release-gate thresholds are starting suggestions. |

## Staged plan
0. Smoke test (done): synthetic data, `tiny`.
1. Pilot: 5–20k licensed meshes, `base` VAE, check IoU ≥ 0.9 and F-score on held-out.
2. Flow on rendered views (add Blender PBR render script; DINOv2 encoder), check generations on held-out views.
3. Scale data and compute; add text→image front-end (any model you hold rights to) via `MESHFORGE_T2I`.
4. Learned PBR texturing; optional learned quad topology.
5. Blind human evaluation against the quality bar you are targeting, then ship.

## Licensing
Everything under `meshforge.train` is original code. Do not initialise from TRELLIS or Hunyuan3D weights if you want the model to be your own: fine-tuning is a derivative and inherits their license (Hunyuan3D excludes the EU, UK and South Korea). Learning from their papers is fine. DINOv2 is Apache-2.0.

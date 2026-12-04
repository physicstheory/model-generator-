# Training the MeshForge generator

## Colab
`notebooks/meshforge_train_colab.ipynb` runs everything on free Colab (T4): dataset build, VAE, flow, held-out check, sampling, packaging and an optional public worker URL. It is resumable (state lives on Drive; each stage stops at a time limit and continues on re-run), uses fp16+GradScaler on T4 and bf16 where supported, and `SMOKE_TEST` validates the whole notebook offline in minutes. `tests/test_notebook.py` executes it that way. A free session trains a small proof of concept, not a Meshy-class model.

## Data pipeline: source → Blender PBR renders → captions → shards
```bash
pip install -e ".[train]"                       # plus Blender: BLENDER_BIN=/path/blender  or  MESHFORGE_BPY_PYTHON=<python with `pip install bpy`>
meshforge-train source polyhaven data/raw --limit 500            # all CC0
meshforge-train source objaverse data/raw --limit 5000 --shard 000-000 --licenses cc0 cc-by   # license filtered BEFORE download
SKETCHFAB_TOKEN=... meshforge-train source sketchfab data/raw --query "stylized prop" --limit 500
meshforge-train ingest data/raw/manifest.jsonl data/ingested.jsonl data/ing --views 12 --res 256 --workers 4 [--hdri-dir hdris/] [--require-pbr]
MESHFORGE_CAPTIONER=my_vlm:caption meshforge-train caption data/ingested.jsonl data/captioned.jsonl
meshforge-train curate data/captioned.jsonl data/curated.jsonl
meshforge-train preprocess data/curated.jsonl data/shards --device cuda
meshforge-train attribution data/curated.jsonl data/ATTRIBUTIONS.md
```
`ingest` runs one headless Blender per asset: imports glb/gltf/obj/fbx/stl/ply, normalises to the training frame, exports clean triangulated geometry, reports PBR texture coverage, and renders RGBA views with Cycles under randomised lighting (or random HDRIs from `--hdri-dir`, e.g. Poly Haven CC0 HDRIs). The view camera/rotation convention is identical to the numpy renderer; `tests/test_blender.py` checks silhouette agreement.

## Text-to-3D
* **Direct:** `flow.text_encoder` = `clip` (frozen CLIP ViT-L/14, MIT) or `tiny`. One model is trained with random conditioning dropout (image+text, text-only, image-only, none), so it serves image-to-3D, text-to-3D and both, with classifier-free guidance.
* **Via image:** `MESHFORGE_T2I=diffusers` (default FLUX.1-schnell, Apache-2.0; `MESHFORGE_T2I_MODEL` to change) or `module:function`, then image-to-3D. `MESHFORGE_TEXT_MODE=direct|via_image|auto`.
* Text-only generation has no view, so the model chooses the object's orientation itself.
* Caption quality drives prompt following. Metadata captions (name + tags) are a weak fallback; use a VLM captioner on the renders.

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
Verified: curation, winding-number occupancy, both training loops on CPU with the `tiny` configs (VAE loss falls ≥20%), text/image/both/none conditioning and sampling of latents, evaluation metrics, mocked-HTTP tests of the Objaverse/Poly Haven connectors, and with real Blender 5.3 (`bpy` module): live Poly Haven download → ingest → curate → shards with packed PBR views for 4 assets, the Blender topology stage (sphere → 2000 tris, ~50% quads), and view/training camera agreement. **That proves the plumbing, not model quality.** Not run: any GPU run, DDP, DINOv2, CLIP, diffusers/FLUX, a VLM captioner, the Sketchfab connector against the live API, Objaverse live download, or an image/text→mesh result from a trained model. Only 4 assets have gone through the real pipeline; lighting is untuned and uninspected beyond one render. A tiny model on toy data cannot produce usable assets.

## What "Meshy-level" actually requires (not something code alone provides)
| Need | Rough scale | Notes |
|---|---|---|
| Data | 100k–1M+ **licensed** clean meshes | Filter to CC0/CC-BY/own. Objaverse(-XL) is mixed-license per asset; the curate step enforces the allowlist. Commissioning or buying assets is the cleanest route. Meshy-class systems also use large proprietary sets. |
| Conditioning images | Textured, varied lighting, many views per asset | Now produced by `ingest` (Blender PBR). Still needed: HDRI variety, background removal on real photos at inference, and checking the renders match your target input style. |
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

## Humanoid characters (human/)
Training here means **learning the mapping from descriptions to the DNA vector**, with the template/blendshape basis fixed.
`python -m meshforge.human.learn --steps 3000` samples characters from a correlated prior (macros sex/age/weight/muscle/height → micro params + noise), writes a caption for each from the controlled vocabulary in `human/text.py`, and trains a hashed bag-of-n-grams MLP with a Gaussian NLL head (mean + variance per DNA/appearance output). It reports held-out MAE vs. a zero baseline and vs. the rule parser, plus 1σ coverage.
Verified: it beats the zero baseline and matches the rule parser (both see the same vocabulary); sigma coverage is ~0.7 as expected for a calibrated 1σ. Not verified: anything about real-world language, real scans or photos. To go further you would need licensed body/face scan data to replace the procedural basis with statistics (PCA/learned blendshapes) and image→DNA training on photos paired with scans.

## Licensing
Everything under `meshforge.train` is original code. Do not initialise from TRELLIS or Hunyuan3D weights if you want the model to be your own: fine-tuning is a derivative and inherits their license (Hunyuan3D excludes the EU, UK and South Korea). Learning from their papers is fine. DINOv2 is Apache-2.0.

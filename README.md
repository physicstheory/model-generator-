# MeshForge

Text/image → 3D service with an AAA-topology pipeline, driven by Claude over MCP. Targets game assets and 3D-printable parts.

```
Claude ──MCP──▶ meshforge-mcp ──▶ generator backend ──▶ topology (Blender headless / numpy fallback)
                                   (GPU worker)           ──▶ UV ──▶ heat map ──▶ texture plan ──▶ PBR PNGs
```

## MCP tools
| tool | purpose |
|---|---|
| `generate_model(prompt, profile, image_b64?, seed)` | async job → `asset_id` |
| `wait_for_model` / `get_model` / `list_models` | status, stats, file paths (GLB/OBJ/STL/FBX) |
| `get_texture_heatmap(asset_id, channels?, resolution?)` | copyable UV-space ASCII grids (curvature, ao, height, up_facing, edge_wear) + suggested material zones |
| `apply_texture_plan(asset_id, plan)` | Claude's per-zone PBR values → albedo/roughness/metallic PNGs |
| `service_info` | backend, Blender path, profiles |

Profiles: `aaa_hero` (~60k tris, quads), `game_prop` (~8k), `mobile` (~1.5k), `print_3d` (watertight, STL in mm).

## Use with Claude
```bash
pip install -e .
claude mcp add meshforge -- meshforge-mcp
```
Remote (cloud box): run `deploy/bootstrap_cloud.sh`, then add `http://<host>:8000/mcp` as a connector.

## What works today vs. what you still need to supply
- **Works now (tested):** MCP server, job system, topology budgets, numpy decimation fallback, Blender headless pipeline script (quadriflow remesh, smart UV, GLB/FBX/STL export), heat maps, texture baking, print watertight checks.
- **Not included — the generative model.** The default `ProceduralBackend` only assembles primitives from keywords so the pipeline is runnable offline; it is not AI. Output quality like Meshy requires a trained image/text-to-3D model on a GPU. Wire yours in via `meshforge-worker` (`MESHFORGE_MODEL=module:function` returning `(verts, faces)`) and set `MESHFORGE_WORKER_URL`.
- **Blender path is untested here** (no Blender in the dev container); the script follows the 4.2 API and fails soft to the numpy fallback, recording `blender_error` in the asset status.
- **Free GPU reality:** Colab/Kaggle free tiers give a T4/P100 with session limits and no stable public URL (use a tunnel). Fine for development, not for a production service.

## Training your own generator
A full pipeline lives in `src/meshforge/train` (open-license mesh sourcing, headless Blender PBR rendering, captions, curation with license allowlist, shape VAE, image/text-conditioned rectified-flow transformer, evaluation, sampling, worker integration). See [docs/TRAINING.md](docs/TRAINING.md) for commands, verified status and the data/compute needed for Meshy-class quality. The pipeline is smoke-tested on CPU with synthetic data only; no production-quality model exists yet.

### Licensing notes
Plan: train a sparse-voxel/structured-latent shape model on data you have rights to. TRELLIS (MIT) and Hunyuan3D (Tencent Community License) are references for architecture and benchmarks. Check licenses before using weights or outputs: Hunyuan3D's license excludes the EU, UK and South Korea and has commercial thresholds; many 3D datasets (Objaverse subsets) carry mixed per-asset licenses, so filter to CC0/CC-BY. A model trained on that data and released under your terms is your own; fine-tuning their weights is a derivative and inherits their license.

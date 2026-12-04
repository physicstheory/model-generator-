# MeshForge

Text/image → 3D service with an AAA-topology pipeline, driven by Claude over MCP. Targets game assets and 3D-printable parts.

```
Claude ──MCP──▶ meshforge-mcp ──▶ generator backend ──▶ topology (Blender headless / numpy fallback)
                                   (GPU worker)           ──▶ UV ──▶ heat map ──▶ texture plan ──▶ PBR PNGs
```

## Web interface
```bash
meshforge-ui            # http://127.0.0.1:8080  (set MESHFORGE_UI_HOST to expose; it can run Blender and write files, so keep it on loopback or behind auth)
```
3D viewport (shaded / wire / heat map / UV / skeleton), generate with optional autopilot, texture presets and per-zone editor with heat-map preview, rig proposal with editable joints, one-click textured + rigged GLB, downloads, and **Copy full file for Claude**. The UI and the MCP server share `MESHFORGE_DATA`, so assets Claude builds appear in the UI and vice versa.

## Claude can finish an asset on its own
`create_asset` runs generate → preset texture → rig proposal → textured, rigged GLB → package. `get_asset_package` returns the whole file in one call (stats, heat maps, material zones, rig blueprint, what is missing, how-to). Claude can then refine with `apply_texture_plan` and `apply_rig_blueprint` and call `finalize_asset`. The MCP prompt `finish_asset` spells out the loop. The rig is a proportion-derived proposal for rest-pose assets (biped, quadruped, prop, chain) with side-aware skin weights; verify it before shipping. No animations are generated.

## MCP tools
| tool | purpose |
|---|---|
| `generate_model(prompt, profile, image_b64?, seed)` | async job → `asset_id` |
| `wait_for_model` / `get_model` / `list_models` | status, stats, file paths (GLB/OBJ/STL/FBX) |
| `get_texture_heatmap(asset_id, channels?, resolution?)` | copyable UV-space ASCII grids (curvature, ao, height, up_facing, edge_wear) + suggested material zones |
| `apply_texture_plan(asset_id, plan)` | Claude's per-zone PBR values → albedo/roughness/metallic PNGs |
| `create_asset` / `get_asset_package` | one-shot autopilot / the whole file for Claude |
| `auto_texture`, `get_rig_blueprint`, `apply_rig_blueprint`, `finalize_asset` | presets, skeleton proposal + edit, textured+rigged GLB |
| `create_character(description?, measurements?, dna?, macros?, appearance?, quality)` | rigged, UV'd, skin-textured **humanoid** (see below) |
| `character_controls` | every DNA parameter, macro, expression, measurement key and the text vocabulary |
| `service_info` | backend, Blender path, profiles |

Profiles (triangle budgets): `aaa_hero` 150k, `aaa_prop` 50k, `game_prop` 15k, `mobile` 2.5k, `print_3d` 300k (watertight, STL in mm). Meshes below budget are subdivided and the result is decimated into an LOD chain (`build_lods`, 100/50/25/10 %).

## Texturing (AAA-style PBR)
`apply_texture_plan` / `auto_texture` bake in **texel space**: every atlas texel gets its true 3D position, normal, curvature and ray-marched AO, then a procedural material evaluates there (wood grain with rings/knots, brushed/rusted metal, stone strata, leather pores, woven fabric, painted chips, concrete, **skin**). Because the detail is a function of 3D position it is seamless across UV islands and scales with resolution (up to 4096²). Output: albedo (with cavity darkening), roughness, metallic, AO, height and a tangent-space normal map; UVs come from xatlas (vertex order preserved, so skin weights stay valid). Limits: no high-to-low-poly normal baking (ray casting) yet; materials are procedural, not photo-scanned.

## Humanoid characters (MetaHuman-style approach)
`create_character` builds a person the way MetaHuman/SMPL do: **one fixed template** (≈138k tris, 24 bones, anatomical UV charts, skin weights, all computed once) is deformed by a **DNA vector** of 37 standardised parameters (face: jaw, chin, nose, lips, eyes, brows, ears, skull… ; body: height, leg/arm/torso/neck length, shoulder/chest/hip width, hand/foot size, weight, muscle). Face and girth parameters are linear blendshape fields; proportions use per-bone scale LBS, so the **skeleton is refitted to every character** and the skin weights stay valid. Eight expression morph targets (jawOpen, mouthSmile, browUp, …) ship as glTF morph targets. Skin PBR maps (pores, freckles, stubble, brows, lips, wrinkles by age) are baked per character.

Inputs, combinable: text (`"tall muscular old man, broad jaw, pale, bearded"`), tape **measurements** in metres (Gauss-Newton fit), macro sliders (sex/age/weight/muscle/height) and explicit DNA overrides. The text→DNA model is trained on synthetic captions with a heteroscedastic Gaussian head: `python -m meshforge.human.learn --steps 3000` (needs the `train` extra).

**Honest limits.** The base body is an original procedural mannequin (no scans, no anatomical detail), so the population is stylised, not statistical. No eyes, teeth, tongue, hair or clothing; hands are mitten + thumb. Expressions are simple displacement fields (the mouth is a groove, not a cavity). The text model only understands the project's controlled vocabulary (it matches the rule parser to within noise on held-out synthetic captions; that is a consistency check, not a language-understanding result). Image→character is not implemented. Skin bake time on one CPU core: ~15 s (1k), ~1 min (2k), ~6 min (4k).

## Use with Claude
```bash
pip install -e .
claude mcp add meshforge -- meshforge-mcp
```
Remote (cloud box): run `deploy/bootstrap_cloud.sh`, then add `http://<host>:8000/mcp` as a connector.

## What works today vs. what you still need to supply
- **Works now (tested):** MCP server, job system, topology budgets, numpy decimation fallback, Blender headless pipeline script (quadriflow remesh, smart UV, GLB/FBX/STL export), heat maps, texture baking, print watertight checks.
- **Not included — the generative model.** The default `ProceduralBackend` only assembles primitives from keywords so the pipeline is runnable offline; it is not AI. Output quality like Meshy requires a trained image/text-to-3D model on a GPU. Wire yours in via `meshforge-worker` (`MESHFORGE_MODEL=module:function` returning `(verts, faces)`) and set `MESHFORGE_WORKER_URL`.
- **Blender path:** the assemble/pipeline scripts are tested through the `bpy` pip module (`MESHFORGE_BPY_PYTHON`); a full desktop/headless Blender binary (`BLENDER_BIN`) is untested here. Failures fall back to the numpy path and are recorded as `blender_error` in the asset status.
- **Free GPU reality:** Colab/Kaggle free tiers give a T4/P100 with session limits and no stable public URL (use a tunnel). Fine for development, not for a production service.

## Training your own generator
A full pipeline lives in `src/meshforge/train` (open-license mesh sourcing, headless Blender PBR rendering, captions, curation with license allowlist, shape VAE, image/text-conditioned rectified-flow transformer, evaluation, sampling, worker integration). See [docs/TRAINING.md](docs/TRAINING.md) for commands, verified status and the data/compute needed for Meshy-class quality. The pipeline is smoke-tested on CPU with synthetic data only; no production-quality model exists yet.

### Licensing notes
Plan: train a sparse-voxel/structured-latent shape model on data you have rights to. TRELLIS (MIT) and Hunyuan3D (Tencent Community License) are references for architecture and benchmarks. Check licenses before using weights or outputs: Hunyuan3D's license excludes the EU, UK and South Korea and has commercial thresholds; many 3D datasets (Objaverse subsets) carry mixed per-asset licenses, so filter to CC0/CC-BY. A model trained on that data and released under your terms is your own; fine-tuning their weights is a derivative and inherits their license.

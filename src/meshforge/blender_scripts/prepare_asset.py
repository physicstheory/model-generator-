"""Runs INSIDE Blender (or the bpy module):  blender -b -P prepare_asset.py -- cfg.json

One launch per asset:
  1. import any format (glb/gltf/obj/fbx/stl/ply), drop cameras/lights, bake hierarchy to world space
  2. normalise to the training frame (Y-up, bbox centred, longest side 1.9) and export clean triangulated OBJ
  3. report PBR material coverage (base colour / normal / metal-rough textures)
  4. render N conditioning views with physically based lighting (Cycles, transparent bg, RGBA PNG)
     Views use the SAME camera convention as train.data.render_view: the object is rotated by R
     (R = Rx(pitch) @ Ry(yaw), data frame) and viewed orthographically from +Z with +Y up, spanning [-1,1].
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import mathutils
import numpy as np

# Data frame (Y-up) -> Blender frame (Z-up): glTF/OBJ importers apply exactly this mapping.
T = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


def cfg():
    return json.load(open(sys.argv[sys.argv.index("--") + 1]))


def rot_yaw_pitch(yaw, pitch):  # identical to meshforge.train.data.rot_yaw_pitch
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rx @ ry


def mat4(r3, trans=(0, 0, 0)):
    m = mathutils.Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            m[i][j] = float(r3[i][j])
        m[i][3] = float(trans[i])
    return m


def import_asset(path):
    ext = Path(path).suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=path)
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    else:
        raise RuntimeError(f"unsupported format {ext}")


def clean_scene():
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        raise RuntimeError("no mesh geometry in asset")
    for o in meshes:  # flatten hierarchy, preserving world transform
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(bpy.context.scene.objects):
        if o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)
    return meshes


def world_bounds(objs):
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for o in objs:
        me = o.evaluated_get(dg).to_mesh()
        n = len(me.vertices)
        v = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", v)
        v = v.reshape(n, 3).astype(np.float64)
        w = np.array(o.matrix_world)
        v = v @ w[:3, :3].T + w[:3, 3]
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        o.evaluated_get(dg).to_mesh_clear()
    return lo, hi


def pbr_report(objs):
    rep = {"materials": 0, "base_color_tex": 0, "normal_tex": 0, "metal_rough_tex": 0}
    seen = set()
    for o in objs:
        for slot in o.material_slots:
            m = slot.material
            if m is None or m.name in seen or not m.node_tree:
                continue
            seen.add(m.name)
            rep["materials"] += 1
            for n in m.node_tree.nodes:
                if n.type != "BSDF_PRINCIPLED":
                    continue
                def tex(name):
                    s = n.inputs.get(name)
                    return bool(s and s.is_linked and any(l.from_node.type == "TEX_IMAGE" or l.from_node.type == "NORMAL_MAP" for l in s.links))
                rep["base_color_tex"] += tex("Base Color")
                rep["normal_tex"] += tex("Normal")
                rep["metal_rough_tex"] += tex("Roughness") or tex("Metallic")
    rep["pbr_ready"] = rep["base_color_tex"] > 0 and (rep["normal_tex"] > 0 or rep["metal_rough_tex"] > 0)
    return rep


def setup_render(scene, c):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = c.get("samples", 48)
    scene.cycles.use_denoising = c.get("denoise", True)
    scene.cycles.device = "GPU" if c.get("gpu") else "CPU"
    scene.render.resolution_x = scene.render.resolution_y = c.get("res", 256)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"  # no tone-mapping look: colours stay faithful
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"; cam.data.ortho_scale = 2.0; cam.data.clip_start = 0.1; cam.data.clip_end = 50
    cam.location = (0, -6, 0); cam.rotation_euler = (math.pi / 2, 0, 0)  # looks along +Y_blender = -Z_data
    scene.collection.objects.link(cam); scene.camera = cam


def set_lighting(scene, rng, hdris):
    for o in [o for o in scene.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(o, do_unlink=True)
    w = scene.world or bpy.data.worlds.new("w")
    scene.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs[0], out.inputs[0])
    if hdris:
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(rng.choice(hdris), check_existing=True)
        mp = nt.nodes.new("ShaderNodeMapping"); tc = nt.nodes.new("ShaderNodeTexCoord")
        mp.inputs["Rotation"].default_value[2] = rng.uniform(0, 2 * math.pi)
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs[0], env.inputs["Vector"]); nt.links.new(env.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = rng.uniform(0.7, 1.5)
    else:  # procedural studio: neutral ambient + key/fill/rim, randomised per view
        g = rng.uniform(0.35, 0.9)
        bg.inputs[0].default_value = (g, g, g * rng.uniform(0.95, 1.1), 1)
        bg.inputs[1].default_value = rng.uniform(0.6, 1.4)
        for name, strength, az, el in (("key", rng.uniform(2, 5), rng.uniform(-1.2, 1.2), rng.uniform(0.4, 1.1)), ("fill", rng.uniform(0.5, 1.5), rng.uniform(-2.5, -1.0), rng.uniform(0.1, 0.8)), ("rim", rng.uniform(1, 3), rng.uniform(2.2, 4.0), rng.uniform(0.3, 1.0))):
            ld = bpy.data.lights.new(name, "SUN"); ld.energy = strength; ld.angle = rng.uniform(0.05, 0.4)
            lo = bpy.data.objects.new(name, ld)
            # direction from the camera side (-Y blender), azimuth around Z, elevation above horizon
            lo.location = (math.sin(az) * math.cos(el) * 6, -math.cos(az) * math.cos(el) * 6, math.sin(el) * 6)
            d = -mathutils.Vector(lo.location)
            lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
            scene.collection.objects.link(lo)


def main():
    c = cfg()
    out = Path(c["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    import_asset(c["input"])
    objs = clean_scene()
    pbr = pbr_report(objs)
    lo, hi = world_bounds(objs)
    ext = float((hi - lo).max())
    if not np.isfinite(ext) or ext <= 1e-9:
        raise RuntimeError("degenerate bounds")
    s = 1.9 / ext  # == 0.95 / (extent/2), same as train.data.preprocess
    center = (lo + hi) / 2
    norm = mat4(np.eye(3) * s, -center * s)
    for o in objs:
        o.matrix_world = norm @ o.matrix_world
    bpy.context.view_layer.update()

    # geometry for training (clean, triangulated, Y-up, materials stripped)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.wm.obj_export(filepath=str(out / "geometry.obj"), export_selected_objects=True, export_materials=False, export_uv=False, export_normals=False, export_triangulated_mesh=True)
    if c.get("export_glb", True):
        try:
            bpy.ops.export_scene.gltf(filepath=str(out / "asset_norm.glb"), export_format="GLB", use_selection=True)
        except Exception as e:
            print("glb export failed:", e)

    views = []
    n_views = c.get("n_views", 0)
    if n_views:
        scene = bpy.context.scene
        setup_render(scene, c)
        pivot = bpy.data.objects.new("pivot", None); scene.collection.objects.link(pivot)
        for o in objs:
            o.parent = pivot  # identity parent-inverse: local == world at this point
        rng = random.Random(c.get("seed", 0))
        hdris = [str(p) for p in Path(c["hdri_dir"]).glob("*.hdr")] + [str(p) for p in Path(c["hdri_dir"]).glob("*.exr")] if c.get("hdri_dir") else []
        for i in range(n_views):
            yaw, pitch = rng.uniform(-math.pi, math.pi), rng.uniform(-0.35, 0.7)
            R = rot_yaw_pitch(yaw, pitch)
            pivot.matrix_world = mat4(T @ R @ T.T)  # same rotation expressed in Blender axes
            set_lighting(scene, rng, hdris)
            f = out / f"view_{i:02d}.png"
            scene.render.filepath = str(f)
            bpy.ops.render.render(write_still=True)
            views.append({"file": f.name, "R": R.tolist(), "yaw": yaw, "pitch": pitch})
    json.dump({"views": views, "pbr": pbr, "bounds_before": [lo.tolist(), hi.tolist()], "scale": s, "blender": bpy.app.version_string}, open(out / "views.json", "w"))


main()

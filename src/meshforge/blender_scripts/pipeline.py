"""Runs INSIDE headless Blender:  blender -b -P pipeline.py -- job.json
Imports an OBJ, builds quad-dominant AAA topology, UV unwraps, exports GLB/FBX/STL/OBJ."""
import json
import sys

import bpy
import bmesh


def args():
    return json.load(open(sys.argv[sys.argv.index("--") + 1]))


def main():
    cfg = args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=cfg["input"])
    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    target = cfg["target_tris"]

    # 1. Voxel/quad remesh gives even, quad-dominant flow; then collapse to budget.
    if cfg.get("quad_dominant", True):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.tris_convert_to_quads(face_threshold=0.6981, shape_threshold=0.6981)
        bpy.ops.object.mode_set(mode="OBJECT")
        try:
            bpy.ops.object.quadriflow_remesh(target_faces=max(target // 2, 100), use_mesh_symmetry=False, use_preserve_sharp=True, seed=0)
        except Exception as e:  # quadriflow fails on non-manifold input
            print("quadriflow failed, falling back to decimate:", e)
    cur = len(obj.data.polygons) * 2
    if cur < 0.6 * target:  # below budget: simple (shape-preserving) subdivision up to the target
        import math
        levels = int(math.floor(math.log(target / max(cur, 1), 4) + 0.35))
        if levels > 0:
            mod = obj.modifiers.new("sub", "SUBSURF")
            mod.subdivision_type = "SIMPLE"; mod.levels = levels; mod.render_levels = levels
            bpy.ops.object.modifier_apply(modifier=mod.name)
        cur = len(obj.data.polygons) * 2
    if cur > target:
        mod = obj.modifiers.new("dec", "DECIMATE")
        mod.ratio = max(target / cur, 0.01)
        mod.use_collapse_triangulate = False
        bpy.ops.object.modifier_apply(modifier=mod.name)

    # 2. print profile: weld + fill holes + make normals consistent
    if cfg.get("watertight"):
        bm = bmesh.new(); bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=64)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data); bm.free()
    else:
        bpy.ops.object.shade_smooth()
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=cfg.get("uv_margin", 0.003))
        bpy.ops.object.mode_set(mode="OBJECT")

    # 3. export
    for fmt, path in cfg["outputs"].items():
        if fmt == "glb":
            bpy.ops.export_scene.gltf(filepath=path, export_format="GLB")
        elif fmt == "fbx":
            bpy.ops.export_scene.fbx(filepath=path)
        elif fmt == "stl":
            bpy.ops.wm.stl_export(filepath=path, global_scale=cfg.get("stl_scale", 1.0))
        elif fmt == "obj":
            bpy.ops.wm.obj_export(filepath=path)
    json.dump({"tris": sum(len(p.vertices) - 2 for p in obj.data.polygons), "quads": sum(1 for p in obj.data.polygons if len(p.vertices) == 4), "polys": len(obj.data.polygons)}, open(cfg["report"], "w"))


main()

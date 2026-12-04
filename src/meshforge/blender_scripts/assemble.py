"""Runs INSIDE Blender:  blender -b -P assemble.py -- cfg.json
Builds the final game-ready asset: mesh (+UVs) + PBR material from baked PNGs + armature + skin weights -> GLB/FBX.

cfg: {obj, textures:{albedo,roughness,metallic}?, blueprint:{...}?, weights:{idx,w,names}?, outputs:{glb,fbx}, report}
Coordinates arrive in the model frame (Y up); Blender's importers/our conversion map (x,y,z)->(x,-z,y)."""
import json
import sys

import bpy


def cfg():
    return json.load(open(sys.argv[sys.argv.index("--") + 1]))


def zup(p):  # model frame (Y up) -> Blender (Z up), same mapping the OBJ/glTF importers use
    return (p[0], -p[2], p[1])


def make_material(name, tex):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def img(path, noncolor):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(path)
        if noncolor:
            n.image.colorspace_settings.name = "Non-Color"
        return n

    if tex.get("albedo"):
        nt.links.new(img(tex["albedo"], False).outputs["Color"], bsdf.inputs["Base Color"])
    if tex.get("roughness"):
        nt.links.new(img(tex["roughness"], True).outputs["Color"], bsdf.inputs["Roughness"])
    if tex.get("metallic"):
        nt.links.new(img(tex["metallic"], True).outputs["Color"], bsdf.inputs["Metallic"])
    if tex.get("normal"):  # tangent-space (OpenGL) normal map
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.0
        nt.links.new(img(tex["normal"], True).outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_armature(bp):
    arm_data = bpy.data.armatures.new("Armature")
    arm = bpy.data.objects.new("Armature", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = {}
    for j in bp["joints"]:  # parents are listed before children
        b = arm_data.edit_bones.new(j["name"])
        b.head, b.tail = zup(j["head"]), zup(j["tail"])
        if (b.tail - b.head).length < 1e-5:
            b.tail = b.head + type(b.head)((0, 0, 0.01))
        if j["parent"]:
            b.parent = eb[j["parent"]]
            b.use_connect = False
        eb[j["name"]] = b
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def main():
    c = cfg()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=c["obj"])
    obj = bpy.context.selected_objects[0]
    obj.name = c.get("name", "asset")
    bpy.ops.object.shade_smooth()
    if c.get("textures"):
        obj.data.materials.clear()
        obj.data.materials.append(make_material("pbr", c["textures"]))
    report = {"vertices": len(obj.data.vertices), "uv_layers": len(obj.data.uv_layers), "textured": bool(c.get("textures")), "bones": 0}

    if c.get("shape_keys"):  # morph targets: npz of per-vertex deltas (model frame, Y up) -> glTF morph targets
        import numpy as np
        z = np.load(c["shape_keys"]["npz"])
        obj.shape_key_add(name="Basis", from_mix=False)
        n = len(obj.data.vertices)
        co = np.empty(n * 3, np.float32); obj.data.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        for key in z.files:
            d = z[key].astype(np.float32)
            if len(d) != n:
                raise RuntimeError(f"shape key {key}: {len(d)} deltas for {n} vertices")
            sk = obj.shape_key_add(name=key, from_mix=False)
            sk.data.foreach_set("co", (co + np.stack([d[:, 0], -d[:, 2], d[:, 1]], 1)).ravel())
        report["shape_keys"] = list(z.files)

    if c.get("blueprint") and c.get("weights"):
        W = c["weights"]
        if len(obj.data.vertices) != len(W["idx"]):
            raise RuntimeError(f"vertex count mismatch: blender {len(obj.data.vertices)} vs weights {len(W['idx'])} (weights must be computed on this exact OBJ)")
        arm = build_armature(c["blueprint"])
        names = W["names"]
        groups = {n: obj.vertex_groups.new(name=n) for n in names}
        for vi, (bi, bw) in enumerate(zip(W["idx"], W["w"])):
            for b, w in zip(bi, bw):
                if w > 1e-5:
                    groups[names[b]].add([vi], float(w), "REPLACE")
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        obj.parent = arm
        report["bones"] = len(names)

    bpy.ops.object.select_all(action="SELECT")
    for fmt, path in c["outputs"].items():
        if fmt == "glb":
            bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_skins=True, export_materials="EXPORT")
        elif fmt == "fbx":
            bpy.ops.export_scene.fbx(filepath=path, add_leaf_bones=False, bake_anim=False)
    json.dump(report, open(c["report"], "w"))


main()

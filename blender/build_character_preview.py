"""Build a simple 2D cutout character preview from AI Media Lab JSON.

Run with:
  blender --background --python blender/build_character_preview.py -- artifacts/character_demo/character_animation.json artifacts/character_demo/preview.blend
Blender is optional and is never launched by the Python engine.
"""
import bpy
import json
import math
import sys
from pathlib import Path
from mathutils import Vector


def args_after_separator():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 2:
        raise SystemExit("Expected input manifest JSON and output .blend path after --")
    return Path(args[0]), Path(args[1])


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.armatures, bpy.data.cameras, bpy.data.lights, bpy.data.materials):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.72
    return mat


def capsule_mesh(name, length, width, mat, armature, bone_name, depth=0.07):
    radius = width * 0.5
    points = []
    steps = 8
    for i in range(steps + 1):
        a = -math.pi / 2 + math.pi * i / steps
        points.append((radius * math.cos(a), radius + radius * math.sin(a)))
    for i in range(steps + 1):
        a = math.pi / 2 + math.pi * i / steps
        points.append((radius * math.cos(a), length - radius + radius * math.sin(a)))
    verts = [(x, z, -depth/2) for x,z in points] + [(x, z, depth/2) for x,z in points]
    n = len(points)
    faces = [tuple(range(n)), tuple(range(n, 2*n))]
    for i in range(n):
        j = (i+1) % n
        faces.append((i,j,n+j,n+i))
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    obj.location = (0,0,0)
    obj.rotation_euler = (0,0,0)
    return obj


def sphere_mesh(name, radius, mat, armature, bone_name):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=radius, location=(0,0,0))
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    obj.location = (0,0,0)
    obj.scale = (1, 1.15, 0.45)
    obj.location = (0, 0.20, 0)
    return obj


def main():
    source, output = args_after_separator()
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if manifest.get("schema") != "ai-media-lab.character-animation.v1":
        raise ValueError("Unsupported character animation manifest schema")
    clear_scene()
    arm_data = bpy.data.armatures.new("AML_CharacterRig")
    arm = bpy.data.objects.new("AML_CharacterRig", arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    by_name = {}
    for item in manifest["skeleton"]:
        bone = arm_data.edit_bones.new(item["name"])
        start = item["start"]
        end = item["end"]
        bone.head = (start[0], start[1], 0.0)
        bone.tail = (end[0], end[1], 0.0)
        if (Vector(bone.tail) - Vector(bone.head)).length < 0.001:
            bone.tail.y += 0.001
        bone.align_roll(Vector((0.0, 0.0, 1.0)))
        by_name[item["name"]] = bone
    for item in manifest["skeleton"]:
        parent = item.get("parent")
        if parent:
            by_name[item["name"]].parent = by_name[parent]
            by_name[item["name"]].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    ink = material("Ink | midnight", (0.025,0.035,0.075))
    skin = material("Skin | warm", (0.92,0.66,0.48))
    cloth = material("Cloth | cobalt", (0.10,0.22,0.52))
    accent = material("Accent | cyan", (0.12,0.75,0.95))
    widths = {
        "torso": .30, "neck": .11, "left_shoulder": .12, "left_upper_arm": .12, "left_forearm": .10,
        "right_shoulder": .12, "right_upper_arm": .12, "right_forearm": .10, "left_thigh": .16,
        "left_shin": .13, "right_thigh": .16, "right_shin": .13,
    }
    for item in manifest["skeleton"]:
        name = item["name"]
        length = max(float(item["length"]), 0.04)
        if name in widths:
            mat = cloth if name == "torso" else (skin if "arm" in name or "forearm" in name or "shoulder" in name else ink)
            capsule_mesh("Part_" + name, length, widths[name], mat, arm, name)
    sphere_mesh("Head", .19, skin, arm, "head")

    for frame in manifest["frames"]:
        arm.pose.bones["root"].location = (frame["root_offset"][0], frame["root_offset"][1], 0.0)
        for name, angle in frame["angles"].items():
            pb = arm.pose.bones.get(name)
            if pb is None:
                continue
            pb.rotation_mode = "XYZ"
            pb.rotation_euler[1] = 0.0
            pb.rotation_euler[2] = float(angle)
            pb.keyframe_insert(data_path="rotation_euler", frame=frame["frame"], group=name)
        arm.pose.bones["root"].keyframe_insert(data_path="location", frame=frame["frame"], group="root")
    scene = bpy.context.scene
    scene.render.fps = int(manifest["fps"])
    scene.frame_start = 1
    scene.frame_end = int(manifest["frames"][-1]["frame"])
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    # Orthographic camera and a simple lit 2D stage.
    bpy.ops.object.camera_add(location=(0.0, 0.45, 5.0))
    camera = bpy.context.object
    camera.name = "AML_PreviewCamera"
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.8
    scene.camera = camera
    bpy.ops.object.light_add(type="AREA", location=(0.0, 1.5, 3.0))
    light = bpy.context.object
    light.name = "AML_KeyLight"
    light.data.energy = 450
    light.data.shape = "DISK"
    light.data.size = 4.0
    scene.world.color = (0.015, 0.02, 0.05)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "//character_preview_"
    scene.view_settings.view_transform = "Standard"
    scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print("CHARACTER BLENDER PREVIEW READY:", output)
    print("Frames:", scene.frame_end, "FPS:", scene.render.fps)


if __name__ == "__main__":
    main()

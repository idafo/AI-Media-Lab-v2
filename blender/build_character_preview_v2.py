"""Build a clean stylized 2D character preview from an AI Media Lab animation manifest.

This is an artwork/rig QC scene, not final character art. Mesh parts are
bone-parented in the armature's local XY plane and overlap at joints to avoid
the disconnected-capsule look of the first prototype.

Run:
  blender --background --python blender/build_character_preview_v2.py -- \
    artifacts/character_demo/character_animation.json \
    artifacts/character_demo/preview_v2.blend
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
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.armatures,
                       bpy.data.cameras, bpy.data.lights, bpy.data.materials):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def make_material(name, color, roughness=0.82):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def mesh_object(name, vertices, faces, mat, armature, bone_name, bevel=0.0):
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    if bevel > 0:
        mod = obj.modifiers.new("Soft illustrated edges", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.limit_method = "ANGLE"
    return obj


def extruded_polygon(name, points, depth, mat, armature, bone_name, bevel=0.012):
    """Create a closed 2.5D polygon in bone-local XY; local Z is camera depth."""
    n = len(points)
    verts = [(x, y, -depth * 0.5) for x, y in points]
    verts += [(x, y, depth * 0.5) for x, y in points]
    faces = [tuple(range(n)), tuple(range(2*n - 1, n - 1, -1))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n + j, n + i))
    return mesh_object(name, verts, faces, mat, armature, bone_name, bevel)


def capsule(name, length, width, depth, mat, armature, bone_name):
    """Rounded limb segment aligned to the bone's local +Y axis."""
    length = max(float(length), width * 0.72)
    r = min(width * 0.5, length * 0.48)
    points = []
    steps = 8
    for i in range(steps + 1):
        a = math.pi + math.pi * i / steps
        points.append((r * math.cos(a), r + r * math.sin(a)))
    for i in range(steps + 1):
        a = math.pi * i / steps
        points.append((r * math.cos(a), length - r + r * math.sin(a)))
    return extruded_polygon(name, points, depth, mat, armature, bone_name,
                            bevel=min(0.012, depth * 0.22))


def ellipsoid(name, location, scale, mat, armature, bone_name):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32, ring_count=20, radius=1.0, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.parent = armature
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    obj.location = location
    obj.scale = scale
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def bone_lengths(manifest):
    return {item["name"]: max(float(item.get("length", 0.0)), 0.035)
            for item in manifest["skeleton"]}


def build_artwork(manifest, arm):
    lengths = bone_lengths(manifest)
    ink = make_material("AML | deep ink", (0.025, 0.035, 0.075))
    skin = make_material("AML | warm skin", (0.82, 0.56, 0.43))
    skin_light = make_material("AML | skin highlight", (0.98, 0.75, 0.59))
    cloth = make_material("AML | cobalt jacket", (0.075, 0.16, 0.38))
    cloth_light = make_material("AML | jacket panels", (0.16, 0.32, 0.62))
    trim = make_material("AML | pale trim", (0.55, 0.78, 0.92))
    sole = make_material("AML | boot sole", (0.035, 0.045, 0.085))

    # Torso and pelvis overlap deliberately: no open seam at the waist.
    torso_len = lengths.get("torso", 0.72)
    torso_points = [
        (-0.115, 0.055), (-0.155, 0.15), (-0.17, 0.38),
        (-0.145, torso_len * 0.91), (-0.105, torso_len),
        (0.105, torso_len), (0.145, torso_len * 0.91),
        (0.17, 0.38), (0.155, 0.15), (0.115, 0.055)
    ]
    extruded_polygon("Body | shaped torso", torso_points, 0.105, cloth,
                     arm, "torso", 0.025)
    extruded_polygon("Body | chest panel", [
        (-0.105, 0.39), (-0.092, torso_len * 0.91),
        (0.092, torso_len * 0.91), (0.105, 0.39)
    ], 0.112, cloth_light, arm, "torso", 0.014)
    ellipsoid("Body | pelvis", (0.0, -0.035, 0.0),
              (0.165, 0.115, 0.061), cloth, arm, "torso")

    # Neck and head: the head sits above the neck bone, not as a floating proxy.
    if "neck" in lengths:
        capsule("Body | neck", lengths["neck"] * 1.28, 0.105, 0.085,
                skin, arm, "neck")
    head_bone = "head" if "head" in lengths else "neck"
    head_y = max(0.08, lengths.get("head", 0.20) * 0.48)
    ellipsoid("Head | face", (0.0, head_y, 0.0),
              (0.155, 0.19, 0.115), skin, arm, head_bone)
    ellipsoid("Head | hair cap", (0.0, head_y + 0.105, -0.006),
              (0.158, 0.105, 0.119), ink, arm, head_bone)
    # Simple readable face marks, kept subtle for a neutral base character.
    ellipsoid("Face | left eye", (-0.052, head_y + 0.008, 0.106),
              (0.012, 0.021, 0.008), ink, arm, head_bone)
    ellipsoid("Face | right eye", (0.052, head_y + 0.008, 0.106),
              (0.012, 0.021, 0.008), ink, arm, head_bone)

    limb_widths = {
        "left_shoulder": 0.125, "right_shoulder": 0.125,
        "left_upper_arm": 0.105, "right_upper_arm": 0.105,
        "left_forearm": 0.085, "right_forearm": 0.085,
        "left_thigh": 0.145, "right_thigh": 0.145,
        "left_shin": 0.105, "right_shin": 0.105,
    }
    for name, width in limb_widths.items():
        if name not in lengths:
            continue
        is_leg = "thigh" in name or "shin" in name
        mat = skin if ("forearm" in name or "shoulder" in name) else (
            cloth if is_leg else cloth_light)
        capsule("Limb | " + name, lengths[name] * 1.08, width,
                0.072, mat, arm, name)

    # Joint caps hide tiny gaps while keeping the silhouette continuous.
    for name in ("left_shoulder", "right_shoulder"):
        if name in lengths:
            ellipsoid("Joint | " + name, (0.0, 0.035, 0.0),
                      (0.068, 0.071, 0.052), skin, arm, name)
    for name in ("left_forearm", "right_forearm"):
        if name in lengths:
            ellipsoid("Hand | " + name, (0.0, lengths[name] * 0.94, 0.0),
                      (0.057, 0.071, 0.045), skin_light, arm, name)

    for side in ("left", "right"):
        shin = side + "_shin"
        if shin in lengths:
            # Feet extend forward in character-local +X; mirror the other side.
            sign = -1.0 if side == "left" else 1.0
            foot_points = [
                (-0.045, 0.015), (-0.035, 0.07), (0.045, 0.075),
                (0.115 * sign, 0.035), (0.12 * sign, -0.015),
                (0.035, -0.035), (-0.04, -0.025)
            ]
            extruded_polygon("Foot | " + side, foot_points, 0.085,
                             ink, arm, shin, 0.012)
            ellipsoid("Foot | sole " + side, (0.035 * sign, 0.0, 0.0),
                      (0.09, 0.025, 0.047), sole, arm, shin)


def configure_camera_and_scene(scene):
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.fps = int(scene.get("aml_fps", 60))
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.world.color = (0.025, 0.032, 0.065)
    # Use the engine name supported by this Blender build.
    available_engines = {
        item.identifier
        for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items
    }
    scene.render.engine = ("BLENDER_EEVEE_NEXT"
                           if "BLENDER_EEVEE_NEXT" in available_engines
                           else "BLENDER_EEVEE")
    bpy.ops.object.camera_add(location=(0.0, 0.45, 5.0))
    camera = bpy.context.object
    camera.name = "AML | Preview Camera"
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.35
    scene.camera = camera
    bpy.ops.object.light_add(type="AREA", location=(-2.0, 2.8, 4.0))
    light = bpy.context.object
    light.name = "AML | Soft Key"
    light.data.energy = 360
    light.data.shape = "DISK"
    light.data.size = 4.5
    light.rotation_euler = (math.radians(18), 0.0, math.radians(-18))


def main():
    source, output = args_after_separator()
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if manifest.get("schema") != "ai-media-lab.character-animation.v1":
        raise ValueError("Unsupported character animation manifest schema")
    if not manifest.get("skeleton") or not manifest.get("frames"):
        raise ValueError("Manifest must contain skeleton and animation frames")

    clear_scene()
    arm_data = bpy.data.armatures.new("AML | Character Rig")
    arm = bpy.data.objects.new("AML | Character Rig", arm_data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = {}
    for item in manifest["skeleton"]:
        bone = arm_data.edit_bones.new(item["name"])
        start, end = item["start"], item["end"]
        bone.head = (float(start[0]), float(start[1]), 0.0)
        bone.tail = (float(end[0]), float(end[1]), 0.0)
        if (Vector(bone.tail) - Vector(bone.head)).length < 0.001:
            bone.tail.y += 0.001
        bone.align_roll(Vector((0.0, 0.0, 1.0)))
        edit_bones[item["name"]] = bone
    for item in manifest["skeleton"]:
        parent = item.get("parent")
        if parent:
            if parent not in edit_bones:
                raise ValueError("Unknown parent bone: " + parent)
            edit_bones[item["name"]].parent = edit_bones[parent]
            edit_bones[item["name"]].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    build_artwork(manifest, arm)
    for frame in manifest["frames"]:
        scene_frame = int(frame["frame"])
        root = arm.pose.bones.get("root")
        if root:
            root.location = (float(frame["root_offset"][0]),
                             float(frame["root_offset"][1]), 0.0)
            root.keyframe_insert(data_path="location", frame=scene_frame,
                                 group="root")
        for name, angle in frame["angles"].items():
            pb = arm.pose.bones.get(name)
            if pb is None:
                continue
            pb.rotation_mode = "XYZ"
            pb.rotation_euler[2] = float(angle)
            pb.keyframe_insert(data_path="rotation_euler", frame=scene_frame,
                               group=name)

    scene = bpy.context.scene
    scene["aml_fps"] = int(manifest["fps"])
    scene.render.fps = int(manifest["fps"])
    scene.frame_start = int(manifest["frames"][0]["frame"])
    scene.frame_end = int(manifest["frames"][-1]["frame"])
    configure_camera_and_scene(scene)
    scene.frame_set(scene.frame_start)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print("CHARACTER ARTWORK PREVIEW V2 READY:", output)
    print("Frames:", scene.frame_end, "FPS:", scene.render.fps)
    print("Artwork: shaped torso, pelvis, neck/head, overlapping limbs, hands and feet")


if __name__ == "__main__":
    main()

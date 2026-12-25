"""V3 character artwork preview: world-space geometry skinned to the armature.

Unlike V2, this builder does not bone-parent geometry in bone-local coordinates.
It constructs silhouettes in the manifest's scene coordinates and binds each
piece with an Armature modifier + vertex groups. This makes joint placement
predictable and keeps the art aligned with the Python rig.

Run:
  blender --background --python blender/build_character_preview_v3.py -- \
    artifacts/character_demo/character_animation.json \
    artifacts/character_demo/preview_v3.blend
"""
import bpy
import json
import math
import sys
from pathlib import Path
from mathutils import Vector


def cli_paths():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if len(args) != 2:
        raise SystemExit("Expected manifest JSON and output .blend after --")
    return Path(args[0]), Path(args[1])


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.armatures,
                       bpy.data.cameras, bpy.data.lights, bpy.data.materials):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)


def material(name, color, metallic=0.0, roughness=0.72):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
    return m


def add_weighted_mesh(name, verts, faces, mat, arm, weights, bevel=0.0):
    mesh = bpy.data.meshes.new(name + " Mesh")
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    groups = {}
    for bone_name, weight in weights.items():
        if bone_name in arm.data.bones and weight > 0:
            group = obj.vertex_groups.new(name=bone_name)
            group.add(list(range(len(verts))), float(weight), "REPLACE")
            groups[bone_name] = group
    if not groups:
        raise ValueError("No valid deform bone weights for " + name)
    mod = obj.modifiers.new("Character deformation", "ARMATURE")
    mod.object = arm
    mod.use_deform_preserve_volume = True
    if bevel:
        b = obj.modifiers.new("Soft silhouette edge", "BEVEL")
        b.width = bevel
        b.segments = 3
        b.limit_method = "ANGLE"
    return obj


def ellipse_mesh(cx, cy, rx, ry, depth, segments=32):
    verts = [(cx, cy, depth)]
    for i in range(segments):
        a = 2 * math.pi * i / segments
        verts.append((cx + math.cos(a) * rx, cy + math.sin(a) * ry, depth))
    faces = [(0, i + 1, (i + 1) % segments + 1) for i in range(segments)]
    return verts, faces


def add_ellipse(name, center, radii, depth, mat, arm, bone, segments=32):
    v, f = ellipse_mesh(center[0], center[1], radii[0], radii[1], depth, segments)
    return add_weighted_mesh(name, v, f, mat, arm, {bone: 1.0})


def add_capsule(name, start, end, radius, depth, mat, arm, bone, aspect=1.0):
    a = Vector((start[0], start[1]))
    b = Vector((end[0], end[1]))
    axis = b - a
    if axis.length < 1e-5:
        axis = Vector((0, 1))
    direction = axis.normalized()
    normal = Vector((-direction.y, direction.x))
    # Rounded capsule, with the cap extension kept modest to avoid sausage joints.
    cap = min(radius, axis.length * 0.22)
    verts = []
    steps = 8
    for i in range(steps + 1):
        angle = math.pi + math.pi * i / steps
        p = a + direction * cap + (direction * math.cos(angle) + normal * math.sin(angle)) * radius
        verts.append((p.x, p.y, depth))
    for i in range(steps + 1):
        angle = math.pi * i / steps
        p = b - direction * cap + (direction * math.cos(angle) + normal * math.sin(angle)) * radius
        verts.append((p.x, p.y, depth))
    faces = [tuple(range(len(verts)))]
    return add_weighted_mesh(name, verts, faces, mat, arm, {bone: 1.0})


def add_polygon(name, points, depth, mat, arm, bone, bevel=0.008):
    verts = [(x, y, depth) for x, y in points]
    faces = [tuple(range(len(verts)))]
    return add_weighted_mesh(name, verts, faces, mat, arm, {bone: 1.0}, bevel)


def setup_armature(manifest):
    data = bpy.data.armatures.new("AML V3 | Skeleton")
    arm = bpy.data.objects.new("AML V3 | Character Rig", data)
    bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    edit = {}
    for item in manifest["skeleton"]:
        bone = data.edit_bones.new(item["name"])
        bone.head = (item["start"][0], item["start"][1], 0)
        bone.tail = (item["end"][0], item["end"][1], 0)
        if (Vector(bone.tail) - Vector(bone.head)).length < 0.001:
            bone.tail.y += 0.001
        bone.align_roll(Vector((0, 0, 1)))
        edit[item["name"]] = bone
    for item in manifest["skeleton"]:
        parent = item.get("parent")
        if parent:
            edit[item["name"]].parent = edit[parent]
            edit[item["name"]].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def build_art(manifest, arm):
    bones = {b["name"]: b for b in manifest["skeleton"]}
    ink = material("AML V3 | ink", (0.018, 0.025, 0.055))
    skin = material("AML V3 | skin", (0.88, 0.64, 0.52))
    skin_shadow = material("AML V3 | skin shadow", (0.58, 0.34, 0.29))
    jacket = material("AML V3 | midnight jacket", (0.055, 0.105, 0.24))
    jacket_light = material("AML V3 | blue panels", (0.10, 0.22, 0.43))
    pants = material("AML V3 | trousers", (0.045, 0.075, 0.15))
    boots = material("AML V3 | boots", (0.025, 0.035, 0.075))
    trim = material("AML V3 | trim", (0.45, 0.72, 0.88))

    torso = bones["torso"]
    x0, y0 = torso["start"]
    x1, y1 = torso["end"]
    h = max(0.35, math.hypot(x1-x0, y1-y0))
    # A clean tapered jacket silhouette: narrow waist, broad chest, sloped shoulders.
    profile = [
        (-0.105, 0.06), (-0.135, 0.17), (-0.145, 0.34),
        (-0.205, h*0.73), (-0.19, h*0.91), (-0.125, h),
        (0.125, h), (0.19, h*0.91), (0.205, h*0.73),
        (0.145, 0.34), (0.135, 0.17), (0.105, 0.06)
    ]
    add_polygon("Torso | continuous jacket silhouette",
                [(x0+x, y0+y) for x,y in profile], 0.02, jacket, arm, "torso", 0.018)
    add_polygon("Torso | chest inset", [
        (x0-0.115,y0+h*0.56),(x0-0.145,y0+h*0.88),
        (x0+0.145,y0+h*0.88),(x0+0.115,y0+h*0.56)
    ], 0.035, jacket_light, arm, "torso", 0.01)

    # Neck and head are placed from actual solved joint coordinates, not guessed offsets.
    neck = bones.get("neck")
    head = bones.get("head")
    if neck:
        ns, ne = neck["start"], neck["end"]
        add_capsule("Neck | connected", ns, ne, 0.055, 0.07, skin, arm, "neck")
    if head:
        hs, he = head["start"], head["end"]
        cx, cy = (hs[0]+he[0])*0.5, (hs[1]+he[1])*0.5
        add_ellipse("Head | face", (cx,cy), (0.145,0.175), 0.09, skin, arm, "head", 48)
        add_ellipse("Head | hair", (cx,cy+0.105), (0.148,0.085), 0.115, ink, arm, "head", 40)
        add_ellipse("Face | left eye", (cx-0.047,cy+0.005), (0.009,0.017), 0.14, ink, arm, "head", 16)
        add_ellipse("Face | right eye", (cx+0.047,cy+0.005), (0.009,0.017), 0.14, ink, arm, "head", 16)

    # Connected-looking limb segments are aligned directly to Python FK endpoints.
    for side in ("left","right"):
        sh, ua, fa = (side+"_shoulder", side+"_upper_arm", side+"_forearm")
        for name, radius, mat in ((sh,0.075,skin_shadow),(ua,0.072,jacket_light),(fa,0.052,skin)):
            if name in bones:
                add_capsule("Arm | "+name, bones[name]["start"], bones[name]["end"],
                            radius, 0.045, mat, arm, name)
        if fa in bones:
            p = bones[fa]["end"]
            add_ellipse("Hand | "+side, p, (0.048,0.052), 0.075, skin, arm, fa, 24)

        thigh, shin = side+"_thigh", side+"_shin"
        if thigh in bones:
            add_capsule("Leg | "+thigh, bones[thigh]["start"], bones[thigh]["end"],
                        0.092, 0.015, pants, arm, thigh)
        if shin in bones:
            add_capsule("Leg | "+shin, bones[shin]["start"], bones[shin]["end"],
                        0.068, 0.012, jacket_light, arm, shin)
            ankle = bones[shin]["end"]
            sign = -1 if side == "left" else 1
            add_polygon("Boot | "+side, [
                (ankle[0]-0.055,ankle[1]+0.015),
                (ankle[0]+0.045,ankle[1]+0.015),
                (ankle[0]+0.105*sign,ankle[1]-0.055),
                (ankle[0]+0.09*sign,ankle[1]-0.085),
                (ankle[0]-0.055,ankle[1]-0.075)
            ], 0.065, boots, arm, shin, 0.008)

    # Small joint overlays sit on top of segment ends and are independently weighted.
    for side in ("left","right"):
        for joint_name, radius in ((side+"_upper_arm",0.065),(side+"_thigh",0.075)):
            if joint_name in bones:
                p=bones[joint_name]["start"]
                add_ellipse("Joint | "+joint_name, p, (radius,radius), 0.09,
                            skin_shadow if "arm" in joint_name else pants,
                            arm, joint_name, 24)


def key_animation(manifest, arm):
    for frame in manifest["frames"]:
        f=int(frame["frame"])
        root=arm.pose.bones.get("root")
        if root:
            root.location=(float(frame["root_offset"][0]),float(frame["root_offset"][1]),0)
            root.keyframe_insert(data_path="location",frame=f,group="root")
        for name,angle in frame["angles"].items():
            pb=arm.pose.bones.get(name)
            if pb:
                pb.rotation_mode="XYZ"
                pb.rotation_euler[2]=float(angle)
                pb.keyframe_insert(data_path="rotation_euler",frame=f,group=name)


def setup_scene(scene, fps):
    scene.render.resolution_x=900
    scene.render.resolution_y=900
    scene.render.resolution_percentage=100
    scene.render.fps=int(fps)
    scene.render.image_settings.file_format="PNG"
    scene.view_settings.view_transform="Standard"
    scene.world.color=(0.018,0.024,0.045)
    engines={i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine="BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    bpy.ops.object.camera_add(location=(0,0.40,5))
    camera=bpy.context.object
    camera.name="AML V3 | Camera"
    camera.data.type="ORTHO"
    camera.data.ortho_scale=2.35
    scene.camera=camera
    bpy.ops.object.light_add(type="AREA",location=(-2,2.5,4))
    light=bpy.context.object
    light.name="AML V3 | Softbox"
    light.data.energy=280
    light.data.shape="DISK"
    light.data.size=4
    light.rotation_euler=(math.radians(15),0,math.radians(-18))


def main():
    source, output=cli_paths()
    manifest=json.loads(source.read_text(encoding="utf-8"))
    if manifest.get("schema")!="ai-media-lab.character-animation.v1":
        raise ValueError("Unsupported animation manifest schema")
    if not manifest.get("skeleton") or not manifest.get("frames"):
        raise ValueError("Manifest is missing skeleton or frames")
    clear_scene()
    arm=setup_armature(manifest)
    build_art(manifest,arm)
    key_animation(manifest,arm)
    scene=bpy.context.scene
    scene.frame_start=int(manifest["frames"][0]["frame"])
    scene.frame_end=int(manifest["frames"][-1]["frame"])
    setup_scene(scene,manifest["fps"])
    scene.frame_set(scene.frame_start)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active=arm
    output.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print("CHARACTER ARTWORK PREVIEW V3 READY:",output)
    print("Frames:",scene.frame_end,"FPS:",scene.render.fps)
    print("Geometry: world-space silhouettes, armature weights, FK-aligned joints")


if __name__=="__main__":
    main()

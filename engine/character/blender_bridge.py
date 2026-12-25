"""Blender interchange manifest. This module does not launch Blender or render."""
from dataclasses import asdict


def rig_manifest(skeleton, pose, time_seconds):
    solved = __import__("engine.character.rig", fromlist=["solve_rig"]).solve_rig(skeleton, pose)
    return {
        "schema": "ai-media-lab.character-rig.v1",
        "time_seconds": float(time_seconds),
        "coordinate_system": "normalized_2d_x_right_y_up",
        "angle_unit": "radians",
        "bones": [
            {"name": bone.name, "parent": bone.parent, "length": bone.length,
             "rest_angle": bone.rest_angle,
             "start": list(solved[bone.name]["start"]),
             "end": list(solved[bone.name]["end"]),
             "angle": solved[bone.name]["angle"]}
            for bone in skeleton.topological_order()
        ],
    }

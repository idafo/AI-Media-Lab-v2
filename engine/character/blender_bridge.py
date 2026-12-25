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


def artwork_manifest(vertices, *, name="character_artwork"):
    """Serialize a weighted 2D artwork mesh for Blender-side import.

    This describes source vertices and normalized bone weights; triangulation,
    mesh construction, UVs and Grease Pencil conversion remain Blender-side.
    """
    if not name or not isinstance(name, str):
        raise ValueError("artwork name must be a non-empty string")
    serialized=[]
    for vertex in vertices:
        total=sum(float(w) for w in vertex.weights.values())
        if total <= 0:
            raise ValueError("vertex weights must have a positive sum")
        serialized.append({
            "position": [float(vertex.position[0]), float(vertex.position[1])],
            "weights": {bone: float(weight)/total for bone,weight in vertex.weights.items()},
        })
    return {
        "schema": "ai-media-lab.character-artwork.v1",
        "name": name,
        "coordinate_system": "normalized_2d_x_right_y_up",
        "vertices": serialized,
    }

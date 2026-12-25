"""2D forward-kinematics solver. Returns joint endpoints in normalized scene space."""
import math
from .pose import Pose
from .skeleton import Skeleton


def solve_rig(skeleton: Skeleton, pose: Pose):
    bones = skeleton.topological_order()
    result = {}
    root_x = skeleton.root_position[0] + pose.root_offset[0]
    root_y = skeleton.root_position[1] + pose.root_offset[1]
    for bone in bones:
        local = float(pose.angles.get(bone.name, 0.0)) + bone.rest_angle
        if not math.isfinite(local):
            raise ValueError(f"non-finite angle for {bone.name}")
        if bone.parent is None:
            start = (root_x, root_y)
            angle = local
        else:
            parent = result[bone.parent]
            start = parent["end"]
            angle = parent["angle"] + local
        end = (start[0] + bone.length * math.cos(angle),
               start[1] + bone.length * math.sin(angle))
        result[bone.name] = {"start": start, "end": end, "angle": angle}
    return result

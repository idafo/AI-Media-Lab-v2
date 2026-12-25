"""Limb-level IK/FK control layered over the deterministic 2D rig."""
import math
from dataclasses import dataclass
from .ik import solve_two_bone_ik
from .pose import Pose
from .rig import solve_rig


def _blend_angle(fk_angle, ik_angle, weight):
    """Interpolate along the shortest angular path."""
    delta = (ik_angle - fk_angle + math.pi) % (2.0 * math.pi) - math.pi
    return fk_angle + weight * delta


@dataclass(frozen=True)
class LimbControl:
    upper_bone: str
    lower_bone: str
    target: tuple[float, float]
    bend_direction: int = 1
    ik_weight: float = 1.0

    def __post_init__(self):
        if not self.upper_bone or not self.lower_bone:
            raise ValueError("limb bone names must be non-empty")
        if len(self.target) != 2 or not all(math.isfinite(float(v)) for v in self.target):
            raise ValueError("limb target must contain two finite values")
        if self.bend_direction not in (-1, 1):
            raise ValueError("bend_direction must be -1 or 1")
        if not math.isfinite(float(self.ik_weight)) or not 0.0 <= self.ik_weight <= 1.0:
            raise ValueError("ik_weight must be between 0 and 1")


def apply_limb_control(skeleton, pose: Pose, control: LimbControl):
    """Return a new pose with one direct-child 2-bone limb controlled by IK/FK.

    ik_weight=0 preserves the supplied FK pose; ik_weight=1 solves the target.
    The original pose and skeleton are never mutated.
    """
    by_name = {bone.name: bone for bone in skeleton.bones}
    if control.upper_bone not in by_name or control.lower_bone not in by_name:
        raise ValueError("limb references an unknown bone")
    upper = by_name[control.upper_bone]
    lower = by_name[control.lower_bone]
    if lower.parent != upper.name:
        raise ValueError("lower_bone must be a direct child of upper_bone")
    if upper.length <= 0 or lower.length <= 0:
        raise ValueError("IK limb bones must have positive lengths")

    fk_world = solve_rig(skeleton, pose)
    upper_root = fk_world[upper.name]["start"]
    parent_world_angle = 0.0 if upper.parent is None else fk_world[upper.parent]["angle"]
    solution = solve_two_bone_ik(
        upper_root, control.target, upper.length, lower.length,
        control.bend_direction,
    )

    ik_upper_local = solution["shoulder_angle"] - parent_world_angle - upper.rest_angle
    ik_lower_local = solution["elbow_local_angle"] - lower.rest_angle
    fk_upper_local = float(pose.angles.get(upper.name, 0.0))
    fk_lower_local = float(pose.angles.get(lower.name, 0.0))
    w = float(control.ik_weight)

    angles = dict(pose.angles)
    angles[upper.name] = _blend_angle(fk_upper_local, ik_upper_local, w)
    angles[lower.name] = _blend_angle(fk_lower_local, ik_lower_local, w)
    result_pose = Pose(angles=angles, root_offset=pose.root_offset)
    return {
        "pose": result_pose,
        "ik": solution,
        "ik_weight": w,
        "target_error": math.dist(solution["end"], control.target),
    }

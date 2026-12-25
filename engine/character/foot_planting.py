"""Two-leg foot planting and coordination for a 2D character rig."""
from dataclasses import dataclass
import math
from .controller import LimbControl, apply_limb_control
from .pose import Pose
from .rig import solve_rig


@dataclass(frozen=True)
class LegChain:
    upper_bone: str
    lower_bone: str
    bend_direction: int = 1

    def __post_init__(self):
        if not self.upper_bone or not self.lower_bone:
            raise ValueError("leg bone names must be non-empty")
        if self.upper_bone == self.lower_bone:
            raise ValueError("leg bones must be different")
        if self.bend_direction not in (-1, 1):
            raise ValueError("bend_direction must be -1 or 1")


@dataclass(frozen=True)
class FootPlant:
    left: LegChain
    right: LegChain
    left_target: tuple[float, float]
    right_target: tuple[float, float]
    left_weight: float = 1.0
    right_weight: float = 1.0

    def __post_init__(self):
        for target in (self.left_target, self.right_target):
            if len(target) != 2 or not all(math.isfinite(float(v)) for v in target):
                raise ValueError("foot targets must be finite 2D points")
        for weight in (self.left_weight, self.right_weight):
            if not math.isfinite(float(weight)) or not 0 <= weight <= 1:
                raise ValueError("plant weights must be between 0 and 1")


def apply_foot_planting(skeleton, pose: Pose, planting: FootPlant):
    """Solve both planted feet against fixed scene-space targets.

    The legs are solved sequentially against the updated pose. Each leg uses
    the existing analytic IK/FK controller. This pins ankle/end-joint targets;
    foot orientation and contact-roll are separate future features.
    """
    current = pose
    results = {}
    for side, chain, target, weight in (
        ("left", planting.left, planting.left_target, planting.left_weight),
        ("right", planting.right, planting.right_target, planting.right_weight),
    ):
        result = apply_limb_control(
            skeleton, current,
            LimbControl(chain.upper_bone, chain.lower_bone, target,
                         chain.bend_direction, weight),
        )
        current = result["pose"]
        results[side] = result

    rig = solve_rig(skeleton, current)
    return {
        "pose": current,
        "rig": rig,
        "left_error": math.dist(rig[planting.left.lower_bone]["end"], planting.left_target),
        "right_error": math.dist(rig[planting.right.lower_bone]["end"], planting.right_target),
        "left_planted": planting.left_weight >= 1.0 - 1e-8 and
                        math.dist(rig[planting.left.lower_bone]["end"], planting.left_target) <= 1e-6,
        "right_planted": planting.right_weight >= 1.0 - 1e-8 and
                         math.dist(rig[planting.right.lower_bone]["end"], planting.right_target) <= 1e-6,
        "limb_results": results,
    }

"""Deterministic 2D center-of-mass and support-balance helpers.

This is a kinematic balance aid, not a physical simulator. It reports whether
the weighted body center projects inside the support interval and can apply a
bounded horizontal root correction without mutating the input pose.
"""
import math
from dataclasses import dataclass
from .pose import Pose
from .rig import solve_rig


@dataclass(frozen=True)
class BodyBalance:
    mass_by_bone: dict[str, float]
    support_bones: tuple[str, ...]
    max_root_shift: float = 0.1
    tolerance: float = 1e-6

    def __post_init__(self):
        if not self.mass_by_bone:
            raise ValueError("at least one mass-bearing bone is required")
        if any(not isinstance(name, str) or not name for name in self.mass_by_bone):
            raise ValueError("mass bone names must be non-empty strings")
        if any(not math.isfinite(float(mass)) or float(mass) <= 0
               for mass in self.mass_by_bone.values()):
            raise ValueError("bone masses must be positive and finite")
        if not self.support_bones or any(not isinstance(name, str) or not name
                                         for name in self.support_bones):
            raise ValueError("at least one support bone is required")
        if len(set(self.support_bones)) != len(self.support_bones):
            raise ValueError("support bones must be unique")
        if not math.isfinite(float(self.max_root_shift)) or self.max_root_shift < 0:
            raise ValueError("max_root_shift must be non-negative and finite")
        if not math.isfinite(float(self.tolerance)) or self.tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite")


def evaluate_body_balance(skeleton, pose: Pose, settings: BodyBalance,
                          apply_correction: bool = True):
    """Evaluate weighted COM against the horizontal support interval.

    Each mass is placed at its bone midpoint. Each support point is the end of
    its named bone. If requested, the root is shifted horizontally by at most
    max_root_shift toward the nearest support boundary.
    """
    rig = solve_rig(skeleton, pose)
    known = set(rig)
    missing_mass = set(settings.mass_by_bone) - known
    missing_support = set(settings.support_bones) - known
    if missing_mass or missing_support:
        missing = sorted(missing_mass | missing_support)
        raise ValueError(f"balance settings reference unknown bones: {missing}")

    total_mass = sum(float(m) for m in settings.mass_by_bone.values())
    com_x = sum(
        float(mass) * (rig[name]["start"][0] + rig[name]["end"][0]) * 0.5
        for name, mass in settings.mass_by_bone.items()
    ) / total_mass
    com_y = sum(
        float(mass) * (rig[name]["start"][1] + rig[name]["end"][1]) * 0.5
        for name, mass in settings.mass_by_bone.items()
    ) / total_mass

    support_x = [rig[name]["end"][0] for name in settings.support_bones]
    support_min, support_max = min(support_x), max(support_x)
    if com_x < support_min:
        desired_shift = support_min - com_x
    elif com_x > support_max:
        desired_shift = support_max - com_x
    else:
        desired_shift = 0.0

    correction = 0.0
    if apply_correction:
        correction = max(-settings.max_root_shift,
                         min(settings.max_root_shift, desired_shift))
    corrected_pose = Pose(
        angles=dict(pose.angles),
        root_offset=(pose.root_offset[0] + correction, pose.root_offset[1]),
    )
    corrected_rig = solve_rig(skeleton, corrected_pose)
    corrected_com_x = com_x + correction
    residual = (support_min - corrected_com_x if corrected_com_x < support_min
                else corrected_com_x - support_max if corrected_com_x > support_max
                else 0.0)

    return {
        "pose": corrected_pose,
        "center_of_mass": (com_x, com_y),
        "corrected_center_of_mass": (corrected_com_x, com_y),
        "support_interval": (support_min, support_max),
        "desired_root_shift": desired_shift,
        "applied_root_shift": correction,
        "balanced": abs(residual) <= settings.tolerance,
        "balance_error": residual,
        "rig": corrected_rig,
    }

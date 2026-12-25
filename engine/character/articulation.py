"""Coordinated pelvis, spine, torso and shoulder articulation helpers."""
import math
from dataclasses import dataclass
from .pose import Pose


@dataclass(frozen=True)
class BodyChannels:
    pelvis: str
    spine: tuple[str, ...]
    chest: str
    left_shoulder: str | None = None
    right_shoulder: str | None = None

    def __post_init__(self):
        if not self.pelvis or not self.chest or not self.spine:
            raise ValueError("pelvis, chest and at least one spine bone are required")
        names = [self.pelvis, *self.spine, self.chest]
        names += [n for n in (self.left_shoulder, self.right_shoulder) if n]
        if len(names) != len(set(names)):
            raise ValueError("body channel bone names must be unique")


def apply_body_articulation(pose: Pose, channels: BodyChannels, *,
                            pelvis_rotation=0.0, torso_rotation=0.0,
                            shoulder_counter_rotation=0.0,
                            weight_shift=0.0, max_weight_shift=0.12):
    """Create a coordinated pose using additive local angular offsets."""
    values = (pelvis_rotation, torso_rotation, shoulder_counter_rotation,
              weight_shift, max_weight_shift)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("articulation inputs must be finite")
    if max_weight_shift < 0:
        raise ValueError("max_weight_shift must be non-negative")

    angles = dict(pose.angles)
    angles[channels.pelvis] = angles.get(channels.pelvis, 0.0) + pelvis_rotation
    spine_share = torso_rotation / (len(channels.spine) + 1)
    for name in channels.spine:
        angles[name] = angles.get(name, 0.0) + spine_share
    angles[channels.chest] = angles.get(channels.chest, 0.0) + spine_share
    for name in (channels.left_shoulder, channels.right_shoulder):
        if name is not None:
            angles[name] = angles.get(name, 0.0) + shoulder_counter_rotation

    shift = max(-max_weight_shift, min(max_weight_shift, float(weight_shift)))
    return Pose(angles=angles,
                root_offset=(pose.root_offset[0] + shift, pose.root_offset[1]))

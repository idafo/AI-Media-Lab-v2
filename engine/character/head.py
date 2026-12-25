"""Head stabilization against torso rotation."""
import math
from .pose import Pose


def stabilize_head(pose: Pose, head_bone: str, torso_rotation: float, *,
                   compensation=1.0, max_compensation=0.65):
    if not head_bone or not all(math.isfinite(float(v)) for v in (torso_rotation,compensation,max_compensation)):
        raise ValueError("invalid head stabilization inputs")
    if max_compensation<0 or not 0<=compensation<=1:
        raise ValueError("compensation must be 0..1 and max_compensation non-negative")
    offset=max(-max_compensation,min(max_compensation,-float(torso_rotation)*compensation))
    angles=dict(pose.angles)
    angles[head_bone]=angles.get(head_bone,0.0)+offset
    return Pose(angles=angles,root_offset=pose.root_offset)

"""High-level deterministic character motion coordination helpers."""
from .gait import GaitConfig, evaluate_gait
from .weight_transfer import evaluate_weight_transfer
from .head import stabilize_head
from .inertia import smooth_angles


def evaluate_locomotion(time_seconds, gait_config=GaitConfig(), *, origin=(0.0,0.0),
                        head_pose=None, head_bone=None, torso_rotation=0.0,
                        previous_angles=None, delta_time=0.0, inertia_response=12.0):
    gait=evaluate_gait(time_seconds,gait_config,origin=origin)
    weights=evaluate_weight_transfer(time_seconds,gait_config.cycle_duration)
    pose=head_pose
    if pose is not None and head_bone:
        pose=stabilize_head(pose,head_bone,torso_rotation)
    angles={} if pose is None else dict(pose.angles)
    smoothed=smooth_angles(previous_angles or {},angles,delta_time,inertia_response)
    if pose is not None:
        from .pose import Pose
        pose=Pose(angles=smoothed,root_offset=pose.root_offset)
    return {"gait":gait,"weight_transfer":weights,"pose":pose,"angles":smoothed}

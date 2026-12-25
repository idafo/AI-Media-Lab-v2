"""Character animation primitives for the hybrid Python Rig + Blender workflow."""
from .skeleton import Bone, Skeleton
from .pose import Pose
from .motion import MotionClip, evaluate_pose
from .rig import solve_rig

__all__ = ["Bone", "Skeleton", "Pose", "MotionClip", "evaluate_pose", "solve_rig"]

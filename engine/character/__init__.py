"""Character animation primitives for the hybrid Python Rig + Blender workflow."""
from .skeleton import Bone, Skeleton
from .pose import Pose
from .motion import MotionClip, evaluate_pose
from .rig import solve_rig
from .controller import LimbControl, apply_limb_control
from .body_mechanics import BodyBalance, evaluate_body_balance
from .articulation import BodyChannels, apply_body_articulation
from .foot_planting import LegChain, FootPlant, apply_foot_planting

__all__ = ["Bone", "Skeleton", "Pose", "MotionClip", "evaluate_pose", "solve_rig", "LimbControl", "apply_limb_control", "BodyBalance", "evaluate_body_balance", "BodyChannels", "apply_body_articulation", "LegChain", "FootPlant", "apply_foot_planting"]

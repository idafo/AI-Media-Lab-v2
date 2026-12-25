"""Character animation primitives for the hybrid Python Rig + Blender workflow."""
from .skeleton import Bone, Skeleton
from .pose import Pose
from .motion import MotionClip, evaluate_pose
from .rig import solve_rig
from .controller import LimbControl, apply_limb_control
from .body_mechanics import BodyBalance, evaluate_body_balance
from .articulation import BodyChannels, apply_body_articulation
from .foot_planting import LegChain, FootPlant, apply_foot_planting
from .gait import GaitConfig, evaluate_gait
from .weight_transfer import evaluate_weight_transfer
from .head import stabilize_head
from .inertia import smooth_channel, smooth_angles
from .coordinator import evaluate_locomotion
from .deformation import SkinVertex, deform_vertices
from .masks import validate_mask, combine_masks, apply_mask
from .contours import mask_contour
from .demo import build_demo_character, build_demo_animation
from .artwork import VectorShape, VectorPath, ArtworkLayer, CharacterArtwork\nfrom .svg_export import artwork_to_svg, export_character_svg

__all__ = [
    "Bone", "Skeleton", "Pose", "MotionClip", "evaluate_pose", "solve_rig",
    "LimbControl", "apply_limb_control", "BodyBalance", "evaluate_body_balance",
    "BodyChannels", "apply_body_articulation", "LegChain", "FootPlant",
    "apply_foot_planting", "GaitConfig", "evaluate_gait",
    "evaluate_weight_transfer", "stabilize_head", "smooth_channel",
    "smooth_angles", "evaluate_locomotion", "SkinVertex", "deform_vertices",
    "validate_mask", "combine_masks", "apply_mask", "mask_contour",
    "build_demo_character", "build_demo_animation", "VectorShape",
    "ArtworkLayer", "CharacterArtwork", "VectorPath",\n    "artwork_to_svg", "export_character_svg",
]

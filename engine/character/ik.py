"""Deterministic analytic 2-bone inverse kinematics in normalized 2D space."""
import math


def solve_two_bone_ik(root, target, upper_length, lower_length, bend_direction=1):
    """Solve a two-segment limb.

    Returns joint positions and local angles. Positive angles are CCW; y points up.
    Unreachable targets are clamped to the nearest reachable distance.
    """
    if len(root) != 2 or len(target) != 2:
        raise ValueError("root and target must be 2D points")
    values = (*root, *target, upper_length, lower_length)
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("IK inputs must be finite")
    if upper_length <= 0 or lower_length <= 0:
        raise ValueError("bone lengths must be positive")
    if bend_direction not in (-1, 1):
        raise ValueError("bend_direction must be -1 or 1")

    rx, ry = map(float, root)
    tx, ty = map(float, target)
    a, b = float(upper_length), float(lower_length)
    dx, dy = tx - rx, ty - ry
    distance = math.hypot(dx, dy)
    if distance < 1e-12:
        ux, uy = 1.0, 0.0
    else:
        ux, uy = dx / distance, dy / distance

    min_reach = abs(a - b) + 1e-9
    max_reach = a + b - 1e-9
    solved_distance = min(max(distance, min_reach), max_reach)
    cx, cy = rx + ux * solved_distance, ry + uy * solved_distance

    along = (solved_distance**2 + a*a - b*b) / (2.0 * solved_distance)
    height_sq = max(0.0, a*a - along*along)
    height = math.sqrt(height_sq) * bend_direction
    ex = rx + ux * along - uy * height
    ey = ry + uy * along + ux * height

    shoulder_angle = math.atan2(ey - ry, ex - rx)
    forearm_angle = math.atan2(cy - ey, cx - ex)
    return {
        "root": (rx, ry),
        "elbow": (ex, ey),
        "end": (cx, cy),
        "shoulder_angle": shoulder_angle,
        "elbow_local_angle": forearm_angle - shoulder_angle,
        "target_reached": abs(solved_distance - distance) <= 1e-8,
        "solved_distance": solved_distance,
    }

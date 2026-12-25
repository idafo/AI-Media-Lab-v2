"""Deterministic 2D linear blend skinning for character artwork vertices."""
import math
from dataclasses import dataclass
from .rig import solve_rig


@dataclass(frozen=True)
class SkinVertex:
    position: tuple[float, float]
    weights: dict[str, float]

    def __post_init__(self):
        if len(self.position) != 2 or not all(math.isfinite(float(v)) for v in self.position):
            raise ValueError("vertex position must be a finite 2D point")
        if not self.weights or any(not name for name in self.weights):
            raise ValueError("vertex needs named bone weights")
        if any(not math.isfinite(float(w)) or float(w) < 0 for w in self.weights.values()):
            raise ValueError("skin weights must be finite and non-negative")
        if sum(float(w) for w in self.weights.values()) <= 0:
            raise ValueError("skin weights must have a positive sum")


def deform_vertices(skeleton, pose, vertices):
    """Skin vertices by blending each bone's bind-to-current rigid transform.

    Bind positions are interpreted in the skeleton's rest pose. Bone transforms
    are 2D rigid transforms around each bone's start joint. Weight sums are
    normalized per vertex; the input geometry is never mutated.
    """
    current = solve_rig(skeleton, pose)
    rest = solve_rig(skeleton, type(pose)(angles={}, root_offset=(0.0, 0.0)))
    known = set(current)
    output = []
    for vertex in vertices:
        if set(vertex.weights) - known:
            raise ValueError("vertex references unknown bone")
        total = sum(float(w) for w in vertex.weights.values())
        x, y = map(float, vertex.position)
        px = py = 0.0
        for name, raw_weight in vertex.weights.items():
            weight = float(raw_weight) / total
            bind = rest[name]
            now = current[name]
            dx, dy = x - bind["start"][0], y - bind["start"][1]
            angle = now["angle"] - bind["angle"]
            c, s = math.cos(angle), math.sin(angle)
            tx = now["start"][0] + dx*c - dy*s
            ty = now["start"][1] + dx*s + dy*c
            px += tx * weight
            py += ty * weight
        output.append((px, py))
    return tuple(output)

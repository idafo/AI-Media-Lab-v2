"""Validated 2D skeleton definitions. Coordinates are normalized scene units."""
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Bone:
    name: str
    parent: str | None
    length: float
    rest_angle: float = 0.0

    def __post_init__(self):
        if not self.name or self.name.strip() != self.name:
            raise ValueError("bone name must be a non-empty trimmed string")
        if self.parent == self.name:
            raise ValueError("bone cannot parent itself")
        if not isinstance(self.length, (int, float)) or self.length < 0:
            raise ValueError("bone length must be a non-negative number")


@dataclass(frozen=True)
class Skeleton:
    bones: tuple[Bone, ...]
    root_position: tuple[float, float] = (0.0, 0.0)

    def __init__(self, bones: Iterable[Bone], root_position=(0.0, 0.0)):
        bones = tuple(bones)
        names = [b.name for b in bones]
        if len(names) != len(set(names)):
            raise ValueError("bone names must be unique")
        known = set(names)
        for bone in bones:
            if bone.parent is not None and bone.parent not in known:
                raise ValueError(f"unknown parent for {bone.name}: {bone.parent}")
        if len(root_position) != 2:
            raise ValueError("root_position must contain x and y")
        object.__setattr__(self, "bones", bones)
        object.__setattr__(self, "root_position", tuple(float(v) for v in root_position))
        self.topological_order()

    def topological_order(self):
        remaining = {b.name: b for b in self.bones}
        ordered = []
        while remaining:
            ready = [b for b in remaining.values() if b.parent is None or any(x.name == b.parent for x in ordered)]
            if not ready:
                raise ValueError("skeleton contains a parent cycle")
            for bone in ready:
                ordered.append(bone)
                del remaining[bone.name]
        roots = [b for b in self.bones if b.parent is None]
        if len(roots) != 1:
            raise ValueError("skeleton must have exactly one root bone")
        return tuple(ordered)

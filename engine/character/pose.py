"""Serializable local-space pose values in radians and normalized scene units."""
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class Pose:
    angles: dict[str, float] = field(default_factory=dict)
    root_offset: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self):
        if len(self.root_offset) != 2 or not all(math.isfinite(float(v)) for v in self.root_offset):
            raise ValueError("root_offset must contain two finite values")
        if not all(isinstance(k, str) and math.isfinite(float(v)) for k, v in self.angles.items()):
            raise ValueError("pose angles must be finite")

"""Serializable 2D character artwork schema for layered anime-style assets.

This module defines an interchange format, not an automatic drawing model.
Geometry is authored in normalized character-local coordinates (x right, y up).
"""
from dataclasses import dataclass, asdict
import math
from typing import Iterable
import re


_ALLOWED_ROLES = {
    "silhouette", "skin", "hair_back", "clothing", "face", "hair_front",
    "lineart", "highlight", "shadow", "fx"
}
_ALLOWED_BLEND_MODES = {"normal", "multiply", "screen", "add"}


@dataclass(frozen=True)
class VectorShape:
    """A closed fill or open stroke path in character-local coordinates."""
    shape_id: str
    points: tuple[tuple[float, float], ...]
    closed: bool = True
    fill: str | None = None
    stroke: str | None = None
    stroke_width: float = 0.0
    bone_weights: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if not self.shape_id or self.shape_id.strip() != self.shape_id:
            raise ValueError("shape_id must be a non-empty trimmed string")
        if len(self.points) < (3 if self.closed else 2):
            raise ValueError("closed shapes need 3 points; open paths need 2")
        for point in self.points:
            if len(point) != 2 or not all(math.isfinite(float(v)) for v in point):
                raise ValueError("shape points must be finite 2D coordinates")
        if self.fill is None and self.stroke is None:
            raise ValueError("shape must define a fill or stroke")
        if not math.isfinite(float(self.stroke_width)) or self.stroke_width < 0:
            raise ValueError("stroke_width must be finite and non-negative")
        if self.stroke is None and self.stroke_width != 0:
            raise ValueError("stroke_width requires a stroke color")
        names = [name for name, _ in self.bone_weights]
        if len(names) != len(set(names)):
            raise ValueError("bone weight names must be unique")
        if any(not name or not math.isfinite(float(weight)) or weight < 0
               for name, weight in self.bone_weights):
            raise ValueError("bone weights must have names and finite non-negative values")
        if self.bone_weights and sum(w for _, w in self.bone_weights) <= 0:
            raise ValueError("bone weights must have a positive sum")


@dataclass(frozen=True)
class VectorPath:
    """Editable SVG path data in the same normalized y-up canvas as VectorShape."""
    shape_id: str
    path_data: str
    fill: str | None = None
    stroke: str | None = None
    stroke_width: float = 0.0
    bone_weights: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        if not self.shape_id or self.shape_id.strip() != self.shape_id:
            raise ValueError("shape_id must be a non-empty trimmed string")
        if not isinstance(self.path_data, str) or not self.path_data.strip():
            raise ValueError("path_data must be a non-empty SVG path")
        if not re.fullmatch(r"[MmLlHhVvCcSsQqTtAaZz0-9eE+.,\\s-]+", self.path_data):
            raise ValueError("path_data contains unsupported SVG path syntax")
        if not re.match(r"\\s*[Mm]", self.path_data):
            raise ValueError("SVG path must begin with a move command")
        if self.fill is None and self.stroke is None:
            raise ValueError("path must define a fill or stroke")
        if not math.isfinite(float(self.stroke_width)) or self.stroke_width < 0:
            raise ValueError("stroke_width must be finite and non-negative")
        if self.stroke is None and self.stroke_width != 0:
            raise ValueError("stroke_width requires a stroke color")
        names = [name for name, _ in self.bone_weights]
        if len(names) != len(set(names)):
            raise ValueError("bone weight names must be unique")
        if any(not name or not math.isfinite(float(weight)) or weight < 0
               for name, weight in self.bone_weights):
            raise ValueError("bone weights must have names and finite non-negative values")
        if self.bone_weights and sum(w for _, w in self.bone_weights) <= 0:
            raise ValueError("bone weights must have a positive sum")


@dataclass(frozen=True)
class ArtworkLayer:
    """A compositing layer; order in CharacterArtwork.layers is back-to-front."""
    name: str
    role: str
    shapes: tuple[VectorShape, ...]
    opacity: float = 1.0
    visible: bool = True
    blend_mode: str = "normal"

    def __post_init__(self):
        if not self.name or self.name.strip() != self.name:
            raise ValueError("layer name must be a non-empty trimmed string")
        if self.role not in _ALLOWED_ROLES:
            raise ValueError(f"unsupported layer role: {self.role}")
        if not math.isfinite(float(self.opacity)) or not 0 <= self.opacity <= 1:
            raise ValueError("layer opacity must be in [0, 1]")
        if self.blend_mode not in _ALLOWED_BLEND_MODES:
            raise ValueError("unsupported blend mode")
        ids = [shape.shape_id for shape in self.shapes]
        if len(ids) != len(set(ids)):
            raise ValueError("shape ids must be unique within a layer")


@dataclass(frozen=True)
class CharacterArtwork:
    """Versioned, JSON-compatible layered vector artwork for one character."""
    character_id: str
    layers: tuple[ArtworkLayer, ...]
    canvas: tuple[float, float] = (1.0, 1.0)
    schema: str = "ai-media-lab.character-artwork.v1"

    def __post_init__(self):
        if self.schema != "ai-media-lab.character-artwork.v1":
            raise ValueError("unsupported character artwork schema")
        if not self.character_id or self.character_id.strip() != self.character_id:
            raise ValueError("character_id must be a non-empty trimmed string")
        if len(self.canvas) != 2 or any(
            not math.isfinite(float(v)) or v <= 0 for v in self.canvas
        ):
            raise ValueError("canvas must contain positive finite width and height")
        if not self.layers:
            raise ValueError("artwork must contain at least one layer")
        names = [layer.name for layer in self.layers]
        if len(names) != len(set(names)):
            raise ValueError("layer names must be unique")

    def to_manifest(self):
        """Return plain dict/list/scalar values suitable for JSON serialization."""
        return asdict(self)

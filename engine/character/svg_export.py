"""SVG interchange for layered character artwork.

The SVG is an editable 2D master for Inkscape and Blender SVG import.
Coordinates in the artwork schema are y-up; SVG viewBox coordinates are y-down.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from .artwork import CharacterArtwork, VectorShape


def _fmt(value: float) -> str:
    return format(float(value), ".8g")


def _shape_svg(shape, width: float, height: float) -> str:
    fill = html.escape(shape.fill or "none", quote=True)
    stroke = html.escape(shape.stroke or "none", quote=True)
    sw = _fmt(shape.stroke_width * min(width, height))
    metadata = ""
    if shape.bone_weights:
        metadata = ' data-bone-weights="' + html.escape(
            json.dumps(dict(shape.bone_weights), separators=(",", ":")), quote=True
        ) + '"'
    if isinstance(shape, VectorShape):
        coords = " ".join(
            f"{_fmt(x * width)},{_fmt(y * height)}"
            for x, y in shape.points
        )
        tag = "polygon" if shape.closed else "polyline"
        return (
            f'<{tag} id="{html.escape(shape.shape_id, quote=True)}" points="{coords}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linejoin="round" stroke-linecap="round"{metadata}/>'
        )
    # VectorPath is imported lazily to keep the serializer usable with older manifests.
    from .artwork import VectorPath
    if isinstance(shape, VectorPath):
        # Apply y-up -> y-down conversion through a group transform. This keeps
        # authored path commands unchanged and makes SVG curves remain editable.
        return (
            f'<path id="{html.escape(shape.shape_id, quote=True)}" '
            f'd="{html.escape(shape.path_data, quote=True)}" transform="scale({_fmt(width)} {_fmt(height)})" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{_fmt(shape.stroke_width)}" '
            f'stroke-linejoin="round" stroke-linecap="round"{metadata}/>'
        )
    raise TypeError(f"unsupported artwork shape: {type(shape).__name__}")


def artwork_to_svg(artwork: CharacterArtwork) -> str:
    """Serialize a CharacterArtwork as a self-contained, editable SVG document."""
    width, height = (float(v) for v in artwork.canvas)
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f''
        f'width="{_fmt(width)}" height="{_fmt(height)}" '
        f'viewBox="0 0 {_fmt(width)} {_fmt(height)}">',
        f'<title>{html.escape(artwork.character_id)} character artwork</title>',
        # Character coordinates use y-up. Flip the complete scene once.
        f'<g id="character-artwork" transform="translate(0 {_fmt(height)}) scale(1 -1)">',
    ]
    for layer in artwork.layers:
        style = f"mix-blend-mode:{layer.blend_mode}"
        visibility = "visible" if layer.visible else "hidden"
        parts.append(
            f'<g id="{html.escape(layer.name, quote=True)}" '
            f'data-role="{html.escape(layer.role, quote=True)}" '
            f'opacity="{_fmt(layer.opacity)}" visibility="{visibility}" '
            f'style="{style}">'
        )
        for shape in layer.shapes:
            parts.append(_shape_svg(shape, width, height))
        parts.append("</g>")
    parts.extend(["</g>", "</svg>"])
    return "\n".join(parts) + "\n"


def export_character_svg(artwork: CharacterArtwork, destination: str | Path) -> Path:
    """Write editable SVG and return the resolved output path."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(artwork_to_svg(artwork), encoding="utf-8")
    return target

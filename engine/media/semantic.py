"""Zero-shot visual scene classification with CLIP.

Scores are relative similarities between sampled frames and authored prompts.
They are candidate labels, not calibrated probabilities or action recognition.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence
import numpy as np


CATEGORY_PROMPTS = {
    "character_closeup": [
        "anime close-up shot of a character's face",
        "anime portrait shot focused on one character",
        "anime character head and shoulders close-up",
    ],
    "combat": [
        "anime fight scene with two characters fighting",
        "anime battle between opponents",
        "anime action scene with characters clashing",
    ],
    "attack": [
        "anime character actively punching or kicking an opponent",
        "anime character swinging a weapon to attack",
        "anime attack in the moment of impact",
    ],
    "environment": [
        "anime establishing shot of a landscape or environment",
        "anime background scenery with no main character",
        "wide cinematic shot of a location",
    ],
    "monster": [
        "anime monster or demon shown as the main subject",
        "anime creature or giant beast",
        "anime supernatural enemy close-up",
    ],
    "special_effects": [
        "anime energy blast, magical effect, explosion or glowing particles",
        "anime elemental visual effects filling the frame",
        "anime lightning, fire, aura or impact effect",
    ],
    "cinematic_transition": [
        "anime abstract transition frame with motion blur or light streaks",
        "anime dramatic flash frame or speed line transition",
        "anime blurred transition between shots",
    ],
}


@dataclass(frozen=True)
class SemanticAnalysis:
    model: str
    sample_times: tuple[float, ...]
    categories: tuple[str, ...]
    scores: tuple[tuple[float, ...], ...]
    top_labels: tuple[str, ...]
    top_scores: tuple[float, ...]

    def to_dict(self):
        return asdict(self)


def rank_categories(scores: np.ndarray, categories: Sequence[str]):
    """Return top label and score per row; scores remain relative, uncalibrated."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(categories) or values.shape[0] == 0:
        raise ValueError("scores must be a non-empty 2D matrix matching categories")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores contain non-finite values")
    indices = np.argmax(values, axis=1)
    return (
        tuple(str(categories[i]) for i in indices),
        tuple(float(values[row, idx]) for row, idx in enumerate(indices)),
    )


def classify_frame_embeddings(image_embeddings, text_embeddings, categories, model_name):
    """Classify normalized image embeddings against normalized category embeddings."""
    images = np.asarray(image_embeddings, dtype=np.float64)
    texts = np.asarray(text_embeddings, dtype=np.float64)
    if images.ndim != 2 or texts.ndim != 2 or images.shape[1] != texts.shape[1]:
        raise ValueError("image and text embeddings must be compatible 2D arrays")
    if texts.shape[0] != len(categories) or images.shape[0] == 0:
        raise ValueError("embedding rows must match categories and contain images")
    image_norm = np.linalg.norm(images, axis=1, keepdims=True)
    text_norm = np.linalg.norm(texts, axis=1, keepdims=True)
    if np.any(image_norm == 0) or np.any(text_norm == 0):
        raise ValueError("embeddings must be non-zero")
    similarities = (images / image_norm) @ (texts / text_norm).T
    labels, top_scores = rank_categories(similarities, categories)
    return SemanticAnalysis(
        model=str(model_name),
        sample_times=(),
        categories=tuple(categories),
        scores=tuple(tuple(float(v) for v in row) for row in similarities),
        top_labels=labels,
        top_scores=top_scores,
    )

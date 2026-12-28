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
        "anime illustration focused on a character's expression",
    ],
    "combat": [
        "anime fight scene with two characters fighting",
        "anime battle between opponents",
        "anime action scene with characters clashing",
        "anime scene showing opponents exchanging blows",
    ],
    "attack": [
        "anime character actively punching or kicking an opponent",
        "anime character swinging a weapon to attack",
        "anime attack in the moment of impact",
        "anime fighter striking an enemy during battle",
    ],
    "environment": [
        "anime establishing shot of a landscape or environment",
        "anime background scenery with no main character",
        "wide cinematic shot of a location",
        "anime establishing view of the surrounding scenery",
    ],
    "monster": [
        "anime illustration of a giant monster or demon",
        "anime scene showing a huge supernatural creature",
        "anime creature with a detailed body filling much of the frame",
        "anime monster emerging from darkness",
    ],
    "vehicle_or_mechanical_subject": [
        "anime scene focused on a train or locomotive",
        "anime illustration of a moving vehicle seen from outside",
        "anime mechanical machine or vehicle shown as the main subject",
        "anime fantasy vehicle with glowing windows moving through a scene",
    ],
    "special_effects": [
        "anime energy blast, magical effect, explosion or glowing particles",
        "anime elemental visual effects filling the frame",
        "anime lightning, fire, aura or impact effect",
        "anime glowing energy effects surrounding a subject",
    ],
    "cinematic_transition": [
        "anime abstract transition frame with motion blur or light streaks",
        "anime dramatic flash frame or speed line transition",
        "anime blurred transition between shots",
        "anime frame dominated by abstract motion streaks",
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


def aggregate_prompt_scores(prompt_scores: np.ndarray, category_count: int, prompts_per_category: int):
    """Aggregate per-prompt cosine scores using the mean of each class's top two prompts."""
    values = np.asarray(prompt_scores, dtype=np.float64)
    if values.ndim != 2 or category_count < 1 or prompts_per_category < 2:
        raise ValueError("expected a 2D score matrix and at least two prompts per category")
    if values.shape[1] != category_count * prompts_per_category:
        raise ValueError("prompt score columns do not match category/prompt dimensions")
    if not np.all(np.isfinite(values)):
        raise ValueError("prompt scores contain non-finite values")
    grouped = values.reshape(values.shape[0], category_count, prompts_per_category)
    top_two = np.sort(grouped, axis=2)[:, :, -2:]
    return np.mean(top_two, axis=2)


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

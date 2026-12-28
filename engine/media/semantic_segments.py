"""Temporal grouping for frame-level CLIP semantic scores.

This creates candidate visual segments, not verified action labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class SemanticSegment:
    start_time: float
    end_time: float
    label: str
    mean_score: float
    frame_count: int
    is_short: bool
    alternatives: tuple[tuple[str, float], ...]

    def to_dict(self):
        return asdict(self)


def _smooth_scores(scores: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return scores.copy()
    result = np.empty_like(scores, dtype=np.float64)
    for i in range(len(scores)):
        result[i] = scores[max(0, i-radius):min(len(scores), i+radius+1)].mean(axis=0)
    return result


def group_semantic_segments(sample_times, categories, scores, radius: int = 1,
                            min_frames: int = 2, bridge_gaps: int = 1):
    """Smooth scores and group labels; retain short intervals with is_short=True."""
    times = np.asarray(sample_times, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    labels = tuple(str(x) for x in categories)
    if times.ndim != 1 or len(times) == 0:
        raise ValueError("sample_times must be a non-empty 1D array")
    if values.ndim != 2 or values.shape != (len(times), len(labels)) or not labels:
        raise ValueError("scores shape must be (number of times, number of categories)")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
        raise ValueError("times and scores must be finite")
    if np.any(np.diff(times) <= 0):
        raise ValueError("sample_times must be strictly increasing")
    if radius < 0 or min_frames < 1 or bridge_gaps < 0:
        raise ValueError("radius/bridge_gaps must be non-negative and min_frames positive")

    smoothed = _smooth_scores(values, radius)
    winners = np.argmax(smoothed, axis=1)

    # Bridge only short single-category interruptions when the surrounding
    # labels agree. This avoids turning isolated noisy frames into new scenes.
    if bridge_gaps:
        i = 0
        while i < len(winners):
            j = i + 1
            while j < len(winners) and winners[j] == winners[i]:
                j += 1
            if j < len(winners):
                k = j + 1
                while k < len(winners) and winners[k] != winners[i] and k - j <= bridge_gaps:
                    k += 1
                if k < len(winners) and winners[k] == winners[i] and k - j <= bridge_gaps:
                    winners[j:k] = winners[i]
                    i = k
                    continue
            i = j

    boundaries = [0]
    for i in range(1, len(winners)):
        if winners[i] != winners[i-1]:
            boundaries.append(i)
    boundaries.append(len(winners))

    # Keep run boundaries, but absorb a short interior flicker into the
    # following run when both neighbours have the same category. This retains
    # a leading short segment as its own candidate while preventing a noisy
    # one-frame label from creating a third segment.
    runs = [
        [start, stop, int(winners[start])]
        for start, stop in zip(boundaries[:-1], boundaries[1:])
    ]
    if min_frames > 1:
        i = 1
        while i < len(runs) - 1:
            if (runs[i][1] - runs[i][0] < min_frames
                    and runs[i - 1][2] == runs[i + 1][2]):
                runs[i + 1][0] = runs[i][0]
                runs.pop(i)
            else:
                i += 1

    segments = []
    for start, stop, category_idx in runs:
        # Preserve every interval. min_frames marks short candidates instead
        # of dropping them: brief impacts and flashes may be valuable edit points.
        category_idx = int(category_idx)
        segment_scores = smoothed[start:stop]
        mean_score = float(segment_scores[:, category_idx].mean())
        other_means = segment_scores.mean(axis=0)
        order = np.argsort(other_means)[::-1]
        alternatives = tuple(
            (labels[int(idx)], float(other_means[idx]))
            for idx in order if int(idx) != category_idx
        )[:2]
        # End time is the last sampled frame's time; downstream code can
        # extend by one sampling interval when creating edit ranges.
        segments.append(SemanticSegment(
            start_time=float(times[start]),
            end_time=float(times[stop-1]),
            label=labels[category_idx],
            mean_score=mean_score,
            frame_count=stop-start,
            is_short=(stop-start) < min_frames,
            alternatives=alternatives,
        ))
    return tuple(segments)

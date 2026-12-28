"""Deterministic, PTS-aware edit timeline data structures.

Source time is integer presentation timestamps plus a rational time base.
Timeline time is integer output frames. No decoder or subprocess is launched.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any
import json
import math


@dataclass(frozen=True)
class MediaAsset:
    asset_id: str
    path: str
    sha256: str
    duration_pts: int
    time_base_num: int
    time_base_den: int
    fps_num: int
    fps_den: int = 1
    video_stream_index: int = 0
    audio_stream_index: int | None = None

    def __post_init__(self) -> None:
        if not self.asset_id or not self.path:
            raise ValueError("asset_id and path are required")
        if self.duration_pts <= 0:
            raise ValueError("duration_pts must be positive")
        for name in ("time_base_num", "time_base_den", "fps_num", "fps_den"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.video_stream_index < 0:
            raise ValueError("video_stream_index must be non-negative")
        if self.audio_stream_index is not None and self.audio_stream_index < 0:
            raise ValueError("audio_stream_index must be non-negative")

    @property
    def duration_seconds(self) -> float:
        return float(Fraction(self.duration_pts * self.time_base_num, self.time_base_den))


@dataclass(frozen=True)
class Shot:
    asset_id: str
    source_in_pts: int
    source_out_pts: int
    timeline_start_frame: int
    playback_rate: float = 1.0
    label: str = ""
    anchor_frame: int | None = None

    def __post_init__(self) -> None:
        if not self.asset_id:
            raise ValueError("asset_id is required")
        if self.source_in_pts < 0 or self.source_out_pts <= self.source_in_pts:
            raise ValueError("source PTS range must be positive and non-empty")
        if self.timeline_start_frame < 0:
            raise ValueError("timeline_start_frame must be non-negative")
        if not math.isfinite(self.playback_rate) or self.playback_rate <= 0:
            raise ValueError("playback_rate must be finite and positive")
        if self.anchor_frame is not None and self.anchor_frame < 0:
            raise ValueError("anchor_frame must be non-negative")

    def duration_frames(self, asset: MediaAsset, fps_num: int, fps_den: int = 1) -> int:
        source_seconds = Fraction(
            (self.source_out_pts - self.source_in_pts) * asset.time_base_num,
            asset.time_base_den,
        )
        return max(1, round(source_seconds / Fraction(str(self.playback_rate)) * Fraction(fps_num, fps_den)))

    def end_frame(self, asset: MediaAsset, fps_num: int, fps_den: int = 1) -> int:
        return self.timeline_start_frame + self.duration_frames(asset, fps_num, fps_den)


@dataclass(frozen=True)
class EditTimeline:
    fps_num: int
    fps_den: int
    assets: tuple[MediaAsset, ...]
    shots: tuple[Shot, ...]
    version: int = 1

    def __post_init__(self) -> None:
        if self.fps_num <= 0 or self.fps_den <= 0:
            raise ValueError("timeline FPS must be a positive rational")
        if self.version != 1:
            raise ValueError("unsupported timeline version")
        ids = [asset.asset_id for asset in self.assets]
        if len(ids) != len(set(ids)):
            raise ValueError("asset_id values must be unique")
        by_id = {asset.asset_id: asset for asset in self.assets}
        previous_end = 0
        for index, shot in enumerate(self.shots):
            if shot.asset_id not in by_id:
                raise ValueError(f"shot {index} references unknown asset {shot.asset_id!r}")
            asset = by_id[shot.asset_id]
            if shot.source_out_pts > asset.duration_pts:
                raise ValueError(f"shot {index} exceeds source duration")
            if index and shot.timeline_start_frame < previous_end:
                raise ValueError(f"shot {index} overlaps the previous timeline shot")
            previous_end = shot.end_frame(asset, self.fps_num, self.fps_den)

    @property
    def duration_frames(self) -> int:
        if not self.shots:
            return 0
        by_id = {asset.asset_id: asset for asset in self.assets}
        last = self.shots[-1]
        return last.end_frame(by_id[last.asset_id], self.fps_num, self.fps_den)

    @property
    def duration_seconds(self) -> float:
        return float(Fraction(self.duration_frames * self.fps_den, self.fps_num))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "fps": {"num": self.fps_num, "den": self.fps_den},
            "assets": [asdict(asset) for asset in self.assets],
            "shots": [asdict(shot) for shot in self.shots],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EditTimeline":
        fps = data["fps"]
        return cls(
            fps_num=int(fps["num"]), fps_den=int(fps["den"]),
            assets=tuple(MediaAsset(**item) for item in data["assets"]),
            shots=tuple(Shot(**item) for item in data["shots"]),
            version=int(data.get("version", 1)),
        )

    @classmethod
    def from_json(cls, payload: str) -> "EditTimeline":
        return cls.from_dict(json.loads(payload))

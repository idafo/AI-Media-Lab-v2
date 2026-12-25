"""Read-only FFprobe inventory with stable SHA-256 asset identities."""
from __future__ import annotations
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from fractions import Fraction

from engine.editing import MediaAsset

MEDIA_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mp3", ".wav", ".flac", ".m4a", ".aac"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fraction(value: str | None, fallback: str | None = None) -> Fraction:
    for candidate in (value, fallback):
        if not candidate or candidate in {"0/0", "N/A"}:
            continue
        try:
            result = Fraction(candidate)
            if result > 0:
                return result
        except (ValueError, ZeroDivisionError):
            pass
    raise ValueError(f"missing or invalid rational metadata: {value!r}")


def probe_media(path: str | Path) -> MediaAsset:
    """Probe one local file. Does not decode, transcode or modify the source."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("ffprobe was not found on PATH")
    completed = subprocess.run(
        [executable, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(source)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    metadata = json.loads(completed.stdout)
    streams = metadata.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError(f"no video stream found in {source.name}")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    time_base = _fraction(video.get("time_base"))
    fps = _fraction(video.get("avg_frame_rate"), video.get("r_frame_rate"))
    duration_pts = video.get("duration_ts")
    if duration_pts in (None, "N/A"):
        duration = video.get("duration") or metadata.get("format", {}).get("duration")
        if duration is None:
            raise ValueError(f"no video duration metadata for {source.name}")
        duration_pts = round(float(duration) / float(time_base))
    digest = sha256_file(source)
    return MediaAsset(
        asset_id=digest[:16], path=str(source), sha256=digest,
        duration_pts=int(duration_pts), time_base_num=time_base.numerator,
        time_base_den=time_base.denominator, fps_num=fps.numerator,
        fps_den=fps.denominator, video_stream_index=int(video["index"]),
        audio_stream_index=int(audio["index"]) if audio else None,
    )


def inventory_directory(root: str | Path) -> list[MediaAsset]:
    base = Path(root).expanduser().resolve()
    if not base.is_dir():
        raise NotADirectoryError(base)
    assets = []
    for path in sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS):
        assets.append(probe_media(path))
    return assets

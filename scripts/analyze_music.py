"""Decode an audio track to bounded-rate mono PCM and write an analysis JSON.

Uses software FFmpeg decoding only. This is analysis, not a video render.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from engine.audio import analyze_music


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Path to soundtrack (mp3/wav/flac/etc.)")
    parser.add_argument("--output", default="work/music_analysis.json")
    parser.add_argument("--sample-rate", type=int, default=11025)
    args = parser.parse_args()
    source = Path(args.audio).expanduser().resolve()
    if not source.is_file():
        parser.error(f"audio file not found: {source}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg not found on PATH")
    with tempfile.TemporaryDirectory(prefix="aml_audio_") as temp:
        raw = Path(temp) / "audio.f32"
        subprocess.run([
            ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-vn",
            "-ac", "1", "-ar", str(args.sample_rate), "-f", "f32le", str(raw),
        ], check=True)
        samples = np.fromfile(raw, dtype="<f4")
    result = analyze_music(samples, args.sample_rate).to_dict()
    result["source_file"] = str(source)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Music analysis complete: {output}")
    print(f"Duration: {result['duration_seconds']:.2f}s | BPM hypothesis: {result['bpm']}")
    print(f"Onsets: {len(result['onset_times'])} | beats: {len(result['beat_times'])}")


if __name__ == "__main__":
    main()

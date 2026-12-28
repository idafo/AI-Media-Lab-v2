"""Extract low-resolution frames and estimate global/local motion with optical flow."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np

from engine.media.motion import analyze_optical_flow


def read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--output", default="work/motion_analysis.json")
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=180)
    args = parser.parse_args()
    source = Path(args.video).expanduser().resolve()
    ffmpeg = shutil.which("ffmpeg")
    if not source.is_file():
        parser.error(f"video file not found: {source}")
    if ffmpeg is None:
        parser.error("ffmpeg not found on PATH")
    if args.sample_fps <= 0 or args.width < 16 or args.height < 16:
        parser.error("sample-fps must be positive and dimensions at least 16x16")

    command = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-an",
        "-vf", f"fps={args.sample_fps},scale={args.width}:{args.height}:flags=area",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    frame_size = args.width * args.height * 3
    frames = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None
        while True:
            raw = read_exact(proc.stdout, frame_size)
            if raw is None:
                break
            frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(args.height, args.width, 3).copy())
        code = proc.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    if len(frames) < 2:
        parser.error("video produced fewer than two sampled frames")

    result = analyze_optical_flow(np.stack(frames), args.sample_fps).to_dict()
    result["source_file"] = str(source)
    result["note"] = (
        "camera_dx/dy are median-flow global translation proxies; local_motion is "
        "residual dense optical flow. Not semantic action recognition or full camera compensation."
    )
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Analyzed {len(frames)} samples with optical flow.")
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()

"""Run CLIP zero-shot semantic classification on sampled video frames."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from engine.media.semantic import CATEGORY_PROMPTS, SemanticAnalysis, aggregate_prompt_scores


def read_exact(stream, size):
    chunks, remaining = [], size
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
    parser.add_argument("--output", default="work/semantic_analysis.json")
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    args = parser.parse_args()

    source = Path(args.video).expanduser().resolve()
    ffmpeg = shutil.which("ffmpeg")
    if not source.is_file():
        parser.error(f"video file not found: {source}")
    if ffmpeg is None:
        parser.error("ffmpeg not found on PATH")
    if args.sample_fps <= 0 or args.width < 32 or args.height < 32 or args.batch_size < 1:
        parser.error("sample-fps and batch-size must be positive; dimensions at least 32x32")

    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        parser.error(
            "Semantic analysis requires torch, transformers and pillow. "
            "Install with: pip install 'transformers>=4.40,<5' pillow"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {device}...")
    processor = CLIPProcessor.from_pretrained(args.model)
    model = CLIPModel.from_pretrained(args.model).to(device).eval()

    categories = list(CATEGORY_PROMPTS)
    prompts = [prompt for category in categories for prompt in CATEGORY_PROMPTS[category]]
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
    text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
    with torch.inference_mode():
        text_features = model.get_text_features(**text_inputs)
        if hasattr(text_features, "pooler_output"):
            text_features = text_features.pooler_output
        text_features = torch.nn.functional.normalize(text_features, dim=-1)
    prompts_per_category = len(CATEGORY_PROMPTS[categories[0]])
    if any(len(CATEGORY_PROMPTS[name]) != prompts_per_category for name in categories):
        parser.error("all categories must currently have the same number of prompts")

    command = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-an",
        "-vf", f"fps={args.sample_fps},scale={args.width}:{args.height}:force_original_aspect_ratio=decrease,pad={args.width}:{args.height}:(ow-iw)/2:(oh-ih)/2",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    frame_size = args.width * args.height * 3
    frame_times, all_scores = [], []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None
        batch, batch_times, frame_index = [], [], 0
        while True:
            raw = read_exact(proc.stdout, frame_size)
            if raw is None:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(args.height, args.width, 3).copy()
            batch.append(Image.fromarray(frame))
            batch_times.append(frame_index / args.sample_fps)
            frame_index += 1
            if len(batch) >= args.batch_size:
                inputs = processor(images=batch, return_tensors="pt")
                inputs = {key: value.to(device) for key, value in inputs.items()}
                with torch.inference_mode():
                    features = model.get_image_features(**inputs)
                    if hasattr(features, "pooler_output"):
                        features = features.pooler_output
                    features = torch.nn.functional.normalize(features, dim=-1)
                    prompt_scores = (features @ text_features.T).cpu().numpy()
                    scores = aggregate_prompt_scores(
                        prompt_scores, len(categories), prompts_per_category
                    )
                all_scores.extend(scores.tolist())
                frame_times.extend(batch_times)
                batch, batch_times = [], []
        if batch:
            inputs = processor(images=batch, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                features = model.get_image_features(**inputs)
                if hasattr(features, "pooler_output"):
                    features = features.pooler_output
                features = torch.nn.functional.normalize(features, dim=-1)
                prompt_scores = (features @ text_features.T).cpu().numpy()
                scores = aggregate_prompt_scores(
                    prompt_scores, len(categories), prompts_per_category
                )
            all_scores.extend(scores.tolist())
            frame_times.extend(batch_times)
        code = proc.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)

    if not all_scores:
        parser.error("video produced no sampled frames")

    matrix = np.asarray(all_scores, dtype=np.float32)
    top_indices = np.argmax(matrix, axis=1)
    result = SemanticAnalysis(
        model=args.model,
        sample_times=tuple(float(t) for t in frame_times),
        categories=tuple(categories),
        scores=tuple(tuple(float(v) for v in row) for row in matrix),
        top_labels=tuple(categories[i] for i in top_indices),
        top_scores=tuple(float(matrix[row, idx]) for row, idx in enumerate(top_indices)),
    ).to_dict()
    result["source_file"] = str(source)
    result["score_note"] = (
        "Cosine similarities are relative CLIP scores, not calibrated probabilities. "
        "Labels are visual candidates; attack/combat classification needs human validation."
    )
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Classified {len(frame_times)} frames.")
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()

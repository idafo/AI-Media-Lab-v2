"""Group a CLIP semantic manifest into candidate temporal scene segments."""
import argparse
import json
from pathlib import Path

from engine.media.semantic_segments import group_semantic_segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--output", default="work/semantic_segments.json")
    parser.add_argument("--smooth-radius", type=int, default=1)
    parser.add_argument("--min-frames", type=int, default=2)
    parser.add_argument("--bridge-gaps", type=int, default=1)
    args = parser.parse_args()
    if args.smooth_radius < 0 or args.min_frames < 1 or args.bridge_gaps < 0:
        parser.error("smooth-radius/bridge-gaps must be >= 0 and min-frames >= 1")

    source = Path(args.manifest).expanduser().resolve()
    if not source.is_file():
        parser.error(f"manifest not found: {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    segments = group_semantic_segments(
        data["sample_times"], data["categories"], data["scores"],
        radius=args.smooth_radius, min_frames=args.min_frames,
        bridge_gaps=args.bridge_gaps,
    )
    result = {
        "source_manifest": str(source),
        "model": data.get("model"),
        "segments": [segment.to_dict() for segment in segments],
        "note": (
            "Segments are smoothed CLIP visual-category candidates, not verified "
            "scene boundaries or action labels. Review frames before editing."
        ),
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {len(segments)} candidate segments.")
    print(f"Manifest: {output}")


if __name__ == "__main__":
    main()

"""Create a read-only media inventory manifest (no decoding or rendering)."""
import argparse
import json
from pathlib import Path
from engine.media import inventory_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Folder containing anime footage/music")
    parser.add_argument("--output", default="work/media_inventory.json")
    args = parser.parse_args()
    assets = inventory_directory(args.root)
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "assets": [
            {
                "asset_id": a.asset_id, "path": a.path, "sha256": a.sha256,
                "duration_pts": a.duration_pts,
                "time_base": {"num": a.time_base_num, "den": a.time_base_den},
                "fps": {"num": a.fps_num, "den": a.fps_den},
                "video_stream_index": a.video_stream_index,
                "audio_stream_index": a.audio_stream_index,
            } for a in assets
        ],
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Inventoried {len(assets)} media files. Manifest: {output}")


if __name__ == "__main__":
    main()

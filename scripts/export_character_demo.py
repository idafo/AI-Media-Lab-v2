"""Export a deterministic demo character animation manifest for Blender."""
import json
from pathlib import Path
from engine.character.demo import build_demo_animation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "character_demo" / "character_animation.json"

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_demo_animation(fps=24, duration_seconds=2.0)
    OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"CHARACTER MANIFEST: {OUT}")
    print(f"Frames: {len(manifest['frames'])} | FPS: {manifest['fps']} | Duration: {manifest['duration_seconds']:.2f}s")

if __name__ == "__main__":
    main()

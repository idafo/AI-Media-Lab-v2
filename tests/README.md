# Tests and validation

## Lightweight local checks

From the repository root, using the project's Python 3.11+ virtual environment:

```powershell
python scripts/diagnose.py
python -m unittest discover -s tests -v
```

Both commands are non-rendering. Tests use synthetic 32×48 RGB arrays and do not read user footage.

## Coverage in the first test pass

- Scalar and vector keyframe interpolation.
- Hold interpolation and exact keyframe boundaries.
- Rejection of duplicate keyframe times.
- Effect registry completeness.
- Graph output shape and dtype.
- Deterministic procedural particles and turbulence with fixed seeds.
- Finite, bounded RGB output from each registered VFX effect.

## Not covered yet

- Windows Job Object process limits and child-process termination.
- Real FFmpeg decode/encode and timestamp preservation.
- Memory and performance limits at 720p/1080p.
- Visual/artistic acceptance on real footage.
- Temporal stability across long sequences.
- Audio/video synchronization.

Passing these unit tests is not render approval and is not proof of artistic quality.

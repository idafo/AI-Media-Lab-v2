# Universal Tracking Engine — Stage 1

## Scope
A model-agnostic tracking audit for arbitrary video footage. This stage tracks
an automatically distributed grid of image points and measures track survival.
It does not create masks and does not encode assumptions about anime, characters,
object colors, object shapes, source dimensions, or the current footage library.

## Current backend
- CoTracker3 offline pretrained model for point trajectories.
- Full source metadata is retained.
- Inference resolution is adaptively bounded by `--max-side`; source-to-working
  coordinate scale is recorded for later conversion back to source pixels.
- Long videos are processed in overlapping temporal windows to bound GPU memory.
- JSON quality metrics and visual contact sheets are exported for review.

## Important distinction
This stage validates image-wide point tracking, not object identity or segmentation.
A high point-visibility score alone does not prove that points belong to the desired
subject. Object detection, identity association, occlusion recovery, and SAM2 masks
are later stages and must consume this tracking output rather than being mixed into it.

## Colab smoke test
After pulling the branch and installing the project dependencies, run:

```bash
python -m unittest discover -s tests -p "test_tracking_core.py" -v
python -m scripts.audit_tracking /content/drive/MyDrive/AI-Media-Lab/assets --output /content/drive/MyDrive/AI-Media-Lab/results/tracking_audit_smoke --max-videos 2
```

Then inspect every generated `*_tracking_preview.jpg` and
`tracking_audit.json`. Only after the smoke test is stable should the user
remove `--max-videos 2` and run the complete library audit.

## First-pass settings
Defaults are deliberately generic, not tuned to a particular clip:
- 4 sampled frames/sec
- 960 px maximum inference side (source dimensions remain recorded)
- 20×20 image-wide point grid
- 24-frame windows with 4-frame overlap

These are initial runtime defaults, not universal accuracy guarantees. Resolution,
sample rate, grid density, and window length remain CLI parameters.

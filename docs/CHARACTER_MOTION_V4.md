# Character Motion Engine V4 — Hybrid Python Rig + Blender

## Goal
Build controllable 2D character motion in Python, with Blender as an optional authoring/animation and interchange environment. The first milestone is a deterministic 2D rig and pose evaluator, not a finished sakuga renderer.

## Architecture
- Python owns serializable skeletons, local pose channels, timing, forward kinematics, masks, compositing and reproducible evaluation.
- Existing `engine.keys.evaluate` remains the timing/interpolation foundation.
- Blender is an optional DCC layer for drawing/Grease Pencil, mesh deformation, camera staging and artist-authored animation. Exchange uses versioned JSON manifests; Python does not launch Blender implicitly.
- Existing V3 scripts and production effect modules remain unchanged.
- The legacy Windows safe-render entry point remains the only approved production render route. It is not imported or run by Colab.

## Coordinate and time conventions
- Rig coordinates are normalized 2D scene units, x right and y up.
- Angles are radians, positive counter-clockwise.
- Source/media time and timeline time remain separate in later timeline integration.
- Motion clips are deterministic and clamp evaluation to their duration.

## Milestones
1. Skeleton schema, validation, pose channels and 2D forward kinematics. (implemented)
2. Motion clips and Blender interchange manifest. (implemented; no Blender execution)
3. Articulation: per-limb controls, constraints, IK and drawing/deformation adapters.
4. Character artwork/parts and masks; clean line preservation.
5. Animation polish: anticipation, spacing, arcs, overlap, smear/impact drawings.
6. Integration with Manga FX graph and visual QC.
7. Approved safe preview render only after explicit one-time approval.

## Non-goals for this milestone
- No automatic Blender install or launch.
- No render execution, no footage decoding, no GPU use.
- No production renderer changes.
- No claim of visual quality from unit tests alone.

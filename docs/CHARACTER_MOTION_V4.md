# Character Motion Engine V4 — Hybrid Python Rig + Blender

## Goal
Build controllable 2D character motion in Python, with Blender as an optional authoring/animation and interchange environment. The first milestones are deterministic rig math and motion evaluation, not a finished sakuga renderer.

## Architecture
- Python owns serializable skeletons, local pose channels, timing, forward/inverse kinematics, masks, compositing and reproducible evaluation.
- Existing `engine.keys.evaluate` remains the timing/interpolation foundation.
- Blender is an optional DCC layer for drawing/Grease Pencil, mesh deformation, camera staging and artist-authored animation. Exchange uses versioned JSON manifests; Python does not launch Blender implicitly.
- Existing V3 scripts and production effect modules remain unchanged.
- The legacy Windows safe-render entry point remains the only approved production render route. It is not imported or run by Colab.

## Coordinate and time conventions
- Rig coordinates are normalized 2D scene units, x right and y up.
- Angles are radians, positive counter-clockwise.
- Source/media time and timeline time remain separate in later timeline integration.
- Motion clips are deterministic and clamp evaluation to their duration.
- IK uses analytic two-bone geometry and clamps unreachable targets without changing bone lengths.

## Milestones
1. Skeleton schema, validation, pose channels and 2D forward kinematics. (implemented)
2. Motion clips and Blender interchange manifest. (implemented; no Blender execution)
3. Analytic two-bone IK with bend direction and unreachable-target handling. (implemented; unit-tested)
4. Limb controller with IK/FK blending and direct-child validation. (implemented; unit-tested)
5. Body mechanics foundation: weighted center of mass, support interval and bounded root balance correction. (implemented; unit-tested)\n6. Articulation: torso/pelvis/shoulder coordination, constraints and multi-limb control.
7. Character artwork/parts and masks; clean line preservation.
8. Animation polish: anticipation, spacing, arcs, overlap, smear/impact drawings.
9. Integration with Manga FX graph and visual QC.
10. Approved safe preview render only after explicit one-time approval.

## Body balance v1\n- Bone midpoint masses provide a deterministic 2D center-of-mass estimate.\n- Named support-bone endpoints define a horizontal support interval.\n- Optional root correction is horizontal, bounded and non-mutating; this is a kinematic aid, not a rigid-body physics simulation.\n\n## Non-goals for this milestone
- No automatic Blender install or launch.
- No render execution, no footage decoding, no GPU use.
- No production renderer changes.
- No claim of visual quality from unit tests alone.


## Body articulation v1
- Named pelvis, spine, chest and optional shoulder channels.
- Torso rotation is distributed evenly over configured spine segments and chest.
- Shoulder counter-rotation is an independent additive channel.
- Horizontal weight shift is clamped and applied as a non-mutating root offset.
- This is a deterministic pose coordinator, not a physical simulation or an automatic anatomy solver.


## Foot planting v1
- Two leg chains can be solved against fixed scene-space ankle targets.
- Each leg uses the existing analytic IK/FK limb controller.
- Planted state is reported only when IK weight is fully enabled and endpoint error is within tolerance.
- This milestone pins ankle endpoints; foot orientation, heel/toe roll, ground collision and gait phase scheduling remain future work.


## Locomotion and coordination v1
- Deterministic periodic gait phase with stance and swing foot targets.
- Normalized alternating left/right support weights.
- Bounded head counter-rotation against torso rotation.
- Deterministic first-order inertia smoothing for scalar and angular channels.
- High-level coordinator bundles gait, support weights, head stabilization and optional smoothed pose.
- This is a procedural motion foundation. It does not yet solve foot contacts against a ground plane, perform full-body physical simulation, or guarantee artistic-quality locomotion.


## Artwork and matte foundation v1
- Weighted 2D vertex deformation uses deterministic linear blend skinning against the Python rig.
- Alpha masks are validated as finite float32 values in [0, 1], with union/intersection/subtract and layer application helpers.
- Mask contours can be extracted as a 4-neighbour boundary map for line/edge passes.
- Blender artwork interchange serializes weighted source vertices as a versioned JSON-compatible manifest.
- Blender-side mesh creation, UVs, Grease Pencil conversion, image segmentation and artistic cleanup are not implemented by these primitives.


## Visual Character Preview V1
- `engine.character.demo` provides a deterministic 14-bone humanoid starter rig and a looping two-second animation manifest.
- `scripts/export_character_demo.py` exports the JSON animation manifest without importing Blender.
- `blender/build_character_preview.py` is an optional Blender-side importer that builds a simple 2D cutout rig, basic materials, camera and light, then saves a .blend file.
- The prototype uses capsule-shaped body segments and a simple head proxy. It is a rig/animation integration test, not final character artwork.
- Blender execution is manual and explicit. No Blender install, launch, render or GPU operation is performed by the Python engine.
- First QC gate: inspect joint pivots, limb orientation, head placement, silhouette continuity and loop timing in Blender before adding detailed artwork or Manga FX.

## Visual Character Preview V2 — artwork pass in progress
- Added `blender/build_character_preview_v2.py` as a new, non-destructive Blender preview builder; the V1 builder remains available for comparison.
- V2 replaces the detached capsule-only body with a shaped torso and chest panel, overlapping pelvis/neck/head forms, rounded limb segments, joint caps, hands and feet.
- Mesh parts are created in bone-local XY with depth on local Z and parented to the corresponding armature bones.
- The script accepts the same versioned JSON animation manifest and writes a separate `preview_v2.blend`.
- This is a more coherent proxy-art pass, not finished anime character artwork or proof of final deformation quality. Blender-side visual inspection is still required; Python unit tests do not validate Blender geometry or the rendered silhouette.

## Visual Character Preview V3 — world-space skinned proxy
- Added `blender/build_character_preview_v3.py`; V1 and V2 remain untouched for comparison.
- V3 builds silhouette geometry from the Python manifest's solved world-space bone endpoints. Geometry is no longer positioned with per-bone local parenting.
- Each mesh is bound through an Armature modifier and explicit vertex groups, so the geometry follows the same rest skeleton and pose channels as the rig.
- Arms and legs are placed from actual FK start/end coordinates; torso profile, neck, head, hands, joint overlays and boots are authored in scene coordinates.
- This is a more reliable rig/art alignment test, but its limb pieces are still rigidly weighted per bone. Smooth multi-bone skinning, deformation painting, hand-drawn facial/hair artwork and true anime-quality character design remain later milestones.
- V3 saves to a separate `preview_v3.blend`; it does not overwrite V1/V2 or change the production render path.

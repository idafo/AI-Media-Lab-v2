# AI Media Lab V2 — roadmap

## Phase 0 — migration and audit
- [x] Establish new repository and document its direction.
- [x] Migrate agent instructions, core engine foundations, effects, and selected knowledge notes.
- [ ] Complete source-code audit and dependency mapping.
- [ ] Add migration manifest and mark unreviewed legacy code as experimental.

## Phase 1 — visual foundations
- [ ] Pixel formats, bit depth, color spaces, transfer functions, linear light.
- [ ] Coordinate systems and transforms.
- [ ] Alpha, premultiplication, masks, compositing and edge treatment.
- [ ] Video timestamps, frame rates, shutter, interpolation.
- [ ] Manga panel construction and Manga FX quality.

## Phase 2 — analysis pipeline
- [ ] Media inventory, metadata and reproducible source hashes.
- [ ] Shot/scene segmentation and visual sampling.
- [ ] Motion/action analysis and tracking.
- [ ] Audio waveform, onset and measured beat map.

## Phase 3 — intelligent editing engine
- [ ] Shot candidate scoring.
- [ ] Source in/out selection and trimming.
- [ ] Beat/phrase-aware timeline assembly.
- [ ] Continuity, action readability and pacing checks.
- [ ] Remove blanket speed-to-fit behavior.

## Phase 4 — compositing and VFX
- [ ] Review migrated graph/keyframe engine.
- [ ] Review migrated effects individually.
- [ ] Integrate Manga FX and masks with reliable edge treatment.
- [ ] Motion tracking, displacement, glow, particles, blur and impact design.
- [ ] AniLines Basic edge-map experiment remains deferred.

## Phase 5 — audio, grade, render and QC
- [ ] Sound design and mix.
- [ ] Color management and grading.
- [ ] Safe preview and production render paths.
- [ ] Automated and human QC.

## Current execution order
Manga FX quality → ELEMENT AI through V6 → short engine test AMV → rebuild clip selection/trimming pipeline → full AMV.

No production render without explicit one-time user approval and compliance with AGENTS.md.

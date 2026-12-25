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

## Phase 2 — AMV media and analysis pipeline
- [ ] PTS-aware media inventory, metadata and reproducible source hashes.
- [x] Initial low-resolution scene-cut and motion candidate analysis (contact-sheet verification still pending).
- [ ] Motion/action analysis and tracking.
- [x] Audio waveform, spectral-flux onset candidates, tempo hypotheses, beat grid and coarse energy summaries (initial CPU implementation; requires real-track validation).

## Phase 3 — intelligent editing engine
- [x] Initial PTS-aware timeline data model and serialization.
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

## Active execution order
Footage ingest → music analysis → footage/action analysis → shot selection and trimming → timeline assembly → VFX/compositing → sound/grade → safe render/QC.

Character rigging and Blender remain optional supporting tools, not blockers for AMV production.

No production render without explicit one-time user approval and compliance with AGENTS.md.

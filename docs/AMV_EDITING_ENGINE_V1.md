# AMV Editing Engine V1 — implementation plan

## Product definition
This is an AMV editor built around existing anime footage and a music track. Original character creation and 3D animation are not prerequisites. Blender/character rigging and manga artwork are optional insert-production tools, not the editing core.

## Non-negotiable editing doctrine
- Analyze the actual audio and footage before constructing an edit.
- Choose meaningful source in/out points; trim each shot around the action.
- Default playback rate is exactly 1.0. Never accelerate an entire source clip to make it fit a beat.
- Beat alignment is a decision anchor, not a command to cut on every beat.
- Preserve source PTS/time base and distinguish source time from timeline frames.
- Automated analysis produces candidates with confidence/evidence; it does not silently declare artistic truth.
- Preview and production rendering remain subject to AGENTS.md approval and CPU-only safeguards.

## Runtime architecture
1. **Media ingest:** discover files, SHA-256 identity, stream inventory, duration, codec, dimensions, nominal/average frame rate, time base, start PTS and audio streams. Preserve originals; do not re-encode.
2. **Footage analysis:** scene-cut candidates, low-resolution motion proxy, sampled contact sheets. Later add face visibility, action phase, camera motion, shot scale, screen direction, occlusion and tracking.
3. **Music analysis:** bounded mono analysis stream, waveform/RMS, spectral-flux/onset candidates, tempo hypotheses, beat grid and phrase/section energy. Infer BPM from the supplied track and expose confidence/alternatives.
4. **Shot candidate index:** candidate source intervals with in/out PTS, visual descriptors, action tags, readability, confidence and provenance.
5. **Edit decision engine:** score candidate intervals against the music section and adjacent shots. Select source trims around action peaks and musical accents. Preserve shot-duration variety and breathing room.
6. **Timeline:** deterministic serialized timeline with source PTS, output frame positions, beat anchors, speed curve (1.0 default), transitions, masks, effects and audio cues.
7. **Compositing/VFX:** existing Python effect graph and masks are downstream of shot selection. Manga panels, custom drawings, Blender and generated animation are optional layers.
8. **Sound, grade, render, QC:** SFX and mix headroom; consistent base grade; CPU safe preview; explicit per-render approval; human playback QC.

## Initial code milestone
The new engine/editing/timeline.py is a pure-Python data model. It stores source intervals as integer PTS with a rational time base and timeline positions as integer output frames. It has no decoder, renderer, GPU dependency or subprocess side effects. Unit tests cover timing conversion, JSON round-trip, invalid sources, out-of-range trims and overlaps.

## Planned milestones
- M1: PTS-aware timeline model and schema tests.
- M2: read-only media probe/inventory with stable hashes and a manifest.
- M3: music analysis (onsets, tempo hypotheses, beat/phrase map) on actual user audio.
- M4: footage shot segmentation and visual contact sheets.
- M5: human-reviewable shot candidates and scoring.
- M6: trim selection and beat/phrase-aware assembly with rate 1.0 by default.
- M7: integrate effects, masks, sound, grading and safe rendering.
- M8: full playback QC and reproducible export.

## Not in scope for the core
- Creating anime characters from scratch.
- Requiring Blender to make an AMV.
- Forcing clips to fit beat durations by speed-up.
- Automatic final edit without user review.
- GPU/CUDA/OptiX/NVENC in the safe path.

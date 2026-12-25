# Editing pipeline — required design

## Core principle
The edit must fit the music through intelligent shot selection and trimming. Do not fit every source clip to a beat by speeding it up wholesale.

## Stages
1. **Ingest:** enumerate files, hash sources, read duration, FPS, resolution, codec, pixel format, audio streams, and timestamps.
2. **Normalize metadata:** preserve original PTS/time base; never assume nominal FPS equals true frame timing.
3. **Footage analysis:** detect shot boundaries, sample frames, estimate motion, identify action phases, face/eye visibility, camera movement, and continuity risks. Treat automated candidates as suggestions, not truth.
4. **Music analysis:** waveform, onset candidates, beat grid, tempo hypotheses, phrase/section structure, energy curve. BPM and beat positions must be measured from the actual audio file.
5. **Shot scoring:** score each candidate interval for action clarity, motion direction, composition, character visibility, visual energy, and continuity.
6. **Trim selection:** choose source in/out points around meaningful action and musical accents. Respect handles, PTS, and minimum readable shot duration.
7. **Timeline assembly:** place cuts on meaningful beats/phrases; vary shot length; include visual breathing room. Avoid repetitive cut-every-beat patterns.
8. **Motion treatment:** only then add speed changes, optical-flow interpolation, shake, blur, or camera moves. Keep them localized and motivated.
9. **VFX/compositing:** masks and layers must support the action, not obscure it. Track occlusion and silhouette readability.
10. **Sound and grade:** synchronize impacts, whooshes, risers, sub drops; maintain mix headroom and consistent base grade before stylized accents.
11. **QC:** inspect full playback, representative frames, audio sync, frame cadence, dropped/duplicated frames, clipping, mask edges, faces/eyes, and final encode.

## Current implementation status

- PTS-aware timeline data structures and source media inventory are implemented.
- Initial CPU music analyzer is available at `engine/audio/music.py`.
- The analyzer reports spectral-flux onset candidates, ranked tempo hypotheses, a beat-phase grid, coarse energy summaries, and candidate section boundaries.
- CLI: `python scripts/analyze_music.py path/to/track.mp3 --output work/music_analysis.json`.
- Tempo and section outputs are hypotheses. They must be inspected against actual tracks before use in automatic edit decisions.
- Initial video cue analysis is now available: sampled-frame histogram/pixel-change scene-cut candidates and coarse motion scores. CLI: `python scripts/analyze_footage.py path/to/clip.mp4 --output work/scene_analysis.json`.
- These are candidate cues only. Contact sheets and human review are still required; semantic action recognition, character/face tracking, shot scoring, and source in/out recommendations are not implemented yet.

## Timeline data model (target)
Each shot should carry: source ID/hash, source in/out PTS, timeline start/end, chosen speed curve (default 1.0), beat/phrase anchors, action label, motion vector/continuity notes, mask/FX references, audio cues, and QC status.

## Acceptance criteria
- Shot boundaries are explainable and intentional.
- Speed changes are not used as a blanket duration-fitting mechanism.
- Cuts land on selected musical accents, not guessed BPM.
- Action remains readable before and after VFX.
- 60 FPS output is genuine temporal sampling/interpolation where needed, not simple frame duplication.
- Every final render is reproducible and has explicit user approval.

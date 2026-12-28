# Current priorities and decisions

This file records the active direction carried over from project discussions. Update it when the user changes priorities.

## Active product direction
The primary product is an AMV editing engine for existing anime footage and music. Character rigging, Blender animation, generated shots and custom manga artwork are optional supporting tools only; they are not prerequisites for a normal AMV.

## Immediate priorities
1. Build the footage ingest and analysis pipeline.
2. Build measured music analysis: onset candidates, tempo hypotheses, beat grid and phrase structure.
3. Build shot candidate selection and source in/out trimming.
4. Build a deterministic timeline with beat/phrase anchors.
5. Integrate the existing VFX/compositing engine downstream of editing.
6. Add sound design, color grading, safe rendering and QC.

## Critical pipeline correction
The previous clip engine incorrectly sped up whole clips to force them to fit musical beats. Replace that behavior with intelligent source interval selection: analyze footage, choose the right action moments, set source in/out points, trim, and arrange cuts to the beat. Playback rate defaults to 1.0; speed changes are local, motivated and optional.

## Deferred supporting work
- Character Rig / Blender: preserve as an optional custom-animation branch; do not make it the core AMV workflow.
- Manga panels and custom inserts: optional editorial accents.
- AniLines Basic (second column of the successful V7 benchmark): reserve as a possible neural edge map for a future edge-glow effect. Do not spend current effort on this until Manga FX quality is solid.

## Quality bar
- Strong shot selection, action readability, continuity and visual rhythm.
- Cuts align with measured musical accents and phrases, not guessed BPM alone.
- No blanket speed-to-fit behavior or mechanical cut-every-beat patterns.
- Clean masks and compositing; no obvious AI slop, malformed eyes or edge artifacts.
- Effects reinforce action and preserve silhouette readability.
- Every edit is explainable and reproducible; final artistic choices remain reviewable by the user.

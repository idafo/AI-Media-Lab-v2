# Current priorities and decisions

This file records the active direction carried over from project discussions. Update it when the user changes priorities.

## Immediate priorities
1. Build the Anime Artwork Engine: authored layered 2D character artwork, strong silhouette, clean line art, consistent face, hair and clothing.
2. Connect artwork layers to the existing Python Rig and Blender interchange without replacing the deterministic Python motion core.
3. Improve Manga FX quality and visual fidelity; effects must preserve clean character contours and face readability.
4. Finish the ELEMENT AI workflow through V6.
5. Run a short test AMV render with the graphics/effects engine.
6. Rebuild the clip-making/editing pipeline before attempting a full music video.

## Character artwork direction
- The existing V1/V2/V3 Blender mannequin previews are technical rig tests only, not final character artwork.
- Do not spend time cosmetically polishing capsule geometry into a fake anime character.
- Final character art must be authored as layered 2D artwork with anatomy, expressive face, hair, clothing, line art, shadows and highlights.
- Blender is an optional DCC/animation environment; Python remains the source of truth for rig math, timing and deterministic evaluation.
- Require human visual inspection of model sheets and animated sequences; unit tests alone do not prove artistic quality.

## Critical editing pipeline correction
The previous clip engine incorrectly sped up whole clips to force them to fit musical beats. Replace that behavior with intelligent source interval selection: analyze footage, choose the right action moments, set source in/out points, trim, and arrange cuts to the beat. Speed changes should be local, motivated, and optional.

## Deferred research
- AniLines Basic (second column of the successful V7 benchmark) is reserved as a possible neural edge map for a future edge-glow effect. Do not spend current effort on this until Manga FX quality is solid.

## Quality bar
- Strong line art and stable manga contours.
- Clean masks and compositing; no obvious AI slop, malformed eyes, or edge artifacts.
- Effects must reinforce action and preserve silhouette readability.
- Real rhythm and deliberate shot selection matter more than excessive transitions.

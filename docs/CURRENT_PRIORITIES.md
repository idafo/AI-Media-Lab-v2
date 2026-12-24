# Current priorities and decisions

This file records the active direction carried over from project discussions. Update it when the user changes priorities.

## Immediate priorities
1. Improve Manga FX quality and visual fidelity; avoid generic AI-looking output and sloppy edges.
2. Finish the ELEMENT AI workflow through V6.
3. Run a short test AMV render with the graphics/effects engine.
4. Rebuild the clip-making/editing pipeline before attempting a full music video.

## Critical pipeline correction
The previous clip engine incorrectly sped up whole clips to force them to fit musical beats. Replace that behavior with intelligent source interval selection: analyze footage, choose the right action moments, set source in/out points, trim, and arrange cuts to the beat. Speed changes should be local, motivated, and optional.

## Deferred research
- AniLines Basic (second column of the successful V7 benchmark) is reserved as a possible neural edge map for a future edge-glow effect. Do not spend current effort on this until Manga FX quality is solid.

## Quality bar
- Strong line art and stable manga contours.
- Clean masks and compositing; no obvious AI slop, malformed eyes, or edge artifacts.
- Effects must reinforce action and preserve silhouette readability.
- Real rhythm and deliberate shot selection matter more than excessive transitions.

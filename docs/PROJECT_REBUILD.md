# Project rebuild and migration notes

## Why V2 exists
The first repository accumulated useful effects, test renders, agent definitions, research notes, and experiments, but the next stage needs a cleaner architecture. V2 is a deliberate rebuild, not a destructive rewrite of history.

## What must carry forward
- The multi-agent role system and safe execution policy.
- Existing reusable effect modules and graph/keyframe foundations, subject to code review.
- Knowledge notes and source index, preserving their evidence status.
- The VFX 0.2/0.3 registries, presets, QC reports, and compact experiments.
- The CRUSH test observations, especially shot selection, continuity, masks, eye readability, rhythm, and sound.

## What must not become production truth automatically
- Old renders and visual previews are evidence, not proof of artistic acceptance.
- Old timeline scripts may contain timing shortcuts; inspect before reuse.
- Any script that bypasses the safe renderer is not an approved render entry point.
- Empty placeholders, temporary outputs, aborted renders, duplicate exports, source anime/music media, and large raw assets should not be copied into the working tree by default.

## New architecture order
1. Media inventory and technical metadata.
2. Pixel/color/coordinate/alpha/mask/compositing foundations.
3. Motion analysis and tracking.
4. Audio analysis and beat map.
5. Shot scoring, source in/out selection, trimming, and timeline assembly.
6. Compositing and effects.
7. Sound design and mix.
8. Color management and grading.
9. Safe render and QC.

## Migration rule
Copy only selected source text/code and compact reproducible experiment data. Record omissions and point to the untouched legacy repository for full history. Binary source footage and paid/generated media remain outside Git unless specifically approved.

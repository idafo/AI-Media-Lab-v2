# Anime Artwork Engine — V1 foundation

## Why this exists
The current Blender character preview is a rig-alignment prototype built from primitive proxy geometry. It is not anime artwork and must not be presented as a finished character. The next step is a separate artwork pipeline, not more polish on the capsule mannequin.

## Target division of responsibility
- **Artwork authoring:** layered 2D vector/raster artwork with deliberate silhouette, anatomy, face, hair, clothing and line art.
- **Python Rig:** normalized character-local coordinates, named deform bones, deterministic pose evaluation, masks, skinning and timing.
- **Blender:** optional DCC for Grease Pencil/vector mesh conversion, mesh deformation, camera staging and animation inspection. It is not the source of truth for rig math.
- **Manga FX:** consumes isolated character/part mattes and line-art layers; effects must not destroy the silhouette or face readability.

## V1 implementation
`engine.character.artwork` introduces a versioned, JSON-serializable layered vector artwork schema:
- `CharacterArtwork` contains a canvas and ordered back-to-front layers.
- `ArtworkLayer` defines semantic role, opacity, visibility and blend mode.
- `VectorShape` defines closed fills/open strokes, normalized points, stroke width and optional bone weights.
- Validation rejects malformed geometry, non-finite values, invalid paint, duplicate identifiers and invalid weights.
- Existing `SkinVertex`, masks and contour helpers remain separate and reusable.

This is an interchange/data foundation. It does **not** generate anime drawings, infer anatomy, segment uploaded images, create facial expressions, or guarantee professional line quality.

## Artwork production standard
1. Establish character identity and model sheet: front, 3/4, side, back, expression sheet and costume callouts.
2. Draw clean silhouette and anatomy as authored artwork. Do not construct the final character from capsules.
3. Separate layers: hair-back, body/skin, clothing, face, hair-front, line art, shadows and highlights.
4. Split deforming regions at joints with overlap hidden under clothing/line art. Keep eyes, mouth and key facial lines on dedicated layers.
5. Rig parts with weighted meshes or 2D cutout pivots; use hybrid deformation only where it improves the drawing.
6. Add secondary motion (hair, cloth, accessories), then key poses and in-betweens.
7. Run visual QC at native resolution and at final AMV scale. Review silhouette, contour stability, facial consistency, joint seams, flicker and line-art preservation.

## Milestones
- V1: serializable artwork schema and validation. (implemented)
- V2: authored stylized test character/model sheet, separated into production layers.
- V3: deformation-aware layer/mesh binding to the existing Python rig and Blender interchange.
- V4: face rig, expression channels, eye/mouth swaps and hair/clothing secondary controls.
- V5: sakuga animation tools: key-pose timing, spacing, arcs, smear drawings and impact holds.
- V6: Manga FX integration and rendered visual benchmark.

## Acceptance gates
- No capsule mannequin as final artwork.
- Face remains readable and stable through head motion.
- Silhouette and line art do not tear at joints.
- Layer order and masks are deterministic and serializable.
- Unit tests validate data/math; human review validates the actual image sequence.
- No production render or risky GPU path is run without explicit approval.

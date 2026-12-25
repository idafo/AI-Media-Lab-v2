# Anime Artwork Engine — V2: authored layered artwork and SVG interchange

## Character A-01 concept reference
The first design target is an original 20-year-old anime protagonist: tousled navy-black hair, amber eyes, dark high-collar cropped jacket with cyan piping, utility belt, gloves and tapered combat trousers. The generated model sheet is a visual direction reference, not a rig-ready asset and not a substitute for hand-authored layer geometry.

## V2 technical deliverable
- `VectorPath` supports editable SVG Bézier paths in addition to polygonal `VectorShape`.
- `artwork_to_svg` serializes semantic layers in back-to-front order, preserving role, opacity, visibility, paint, stroke and optional bone-weight metadata.
- `export_character_svg` writes an editable SVG suitable for inspection in Inkscape and import into Blender as curves.
- SVG is a 2D artwork interchange; it does not automatically infer anatomy or generate deformation meshes.

## Required authored layer stack for A-01
1. Hair back and rear accessories.
2. Neck, ears and skin base.
3. Torso base and clothing silhouette.
4. Arms and hands, split at shoulder/elbow/wrist.
5. Legs and boots, split at hip/knee/ankle.
6. Face base, ears and nose shadow.
7. Eye whites, irises, pupils, brows and mouth on independent semantic layers.
8. Hair front/fringe, line art, shadows and highlights.

## Art direction / quality gate
- Preserve the model sheet proportions across front, 3/4 and profile.
- Eye line, jaw, nose and ear landmarks must remain consistent.
- Use intentional line-weight hierarchy: outer contour heavier than internal detail.
- Keep hair clumps as designed shapes, not random spikes; separate front/back masses.
- Keep clothing seams, folds, straps and cyan accents on separate layers where they need independent motion.
- No final character made from capsules or primitive proxy meshes.

## Next implementation steps
- V3: add a layer-to-bone binding manifest and triangulated deformation mesh export.
- V4: face rig channels, expression presets, eye/mouth swaps and secondary hair/clothing controls.
- V5: key-pose, spacing, arcs, smear and impact-hold tooling.
- V6: render visual benchmark with Manga FX and contour preservation.

# Foundations curriculum

This curriculum is the required knowledge base before rebuilding the production engine.

1. **Digital images:** pixels, resolution, bit depth, integer/float ranges, sampling, aliasing.
2. **Color science:** RGB, HSV/HSL, YUV, transfer functions, gamma, linear light, primaries, white point, color management.
3. **Coordinates and transforms:** image vs comp coordinates, origin, normalized coordinates, matrices, affine transforms, camera transforms.
4. **Alpha and compositing:** straight vs premultiplied alpha, Porter-Duff operations, blend modes, matte extraction, edge contamination.
5. **Masks and rotoscoping:** shapes, feather, expansion, tracking, occlusion, temporal stability, edge cleanup.
6. **Video timing:** frame rate, time base, PTS/DTS, variable frame rate, shutter angle, motion blur, frame interpolation.
7. **Motion:** optical flow, feature tracking, planar tracking, camera motion, motion vectors, occlusion and confidence.
8. **Audio:** sample rate, waveform, transient/onset, tempo hypotheses, beat grid, bars/phrases, loudness, dynamics.
9. **Editing:** shot size, screen direction, match on action, eyeline, pacing, rhythm variation, visual hierarchy.
10. **Compositing/VFX:** premultiplication, keying, roto, tracking, displacement, glow, particles, blur, depth, color integration.
11. **Rendering:** codecs, chroma subsampling, bit rate, GOP, CFR/VFR, color tags, quality metrics, QC.

Each module needs: plain-language explanation, diagrams/examples, practical exercise, common failure modes, and a tested implementation where appropriate. No skipping fundamentals to chase flashy effects.

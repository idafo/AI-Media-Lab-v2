# Tests and validation

This directory is reserved for automated tests of the V2 pipeline and migrated modules.

Required validation layers:
- Unit tests for keyframe interpolation, coordinate transforms, alpha math, masks, and effect kernels.
- Determinism tests for seeded procedural effects.
- Timeline tests proving source in/out trimming is respected and no global speed-to-fit behavior occurs.
- Media tests for PTS/time-base handling, variable frame rate, and audio/video synchronization.
- Safety tests for render serialization, thread limits, bounded frame buffers, and explicit approval gates.
- Golden-frame tests for compositing and visual regression, with human review for artistic acceptance.

No test should launch a render unless it goes through the approved safe entry point and has explicit one-time user approval.

# V2 architecture target

## Layer boundaries

- **Media layer:** source inventory, hashes, metadata, decode adapters, PTS-preserving frame access.
- **Analysis layer:** scene boundaries, motion/action cues, tracking, audio onset/beat/phrase maps.
- **Edit decision layer:** candidate shots, source in/out selection, continuity scoring, beat-aware edit decisions.
- **Timeline layer:** deterministic shot order, timeline intervals, speed curves, transitions, audio cues.
- **Compositing layer:** coordinate transforms, alpha/masks, graph evaluation, precomps, effect nodes.
- **Render layer:** safe serialized CPU renderer initially; explicit profile/approval checks; bounded buffers.
- **QC layer:** technical checks plus human visual/audio review.
- **Knowledge layer:** source-indexed notes, reproducible recipes, evidence status, experiment history.

## Design constraints
- Keep time, geometry, color, and alpha semantics explicit in data structures.
- Preserve source PTS and distinguish source time from timeline time.
- Make effect parameters and random seeds serializable.
- Cache by source identity, frame/time, graph revision, and parameters.
- Keep analysis suggestions separate from final edit decisions.
- A render graph must not be able to launch an uncontrolled process.
- Every output should be reproducible from source IDs, timeline, settings, and engine version.

## Current migration caveat
Legacy engine and effect modules are copied for preservation and review. Their APIs, dependencies, memory behavior, and safety have not yet been comprehensively audited in V2.

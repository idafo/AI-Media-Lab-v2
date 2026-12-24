# Migration status

Source: https://github.com/idafo/AI-Media-Lab
Destination: https://github.com/idafo/AI-Media-Lab-v2

## Migrated
- Project README, AGENTS.md, specialist Codex agent prompts and config.
- Core engine: graph, keys, config, safe entry, safe worker, Windows guard.
- Reusable effect modules: pulse, streak, cinematic, deep glow, dark hit, edge rays, energy trails, light sweep, optical flares, procedural particles, saber, shine, shockwave, turbulent displacement.
- Knowledge index, template, action-driven, cinematic, CRUSH continuity/edit/sound, and Yuta reference notes.
- VFX 0.2/0.3 documentation, registry, presets, schema, design/render/QC utilities.
- CRUSH experiment plans and QC docs; action01 exam/revision docs.
- New foundations curriculum, editing pipeline specification, safe rendering policy, current priorities and migration notes.

## Intentionally not migrated
- Raw anime/reference footage and music files.
- Large binary renders, grids, screenshots and previews.
- Aborted/temporary render outputs.
- Old render entry scripts and timeline JSONs pending audit; they may encode unsafe or obsolete timing behavior.
- Notebooks pending dependency and execution-path review.

## Important
This is a selective migration, not a byte-for-byte clone. The original repository is preserved unchanged and remains the source archive. Migrated code is not automatically production-approved; review and tests are required before integration.

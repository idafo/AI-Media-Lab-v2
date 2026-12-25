# Static audit — first pass (2026-12-24)

Scope: source review of the migrated safe renderer, worker, Windows job guard, graph/keyframe engine, VFX presets, Codex config, and media preparation entry point. This was a remote static review only; no code was executed and no render was started.

## Findings and changes

### Fixed in V2
1. **Missing Action01 runtime dependencies.** `engine/safe.py` exposes Action01 presets and imports `projects.action01.revision`, but the first migration omitted `action.json`, `revision.json`, and `revision.py`. These three files are now present in V2.
2. **Missing render output directory.** The safe renderer expected `renders/` to exist before writing its temporary final output. It now creates the directory before resolving the destination path.

## Known limitations / follow-up

1. **No runtime validation yet.** The migrated Python modules have not been imported or unit-tested in a local Windows environment. Do not treat copied legacy QC records as proof that the V2 checkout passes.
2. **Legacy media preparation is deliberately disabled.** `scripts/prepare_media.py` raises `PermissionError` immediately. Its old body remains below the guard as reference material. This is safe but means the previous prepare workflow is not usable until redesigned behind an approved, non-rendering analysis interface.
3. **Setup checker is incomplete.** `scripts/check_setup.py` checks TOML/agent files and reports tool paths, but does not validate Python version, NumPy availability in the isolated worker environment, FFmpeg capabilities, or Windows job-object behavior.
4. **Safe rendering is Windows-specific.** `msvcrt`, `_winapi`, and Win32 job objects mean this renderer cannot be validated on Linux/macOS. The first actual test must be on the target Windows workstation.
5. **Effects remain legacy modules.** Their function contracts, parameter bounds, memory use, temporal stability, and visual quality still need per-effect review. VFX 0.3 registry explicitly leaves artistic review open.
6. **Action01 is shot-specific.** It depends on source clip 27 and its exact timing assumptions. Do not treat it as a general-purpose effect preset.
7. **Empty package initializers were absent in the source tree.** Python 3 namespace packages may work without them, but explicit `__init__.py` files should be considered when packaging/distribution is designed.

## Safe next steps (no rendering)
- Add a proper setup/diagnostic check for Python, NumPy, FFmpeg/FFprobe, and expected directories.
- Add unit tests for keyframe interpolation and graph composition using tiny synthetic arrays.
- Validate effect registry imports and parameter schemas without loading any user footage.
- Review the data model for source PTS, source in/out, and timeline time before writing the new edit engine.
- Keep the CPU-only, one-process, explicit-per-render approval policy unchanged.

## Current status
- Static inspection: started.
- Two migration/entry-point issues fixed.
- Runtime tests: not run.
- Render tests: not run.
- User approval for any render: not requested.

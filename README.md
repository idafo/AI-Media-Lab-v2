# AI Media Lab V2

A rebuilt, modular AMV and visual-effects research and production workspace.

## Direction

This repository is the clean continuation of the original AI Media Lab. The original repository remains untouched as the historical source and archive.

The new project prioritizes a reliable editing pipeline before adding more effects:

1. Media ingest, inspection, and normalization.
2. Foundational image/video concepts: pixels, color spaces, coordinates, alpha, masks, compositing.
3. Motion analysis and tracking.
4. Music analysis and beat mapping.
5. Footage analysis, shot selection, in/out trimming, and beat-aware timeline assembly.
6. VFX and compositing.
7. Sound design, grading, rendering, and quality control.

**Critical editing rule:** fit the edit to the footage and music by selecting and trimming suitable shots. Do not speed up entire clips merely to force them onto beats. Speed changes are deliberate creative decisions, not a timing crutch.

## Principles

- Preserve source media; generated files belong in ignored local work directories.
- Keep experiments reproducible and document their settings.
- Separate proven tools from experimental or unvalidated effects.
- Validate at preview resolution before expensive renders.
- Design for stable Windows workflows and graceful GPU failure/fallback.
- Keep visual quality, rhythm, continuity, and sound quality as first-class QC criteria.

## Repository map

- `.codex/` — specialist agent definitions and project configuration.
- `docs/` — architecture, workflow, and learning foundations.
- `knowledge/` — curated notes and source index.
- `engine/` — production engine modules.
- `effects/` — reusable VFX modules.
- `pipeline/` — planned ingest, analysis, edit planning, and timeline packages.
- `projects/` — compact reproducible experiments and test cases.
- `scripts/` — diagnostics and non-rendering utilities.
- `tests/` — automated checks.

## First setup (Windows)

1. Use Python 3.11 or newer.
2. Create and activate a project-local virtual environment.
3. Install only the core dependency: `python -m pip install -r requirements-core.txt`.
4. Run diagnostics: `python scripts/diagnose.py`.
5. Run unit tests: `python -m unittest discover -s tests -v`.

These steps do not render video. The diagnostic script checks project structure, syntax, configuration, NumPy, effect registration, and optional FFmpeg/FFprobe availability. The unit tests use tiny synthetic images only.

Do not run legacy render scripts. Any future render must go through the approved safe entry point and receive separate one-time approval.

## Status

The V2 foundation is being assembled from selected source code, agent instructions, research notes, and validated experiments from the original repository. Legacy experiments remain traceable; nothing in the old repository is deleted. Migrated effects are not production-approved merely because they exist in this repository.

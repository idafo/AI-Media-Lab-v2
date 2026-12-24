# Legacy migration map

Source repository: https://github.com/idafo/AI-Media-Lab (kept intact).

Selected content planned for V2:
- `AGENTS.md` → `AGENTS.md` (rewritten/condensed with execution safeguards).
- `.codex/agents/*.toml` → `.codex/agents/` (specialist role prompts).
- `engine/graph.py`, `engine/keys.py`, configuration and safe worker code → review before production integration.
- `effects/*.py` → reusable effect library, subject to API and safety review.
- `knowledge/notes/*.md`, `knowledge/index.json` → preserve source references and evidence status.
- `projects/vfx02`, `projects/vfx03` → retain compact schemas, presets, scripts, registries and QC notes.
- `projects/crush-test-02` → selectively preserve editing/timeline analysis; redesign timeline assembly before reuse.
- `ENGINE_AUDIT.md`, `CHECKPOINT.md`, `ROADMAP.md`, `PREPROCESSOR.md` → historical engineering context.

Not copied by default:
- Raw anime clips, music, reference videos, archives, and generated media.
- Large binary renders/previews and duplicate outputs.
- Aborted/temporary files and empty placeholders.
- Notebooks that embed media or stale execution paths until reviewed.

The legacy repo remains the full historical archive; this map is not a claim that every historical byte has been copied.

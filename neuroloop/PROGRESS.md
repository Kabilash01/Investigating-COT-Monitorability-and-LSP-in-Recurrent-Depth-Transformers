# PROGRESS

Current phase: 0 — Environment and repository check
Current milestone: M0.1 (not started; runs on the lab computer with the RTX PRO 6000)
Last updated: 2026-12-05 (no commit yet for this folder)

## Gates
| Gate | Status | Date | Evidence |
|---|---|---|---|
| G3 | — | | |
| G1 | — | | |
| G2 | — | | |
| analysis-freeze | — | | |
| confirm | LOCKED | | |

## Log (newest first)
### 2026-12-05 — Pre-Phase 0 setup (on the user's laptop; no Phase 0 work done there)
- Done:
  - `neuroloop/` (unzipped from `neuroloop_v1.1_with_CLAUDE.zip`, 89 files, identical file list) made the project root.
  - Subagents `phase-verifier` and `experiment-runner` placed in `.claude/agents/`; Section 0 item 7 added to `CLAUDE.md` (user request).
  - Created missing Section 5 items: `PROGRESS.md`, `notebooks/`, `neuroloop/viewer/` (empty package), `outputs/{data,runs,figures}` (git-ignored, not shipped in the zip).
  - Added `matplotlib` and `marimo` (unpinned) to `requirements.txt` (user approved); added `.venv/` and `__marimo__/` to `.gitignore`.
- Not in CLAUDE.md §5 but present in the archive (left untouched): `neuroloop/monitor/deploy.py`; configs `model_carry`, `model_plain`, `model_plain8`, `model_reread`, `model_xkv`, `smoke_carry`, `smoke_xkv`.
- Next: on the lab computer, start Phase 0 (M0.1) from the setup prompt. Pin the matplotlib and marimo versions once installed there.

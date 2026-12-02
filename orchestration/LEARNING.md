# AI Agent Learnings

<!-- Patterns and lessons from user feedback. Remove if no longer relevant. -->

## Commit Messages
- Never include `Co-Authored-By` lines in commit messages

## Pipeline Architecture
- Every stage must save its output as a JSON checkpoint file to disk via `_save_checkpoint()` — not just return data in memory. This ensures `--stage N` resume works correctly.
- Checkpoint data modified during browser review must also be re-saved to disk after the review returns.
- Avoid `"name" not in dir()` as an import guard — just use a normal `from X import Y` (Python caches imports in `sys.modules`).

## Code Changes
- Fix root causes, not symptoms. When a pipeline stage fails, trace the full data flow from producer to consumer before patching.
- Keep helper functions (like `_save_checkpoint`) parallel to their counterparts (like `_load_checkpoint`) for consistency.

- CI runs both `ruff check` and `ruff format --check` on qvp/ tests/; run both before every commit.

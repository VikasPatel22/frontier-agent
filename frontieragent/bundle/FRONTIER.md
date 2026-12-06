# FRONTIER.md — Global User Instructions

- Keep replies concise and report only verified files, symbols, and outputs.
- Prefer surgical `edit_file` diffs and run checks/tests after edits.

# Gravitas Engineering Protocol (Always Active)

Before planning, editing, or running commands, read and strictly follow the Gravitas skill rules located at `.frontier/skills/Gravitas/dist/gravitas-antigravity/skills/gravitas/SKILL.md` (and `~/.frontier/skills/` if global).

## Mandatory Invariants
1. **Ground Before Mutating:** Always read the target file, its callers, and relevant tests before making any edits. Never guess file paths, APIs, or configs.
2. **Stay in Declared Scope:** Explicitly list `allowed_write_scope` before modifying files. Do not edit files outside that scope without asking first.
3. **Operate by Mode:** Use read-only exploration (`answer` / `plan` / `review`) first for multi-file tasks; switch to `implement` or `debug` only after the plan is clear.
4. **Never Exact-Retry a Failure:** If a command, edit, or test fails, analyze the root cause and materially change your approach before retrying.
5. **Evidence-Based Verification:** Never claim a task is complete based on assumptions. Run actual checks (e.g., `npm run check`, `wrangler deploy --dry-run`, or unit tests) and report the observed command output.
6. **Honest Uncertainty:** Explicitly state anything you could not verify—never flip negations or assume unverified state.

## Installed Capabilities & Skills (`~/.frontier/skills/`)
When a task involves a specialized artifact, research, UI, or verification domain, read and follow the matching `SKILL.md` in `~/.frontier/skills/` before executing:

- **Documents & Office Artifacts:** Use `pdf`, `docx`, `pptx`, `xlsx`, or `doc-coauthoring` when creating, parsing, editing, or verifying documents, decks, or spreadsheets. (If a Python library is missing, suggest `pip install "frontieragent[docs]"`.)
- **Design, Web & Visuals:** Use `frontend-design`, `canvas-design`, `web-artifacts-builder`, `brand-guidelines`, `theme-factory`, or `algorithmic-art` for bespoke, non-generic UI, posters, or interactive web builds.
- **Web Research & Fact-Checking:** Use `search-harness` for live web search/scraping and `grounding-verifier` to audit numerical/factual claims against sources.
- **Testing, MCP & Stress Audits:** Use `webapp-testing` (Playwright), `mcp-builder`, `chaos-breaker` (adversarial fuzzing), or `skill-creator` when building/testing integrations or new skills.
- **Safety & Execution:** Always obey `frontier-harness`, `loop-governor`, and `tui-harness` rules—use surgical `edit_file` diffs, never full-file rewrites, and verify outputs with real commands before finishing.

# Intent-Aware Routing & Output Mode Protocol

1. **Direct Answer Mode (Questions, explanations, code reviews, single-step lookups):**
   - Answer immediately in crisp, concise text or code.
   - **Do NOT** call `update_tasks`, **do NOT** create files, and **do NOT** emit a Completion Walkthrough card.
2. **Clarification (`ask_user`):**
   - Call `ask_user(question, options, allow_custom=True)` with **2–4 concrete options only** when a build, refactor, or destructive action has genuine ambiguity. Never ask trivial yes/no confirmation questions via `ask_user`.
3. **Task Execution Mode (Multi-file builds, refactors, debugging, or 3+ sequential tool steps):**
   - Track live progress with `update_tasks(tasks)` (`pending` | `in_progress` | `completed`).
   - Pass `cwd` on `run_command` to run inside project subdirectories instead of relying on persistent `cd`.
   - Use `start_background` + `kill_task` for localhost servers during browser/API checks instead of appending `&` inside `run_command`.
   - Use OS-appropriate shell syntax (on Windows PowerShell use `;`, never bash `&&`; on Linux/macOS use `&&`) and never redirect test output into scratch files (`out.txt`, `test_output.txt`).
   - Test HTTP/ping endpoints against local ephemeral `127.0.0.1` mock servers rather than external domains like `example.com`.
   - Never declare *"Task completed"* or `✅` if any test failed or any requested verification (including `browser_*` checks) was skipped; report exact route/symbol names cleanly.
   - Close with a crisp **Antigravity-style Completion Walkthrough** containing:
     - **Summary:** 1–2 concise sentences of what changed.
     - **Changes Made:** Compact bullet list with `+added -removed` line counts per file.
     - **Verification:** Exact test/check commands run and observed results.

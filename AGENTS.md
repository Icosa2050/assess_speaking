# Repository Instructions

## Branch And Worktree Policy

- This repository may be used either from the main checkout or from a linked git worktree.
- Codex.app must not assume that working in the main checkout is forbidden.
- Default behavior: use the current checkout the user opened in Codex.app.
- Only switch to a separate worktree when the user explicitly asks for one or when task isolation is clearly necessary.
- If the user provides a specific worktree path, use that path for all commands until the user changes it.
- Do not block or warn merely because the current checkout is the main repository directory.

## Safety

- Never create, delete, or switch branches/worktrees unless the user asks.
- Treat existing uncommitted changes as user-owned unless the task clearly depends on them.
- Prefer small, local edits and verification over workflow advice.

## Delivery Focus And Future Server Support

- User decision recorded on 2026-10-05: the current delivery focus is the macOS DMG.
- A server version is planned for the future. Preserve valuable server/backend methods and tests while working on DMG delivery.
- Fix stale mocks and isolate server lifecycle side effects in unit tests. Keep real server coverage in bounded integration tests rather than deleting it to make PR checks pass.
- PR checks must have explicit time limits and useful diagnostics for hangs.

## Verification And Blocker Triage

- When asked what is blocking, run or explicitly verify both the backend and the frontend before reporting status.
- Frontend baseline: run `npm --prefix frontend test`, `npm --prefix frontend run typecheck`, and a localhost Vite smoke when browser/UI behavior is in scope.
- Backend baseline: use `./scripts/run_tests.sh` (equivalent to `./scripts/python.sh -m pytest`) for focused backend/API tests and a localhost `/v1/health` smoke when runtime behavior is in scope.
- If browser or screenshot automation is reported blocked, rerun the smallest relevant Playwright or Browser probe and record the exact command, date, and error.

## npm Dependency Safety

For any change touching `frontend/package.json`, npm lockfiles, install scripts, or JS/TS build tooling:

- Prefer native APIs and existing internal utilities over new npm packages.
- Do not add or update npm dependencies casually.
- Follow `docs/security/npm-dependency-policy.md` before approving the change.
- Use locked, reproducible installs (`npm ci`) and inspect lockfile diffs.
- Treat install lifecycle scripts, git/tarball dependencies, new maintainers, large transitive trees, and recently published versions as supply-chain risk.
- CI dependency installation must not run with write tokens, cloud credentials, SSH keys, or broad GitHub permissions.

## Python Environment

- Use the checkout-local virtual environment at `.venv` (repo root of the current checkout or worktree) for Python commands, tests, and tooling. Do not point at another checkout's `.venv` or any absolute machine-specific path.
- Run Python through `./scripts/python.sh` (it execs `.venv/bin/python`) and tests through `./scripts/run_tests.sh`, instead of the system `python3`. Activating `.venv` (`source .venv/bin/activate`) is also fine.
- If `.venv` is missing or stale (`./scripts/python.sh` exits with "was not found"), bootstrap it from the repo root with `./scripts/setup_env.sh .venv` (needs Python 3.11+; override with `PYTHON_BIN=...`), then rerun the command. Each new worktree needs its own bootstrap because `.venv/` is gitignored.

## Standing Claude CLI Review Approval

- The user explicitly approved Claude CLI reviews on 2026-09-29 and stated that Claude CLI review is always approved.
- For code reviews, sending selected repository source files, diffs, tests, and relevant project documentation to Claude through the logged-in CLI is authorized. Do not ask for renewed permission for each review or exact code bundle.
- This approval covers review input; it does not authorize sending credentials, unrelated personal files, recordings, or learner reports, nor does it authorize unrelated external actions.

## CodeRabbit

- Use the CodeRabbit CLI when the user asks for an AI code review of local changes.
- Common commands: `coderabbit review`, `coderabbit review --plain`, `coderabbit review --agent`, `coderabbit auth login`, and `coderabbit stats`.
- Use `coderabbit review --agent` when structured findings are useful for agent follow-up, and `coderabbit review --plain` when the user wants a plain-text review of all local changes.
- Use `coderabbit feedback <message...>` to send quick feedback about a CodeRabbit review.

## UX Optimization

- When the user asks for UX/UI optimization, flow improvements, screen redesign, or design exploration, prefer the configured `stitch` MCP server before falling back to generic suggestions.
- Keep Stitch-driven proposals grounded in the current product structure and user flow unless the user explicitly asks for a broader redesign.

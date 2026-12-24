# CLAUDE.md

Algorithmic trading engine for crypto perpetual futures (Binance USDT-M; Ethereal DEX later) on NautilusTrader (Rust core): strategy DSL → two-tier backtesting (screening + validation) → overfitting gates → paper → live. FastAPI backend (`vibe_quant/`) + React SPA (`frontend/`). [`SPEC.md`](SPEC.md) is the authoritative spec; when another doc disagrees, SPEC.md wins.

## Goal and priorities

**Goal:** find crypto-perp strategies with a real, repeatable edge and trade them safely — paper first, live only with the user's explicit approval. The product is trustworthy evidence: a strategy that looks great is a bug until the gates, validation and paper agree.

**State:** SPEC phases 1–8 are built (data layer, DSL, screening/validation, overfitting gates, React dashboard, paper trading with alerts, Ethereal client, GA discovery) plus a Reddit research pipeline. Research verdicts and what was already tried and rejected: [`docs/discovery-journal.md`](docs/discovery-journal.md). Current work: engine fidelity, research-loop speed, honest gates.

**When goals conflict, earlier wins:**
1. **Honest numbers** — no look-ahead; screening, validation and paper fill the same way; gates fail closed; exactness proofs stay bit-identical unless a comparability break is declared.
2. **Money safety** — paper/live changes need a risk check and the user's explicit approval.
3. **Research-loop speed** — faster backtests, discovery and agent rounds compound.
4. Features and UI polish.

**Operator:** one person (the user); agents write most of the code. The user values fast iteration, bit-identical proofs, honest failure reports and a git history that explains decisions.

## Vocabulary

Domain terms (screening, validation, champion, gate, eval windows, exactness proof, comparability break, …) live in [`GLOSSARY.md`](GLOSSARY.md). Read it before naming a concept or writing docs/UI text; use its canonical words and qualify the overloaded ones it lists (window, run, session, seed, gate, validation).

## This file

Always-loaded rules, commands and gotchas for every agent here. When something surprises you, or you fail at it twice, tell the developer and add one line (with the check that catches it) — here if every task needs it, otherwise in the matching `docs/claude/` file. `AGENTS.md` only points here.

## Read before you touch

| Before you… | Read |
|---|---|
| write or change code that builds/runs a NautilusTrader engine or node (runners, paper node, fill/latency models, data configs, generated strategies) | [`docs/claude/nautilus-gotchas.md`](docs/claude/nautilus-gotchas.md) |
| run discovery, interpret or compare its results, or change discovery, fitness or gates | [`docs/claude/discovery.md`](docs/claude/discovery.md) |
| start servers, check UI, or run the Playwright spec | [`docs/claude/ui-testing.md`](docs/claude/ui-testing.md) |
| add an indicator | [`vibe_quant/dsl/plugins/README.md`](vibe_quant/dsl/plugins/README.md) |
| run a multi-agent job | `orchestrate` skill + [`docs/orchestration/README.md`](docs/orchestration/README.md) |
| investigate slow runs or indicators | `perf-profiling` skill |
| change screening/validation fills or costs, liquidation, sizing, the margin limit or their launch params | [`docs/claude/engine-modes.md`](docs/claude/engine-modes.md) |
| use beads beyond the basics below | [`docs/claude/beads.md`](docs/claude/beads.md) |
| run mutants or E2E, measure test time, or quote a timing | [`docs/claude/agent-speed.md`](docs/claude/agent-speed.md) |
| run a retrospective | [`docs/claude/retro-sources.md`](docs/claude/retro-sources.md) |

## Working principles

Bias toward caution over speed on money paths; use judgment on trivial tasks.

1. **Think before coding.** State assumptions; when uncertain, ask. When a request has several readings, present them instead of picking one silently; when a simpler approach exists, say so and push back when warranted. Ask in plain words: one real example (coin, time, numbers), options with their everyday consequence, your recommendation, a one-line summary of what you need (format: `orchestrate` skill § Asking the user).
2. **Simplicity first.** Write the minimum code that solves the asked problem, following existing patterns (plugins, `StateManager`, runner seams). No speculative options, no single-use abstractions, no handling for impossible cases. Test: would a senior engineer call this overcomplicated?
3. **Surgical changes.** Every changed line traces to the request. Match the surrounding style; remove what your change orphaned; mention (don't delete) pre-existing dead code.
4. **Goal-driven execution.** Turn the task into a check that goes red first: a failing test, an exactness drift, a reproduced bug. For multi-step work, write a short plan with a check per step, and persist intermediate results (bead notes, `data/swarm/<job>/` ledger, files) so an interrupted session can resume.
5. **Verify the kill-zone hardest.** Mistakes that stay invisible for weeks get an independent check: fill timing and look-ahead, metric math (Sharpe/PF/drawdown/fitness), overfitting gates (they fail closed), DSL codegen, DB writes, anything that places orders.
6. **Mark uncertainty inline.** State verified claims plainly; prefix the rest with `Likely:` (+ evidence) or `Assuming:` (+ what breaks if wrong). A guess never reads as fact.
7. **Verify library claims at the source.** For NautilusTrader, pandas-ta-classic, FastAPI or frontend library behaviour, versions and best practices, check the installed source (`.venv/lib/python3.13/site-packages/...`, `node_modules/`) or official docs/web search before asserting — NT changes between minors.
8. **Label performance and money numbers.** Perf claims are MEASURED (command + output) or EYEBALLED; predict the expected number before measuring. Metrics are copied verbatim from tool output, never rounded or recalled. Runs over ~5 min get an ETA at launch; every status update repeats elapsed / ETA.

## Implementation guardrails

- **Documentation:** create `.md` files for a task only when asked. Gotchas go into this file or the matching `docs/claude/` file; research results into `docs/discovery-journal.md`; project facts into `bd remember`.
- **Private results (user, 2026-11-10; the GitHub repo is PUBLIC):** a profitable-looking setting's parameters and per-coin results go only to gitignored stores (`data/research/`, the state DB). The journal, commits, board posts and bead text carry counts and verdicts, never a winner's params with its coins. Check: `git check-ignore <path>` before writing results.
- **Env & secrets:** a new env var goes into `.env.example` in the same change; secrets only from env (Binance, Ethereal, Telegram).
- **Tests prove outcomes:** assert the product result (a trade filled at the right price, a run ending `completed`, a gate rejecting), not just a status code or "no exception". Test at a module's edges, one test per real risk; never pin internal call order or config/field order. No dedicated test for a function with cognitive complexity ≤ 5 (`scripts/agents/cccc.sh <file> --table`): cover it through its caller, unless it holds a regex or SQL, is kill-zone code (principle 5) or money math (sizing, fees, funding, liquidation). The gate's `simple-tests` check FAILs a new one; keep it only with `@pytest.mark.simple_target(reason=...)`. Mutants (`mutate.py`, ≤ 2) are optional, only for kill-zone or money code `exactness_239.py` does not cover. Agent tooling (`scripts/agents/`) is not production: test only data/secret/git safety, gate fail-closed, the proof scripts (exactness, goldens) and one smoke test per entry point. Name tests and test files by feature; dates, bead ids and review-finding ids belong in commit messages.
- **Flake or regression:** rerun the failing test alone (`pytest path::test_id`, then its file) before calling it flaky; a failure that reproduces alone is a regression.

## Finishing a task

1. Targeted tests for the changed modules plus every module that imports a changed symbol (`rg` the import).
2. `ruff check && mypy` → 0 errors.
3. Changed anything under `vibe_quant/` that can move numbers (screening, validation, discovery, dsl, overfitting, data) → `exactness_239.py` IDENTICAL (see Verification rules).
4. UI or UI-visible API change → check it on screen ([`docs/claude/ui-testing.md`](docs/claude/ui-testing.md)) and regenerate the orval client if the OpenAPI schema changed.
5. Full suite once per job, at integration (`swarm-check.sh --full`, run by the verifier); a maker's gate runs only the affected tests.
6. Commit per [Commit messages](#commit-messages); push as part of [Session completion](#issue-tracking-beads).

Coverage axes — check which ones the change crosses and verify each side:
- **Engine tier:** screening vs validation (different fill paths; discovery = screening code path).
- **Symbols:** single vs multi-symbol (fill release is per instrument).
- **Timeframe:** 4h/1d vs 1m (different defaults, data volume, bootstrap floors).
- **Discovery windows:** `eval_windows` 1 vs >1 (worst-of-N metrics).
- **Frontend ↔ API:** generated client in `frontend/src/api/generated/` matches the backend schema.

## Commands

`uv` + Python 3.13 (`uv pip install -e .`); `pnpm` for the frontend. `uv.lock` is tracked: a dependency change commits `pyproject.toml` and `uv.lock` together (`uv lock --check` passes). Lint and types are at a **zero baseline** (since 2026-07-09): any `ruff`/`mypy` error you see comes from current work.

| Task | Command |
|---|---|
| Tests (targeted / full ≈ 2 min) | `.venv/bin/python -m pytest tests/unit/test_x.py -q` / `... tests/unit -q -n auto --dist worksteal -m "not timing"` then `... tests/unit -m timing` (serial; ≈ 10 min serial without `-n`) |
| Lint / types | `.venv/bin/ruff check` / `.venv/bin/mypy` |
| Exactness proof (≈ 6 s) | `.venv/bin/python scripts/agents/exactness_239.py [--validation-multi]` |
| Carry backtest / research report | `.venv/bin/python -m vibe_quant.portfolio run\|evaluate ...` (flags and timings: [`docs/claude/engine-modes.md`](docs/claude/engine-modes.md#carry-funding-carry-portfolio-commands)) |
| Carry exactness proof (≈ 4.5 s) | `.venv/bin/python scripts/agents/exactness_carry.py` |
| Pre-review gate (PASS cached per tree; affected tests only, `--full` = whole suite + timing, `--list-tests` = print the selection) | `scripts/agents/swarm-check.sh <worktree> --scope '<glob>,<glob>' [--no-cache] [--full]` (one comma-separated arg) |
| Backend | `.venv/bin/uvicorn "vibe_quant.api.app:create_app" --factory --port 8000` |
| Frontend dev / build / unit | `cd frontend && pnpm dev` / `pnpm build` / `pnpm vitest run` |
| E2E (against ui-check stack) | `scripts/agents/e2e.sh <worktree>` (boots the stack, runs all specs, always tears down; `... <worktree> e2e/<file>` to filter) |
| Extraction worker | `.venv/bin/vibe-quant extraction-worker` (run beside the backend so re-extractions progress) |
| Throwaway UI stack | `scripts/agents/ui-check.sh up\|down <worktree>` (backend :8001 + Vite :5188 on a DB copy) |
| Worktree for a task | `scripts/agents/worktree.sh <slug> [base] [--private-node-modules]` |
| Rebuild catalog | `.venv/bin/python -m vibe_quant.data rebuild --from-archive` |
| Funding intervals (refresh) | `.venv/bin/python -m vibe_quant.data funding-intervals [--symbols BTCUSDT,ETHUSDT,...]` (Binance Vision `funding_interval_hours` into the archive's `raw_funding_intervals`; defaults to all supported symbols) |

**Worktrees import the main checkout's code** (the editable install points at it): run worktree code as `PYTHONPATH=$PWD .venv/bin/python -m ...`. Create worktrees with `scripts/agents/worktree.sh` — it links `data/catalog` + `data/archive` (a bare `git worktree add` lacks them and 8 research tests fail). `pnpm install` in a worktree writes through the shared `node_modules` symlink; pass `--private-node-modules` when deps change.

## Agent speed rules

Timings, mutant caps, E2E and test-time rules: [`docs/claude/agent-speed.md`](docs/claude/agent-speed.md).
- **Gate once per round:** `swarm-check.sh` runs one-hop tests (direct importers + by-path/string references + policy tests; `--list-tests` prints them; `--full` catches the rest); run it once, last, after targeted tests + ruff + mypy are green. On FAIL read the LOG it prints, re-run only the failing test, then the gate once more. Never run `pytest tests/unit` yourself.
- **Fewer, fatter turns:** batch every independent read, grep and test run in one turn; read whole functions; chain shell checks with `&&`; track work in beads, not todo lists.
- **Keep proofs short:** unit tests and `exactness_239.py`; a live discovery check uses pop 4–6, 1–2 gens, a 2–3 month window.

## Shell

- Search with `rg` (ripgrep); `rg -g '*.tsx'` (there is no `--type tsx`). Outside Claude's shell `grep`/`find` are BSD (`grep -rn` 46× slower, `find .` 3.5 s): list files with `rg --files` or `git ls-files`. Line range of a big file: `sed -n '1000,1100p;1100q'` (stops reading; 45× faster on a 150 MB log). Read whole functions once, not the same file again.
- Quote globs and paren paths (`-g '*.tsx'`, `'frontend/src/routes/(app)/…'`): unquoted, zsh expands them against the cwd (agent shells pass an unmatched glob through, `~/.zshenv`).
- `git stash pop` restores edits but not the index (only new files stay staged): re-run `git add` and check `git diff --cached --stat` before committing.
- Keep exit codes visible: `cmd >/tmp/log 2>&1; echo "EXIT=$?"` (zsh uses lowercase `$pipestatus`). Trust the `ruff`/`mypy`/`pytest` exit code over editor diagnostics mid-refactor.
- zsh: `status` is read-only (use `st`/`run_status`); unquoted variables don't word-split (`$CMD args` fails — use `bash -c` or a function for loops over `set -- $row`).
- Wait on conditions (Monitor, `run_in_background`, `until` loops), not fixed `sleep`; wait on a pid (`while kill -0 <pid>`). Foreground calls are cut at 600 s: run longer ones (full gate, suite) with `run_in_background` into a log, then `until rg -q '^GATE (PASS|FAIL)' <log>; do sleep 10; done`, repeated until it returns.
- macOS tools are BSD: `sed -i ''`, no `timeout` builtin (`~/.local/bin/timeout` shim); prefer the Edit tool for multi-line edits. In zsh, single-quote `'$[0]'` (double quotes make it arithmetic).
- zsh: a bare `echo =====` is an error (`=word` expansion) and kills the rest of a `&&` chain; print separators with `printf '%s\n' '--'`.
- Board down (a `vb` or `bus.py` call says unreachable) → `scripts/agents/board-up.sh`; check: `scripts/agents/bin/vb whoami`.

## SQLite (state DB)

`data/state/vibe_quant.db`; override with `VIBE_QUANT_DB` at backend start (every job subprocess inherits it; there is no runtime DB switch). Every connection sets `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;` (`StateManager` does this).

- **Opening the DB runs schema migrations.** `tests/conftest.py` pins `VIBE_QUANT_DB` to a temp file; keep that guard. Scratch scripts against the real DB use `sqlite3.connect('file:data/state/vibe_quant.db?mode=ro', uri=True)`; the CLI needs `sqlite3 -readonly <path>` (a `file:...?mode=ro` argument fails with error 14).
- A missing `system_state` row is re-created **ENGAGED** (`kill-switch record was missing; re-created engaged`), never unlocked — only a brand-new DB starts unlocked; paper reads the kill switch on a background thread, never on the trading loop.
- Discovery runs live in `backtest_runs` with `run_mode='discovery'` (there is no `discovery_runs` table). Screening metrics live in `sweep_results` (one row per candidate; `mtm_*` = daily mark-to-market stats); `backtest_results` holds discovery and validation runs, ONE row per run (re-runs replace result + trades); its `notes` column is machine JSON (discovery payload, `data_window`, funding, consistency, `dsr_trials`) and user text lives in `user_notes`.
- `StateManager` shares one connection across threads: reads used from worker/API threads take `_write_lock` (an unlocked read caused `sqlite3.InterfaceError`; bead `vibe-quant-jfxsr` covers the rest).

## Architecture

```
Strategy DSL (YAML) → Screening (NT simplified, parallel) → Overfitting gates → Validation (NT full fidelity) → Paper → Live
```

One engine (NautilusTrader), two modes (screening, validation); fills, liquidation, sizing, margin limit and launch parameters: [`docs/claude/engine-modes.md`](docs/claude/engine-modes.md).

[Layers](docs/architecture.md). Key paths: DB schema `vibe_quant/db/schema.py` · DSL types `vibe_quant/dsl/schema.py` (frontend mirror `frontend/src/components/strategies/editor/types.ts`) · theme `frontend/src/index.css` · runtime data `data/{archive,catalog,state}` (gitignored) · per-run logs `logs/{discovery|validation|screening}_<run_id>_*.log`.

## Conventions

- **License:** MIT project. NautilusTrader (LGPL-3.0) is an unmodified library dependency — never modify, vendor or copy NT source; keep custom code in `vibe_quant/`. Avoid AGPL dependencies. NT is pinned to one minor (`pyproject.toml`); test before bumping.
- **Indicators:** prefer NautilusTrader built-ins (Rust); fall back to `pandas-ta-classic` — never the original `pandas-ta` (compromised maintainership). Custom indicators are plugins in `vibe_quant/dsl/plugins/`.
- **Data:** raw downloads are archived to SQLite (`data/archive/`, append-only) before processing into the ParquetDataCatalog; the catalog is rebuildable from the archive.
- **Frontend API hooks are generated by orval** (`frontend/src/api/generated/`): regenerate by dumping `openapi.json` (`PYTHONPATH=$PWD .venv/bin/python -c "import json; from vibe_quant.api.app import create_app; f=open('frontend/openapi.json','w'); json.dump(create_app().openapi(), f, indent=2); f.write('\n')"`; the trailing newline matters) + `cd frontend && pnpm generate-api`, never hand-edit.

## Verification rules

Valid proofs that a change preserved correctness:
- **Fixed-strategy eval** (`scripts/agents/exactness_239.py`): strategy 239, BTCUSDT 2024-01-01..2026-03-17. The script asserts the pinned screening numbers (sharpe, trades, return, PF, max DD), and the validation ones single-symbol and BTCUSDT+ETHUSDT (`--validation-multi`, symbol-order-invariant). Any drift is a regression unless the change is a declared comparability break; re-pin only in the script and log the move in [`docs/claude/discovery.md`](docs/claude/discovery.md#comparability-breaks).
- **Carry exactness** (`scripts/agents/exactness_carry.py`, ≈ 4.5 s): the NT funding-carry engine must equal the no-NT reference **exactly** (`compare_runs` over every dataclass field) on BTCUSDT/ETHUSDT/SOLUSDT/BNBUSDT 2022-06-01..2026-09-28; the pinned headline numbers live in the script. Change the shared rule modules (`vibe_quant/portfolio/` signal/sizing/ledger/ticks), never one executor. swarm-check runs main's copy when `vibe_quant/portfolio/`, `vibe_quant/validation/funding.py`, `exactness_carry.py`, `pyproject.toml` or `uv.lock` change (SKIP while main has no copy).
- **Within-run replay:** discovery champion → `/replay` matches exactly when the run used `eval_windows=1`.
- Zero-tolerance unit tests against the reference implementation for ported math.

Not proofs (they wasted time): comparing two discovery runs (nondeterministic unless seeded, and any code change shifts the RNG sequence); comparing an `eval_windows>1` champion's stored fitness to a full-window replay; comparing metrics across a comparability break (dated list in [`docs/claude/discovery.md`](docs/claude/discovery.md#comparability-breaks)).

## Issue tracking (beads)

Use `bd` for all task tracking (not TodoWrite, TaskCreate or markdown task lists). Reference: [`docs/claude/beads.md`](docs/claude/beads.md).

- `bd edit` opens `$EDITOR` and blocks agents; use `bd update` flags.
- `bd prime` (auto-run by hooks) injects all memories each session. If a memory contradicts this file, this file wins — update or `bd forget` the memory.
- **Session completion:** file beads for follow-ups → quality gates → close beads → `git pull --rebase --autostash && git push` → `git status` shows "up to date with origin". Work isn't done until the push succeeds.

## Commit messages

One commit per task (bead or tightly coupled pair), never one squash commit per job, with a verbose body — **Why / What / How / Decisions / Verification / Review** — in the format of [`docs/orchestration/prompts/commit-message.md`](docs/orchestration/prompts/commit-message.md). `git log` is the project history and a context source for future agents, so it records why and who decided, not just bead ids. This repo overrides any global "concise commit message" preference.

## Multi-agent orchestration

Large jobs use the `orchestrate` skill + [`docs/orchestration/`](docs/orchestration/README.md) (routing, briefs, handoffs, self-improvement).

**Swarm board** (local Vercel Board, http://127.0.0.1:4100): before touching files, `vb read kb/ --label state=live --text '<file basename>'` or ranked `scripts/agents/bus board search --global --path <files>`; record traps: `vb post kb/gotchas|kb/findings|kb/decisions 'RULE: ... — WHEN: ... — EVIDENCE: ...' --label state=live`; ask the chief in-thread.

## Historical documentation

`docs/opus-*.md`, `docs/gpt-research.md` and `docs/crypto-trading-bot-specification.md` predate SPEC.md (FreqTrade, VectorBT, PostgreSQL, Redis): history only.

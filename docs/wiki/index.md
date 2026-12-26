# Chief wiki — index

Historical record kept by the chief-of-staff session (started 2026-11-05). Every claim is dated; claims about code cite a commit. Pages never describe "now". Rules for agents live in CLAUDE.md, `docs/claude/`, the swarm board and `bd remember`; this wiki holds decisions, history and the reasons behind them.

## Problems and subsystems
- [test-suite-speed.md](test-suite-speed.md) — dated measurements and goals for the tests/unit wall time; what moved it

## Jobs
- [job-2026-11-29-bnb-exit-trend.md](job-2026-11-29-bnb-exit-trend.md) — BNB fee default everywhere, paper exit fixes, trend test clmmc.10
- [job-2026-11-22-edge.md](job-2026-11-22-edge.md) — epic clmmc (edge-finding overhaul, 16 children): waves, rulings
- [job-2026-11-21-bugs6.md](job-2026-11-21-bugs6.md) — bug/perf/tooling beads; opspt paper guard (8 fix rounds); approval-prompt fix
- [job-2026-11-20-testspeed.md](job-2026-11-20-testspeed.md) — cccc test rule, test prune, fast gate, parity removed
- [job-2026-11-20-board.md](job-2026-11-20-board.md) — bus -> local Vercel Board cutover
- [job-2026-11-19-deferred5.md](job-2026-11-19-deferred5.md) — the five beads freed 2026-11-19; Opus makers, Sol 6.2 reviews
- [job-2026-11-18-paper-warmup.md](job-2026-11-18-paper-warmup.md) — paper indicator warm-up (3g81l): research, design-review BLOCK, 1e-9 parity, refusals
- [job-2026-11-17-tvp-liq.md](job-2026-11-17-tvp-liq.md) — TV-port follow-ups + one liquidation formula; declared ulp break; land incident
- [job-2026-11-08-tv-ports.md](job-2026-11-08-tv-ports.md) — 16 TradingView ports, 2026 test verdicts, job retro
- [job-2026-11-06-backlog.md](job-2026-11-06-backlog.md) — leftover beads 2026-11-06; gate speed follow-ups

## Decisions
- [decision-2026-11-05-prune2-scope.md](decision-2026-11-05-prune2-scope.md) — prune job: wall time first, rename later, wiki here

## Machine
- [machine-setup.md](machine-setup.md) — host facts that change tool speed (git shim, cores), dated

## Retros
- [retro-2026-11-27.md](retro-2026-11-27.md) — 3 weeks scored against retros 11-06 and 11-08: held, recurred, fixes
- [retro-2026-11-06-prune2.md](retro-2026-11-06-prune2.md) — job 20261105-prune2 scored against retro 2026-11-05: held, recurred, new

## User
- [user-preferences.md](user-preferences.md) — dated statements of what the user wants, verbatim where possible

## Environment (agent tooling)
- [env-gaps.md](env-gaps.md) — gaps in the swarm tooling found while working, and what was done about them
- [routing-observations.md](routing-observations.md) — which model did well or badly at which task, dated, evidence for routing changes

## Lint 2026-12-26 open items
Judgement calls the monthly lint (2026-12-26, main 995c6f38) did not resolve:
- No pages for jobs after 2026-11-29: data/swarm/20261127-grind and 20261225-wmltk exist; December work (beads 1k1gd, fgha6, 5qloy) is recorded only in commits.
- [job-2026-11-22-edge.md](job-2026-11-22-edge.md) stops at 2026-11-22 22:10; landings of clmmc.2/.5/.14/.17 and children .18..34 are in no page.
- [routing-observations.md](routing-observations.md) 2026-11-05 `maker-money` -> Sonnet: models.json still lists maker-money = sonnet, opus-high at 995c6f38, while job 20261129 says "Sonnet is off"; whether the Sonnet route is on is not recorded.
- [job-2026-11-18-paper-warmup.md](job-2026-11-18-paper-warmup.md): whether the 6 paper refusals (VIDYA, ADAPTIVE_RSI, ADX>16) cleared after d42m5 is not recorded.
- [user-preferences.md](user-preferences.md) 2026-11-19 Ethereal reading ("no Ethereal work for now") still unchecked against SPEC/CLAUDE.md "Ethereal DEX later".
- [env-gaps.md](env-gaps.md) candidates with no bead and no owner (suite timing script, operator template, review-task agent path, design-review template, frontend mutants, scratchpad exemption): file beads or mark won't-do? Mutants are optional since 2026-11-20.
- No lint commit for the first scheduled run (2026-12-17) was found; this is the first recorded lint.

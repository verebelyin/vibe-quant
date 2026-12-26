# Model routing observations (dated)

Routing source: docs/orchestration/models.json (`models.py route <role>`). This page records outcomes that may justify a routing change; the change itself needs evidence from >= 2 jobs.

- 2026-11-05, job 20261105-prune2: DeepSeek V4.1 Flash makers, first 2 reviewed lanes both BLOCKed by the GPT full reviewer:
  - lane C (paper tests): speed fixture copied a production helper (`wait_future`) -> a timeout mutant went base=KILLED head=SURVIVED (handoff rev-spdpaper-1.md).
  - lane G (slow-test guard, new gate feature): 5 blockers, 4 of them fail-open paths (missing junit, failed rerun, deletion-only hunk, unbounded reruns) + its own 11.92 s test (handoff rev-spdguard-1.md).
  - Both went to Sonnet fixers (impl-spdpaper-2, impl-spdguard-2).
  - lane B (engine/indicator, money): BLOCK too — a fixture with constant taker fraction lost a look-ahead mutant kill, and a funding e2e row was deleted after the chief's "no spec/e2e deletions" ruling (handoff rev-spdeng-1.md).
  - Lanes A1, A2 (tooling tests, reviewer-lite): SHOULD-FIX only. Score 2026-11-05: DeepSeek 3 of 3 money/gate lanes BLOCKed; 0 of 2 tooling-test lanes BLOCKed.
  - Hypothesis (unconfirmed): new gate/check features (fail-closed logic) should route to Sonnet `implementer` directly; DeepSeek stays on bulk test edits with clear mechanical targets. Superseded on 2026-11-05 by the user's 3=A line below.

Related: [env-gaps.md](env-gaps.md), [test-suite-speed.md](test-suite-speed.md).
- 2026-11-05: user decided (3=A) after the score above: new route `maker-money` -> Sonnet for money, metric and gate code (job branch c42d2399, lands with job 20261105-prune2). DeepSeek stays `maker` for tooling and bulk test edits. Supersedes the "hypothesis (unconfirmed)" line above.
- 2026-11-06 (retro): Sonnet-built gate lanes in the same job were BLOCKed too: SLOTS 4 findings (SIGTERM cleanup, pid reuse, explicit gates invisible, race), CACHE 2 (unrelated-history behaviour change, 1 s test). Severity differs: DeepSeek blocks were lost mutant kills / fail-open checks; Sonnet blocks were lifecycle edge cases and a rare behaviour change. Reviewer GPT-6.1 sol caught all of them; review stays mandatory whatever the maker.
- 2026-11-06, [job 20261106-backlog](job-2026-11-06-backlog.md) (7 lanes, main 223147f4): GPT-6.1 sol reviewer verdicts: BLOCK 5 (slowguard Sonnet, emitfstr DeepSeek, atrform DeepSeek, ruletest Sonnet, t3hist DeepSeek), SHOULD-FIX 1 (chiefux DeepSeek); Haiku reviewer-lite PASS 1 (papertests Sonnet, test-only). Every BLOCK was a real bug with a runnable repro (unicode byte offsets mutating inside f-string fields; ATR sizing dropped on sweep->validation; failed NT run exiting 0 with zero metrics; ~/.t3 overwrite; slow-guard escapes across trivia). Block rate by maker: DeepSeek 3/4, Sonnet 2/3 — no routing change indicated; review stays mandatory.
- 2026-11-06: GPT reviewer filed findings under `claims:` instead of `open:` twice (rev-chiefux-1, rev-ruletest-1); mkbrief --prior-from copied only open: -> fixer missed SF2. Fixed on job branch cffad7a8 (graded claims carried).
- 2026-11-17, job 20261117-tvp-liq: Sonnet maker-money T2 (emulator fill) and T3 (liquidation formula) both PASS at GPT-6.1 sol full review, 0 findings, first round. DeepSeek T1 (UI) SHOULD-FIX (test gap) at Haiku reviewer-lite; fixed in round 2. Counter-evidence to the 2026-11-06 "Sonnet 2/3 BLOCK" tally: small, contract-table-driven money tasks passed clean. See [job-2026-11-17-tvp-liq.md](job-2026-11-17-tvp-liq.md).
- 2026-11-18, job 20261117-paper-warmup: GPT-6.1 sol BLOCKed every implementation task once, each with a runnable repro: T2 Sonnet (2 recovery-gap bugs), T3 DeepSeek (2 too-short bounds + a proof that could measure nothing), T4 Sonnet (price-only refusal crashed with IndexError). Design review BLOCKed the architect's round 1 (4 defects). Fix rounds (Sonnet) each verified by the chief with the reviewer's repros, no second review. Supports keeping full review on paper/money tasks whatever the maker. See [job-2026-11-18-paper-warmup.md](job-2026-11-18-paper-warmup.md).

- 2026-11-19: user switched makers, fixers, verifier and architect to Opus 5.5 high (T3 claudeAgent) and reviews to gpt-6.2-sol, max 2 review rounds; DeepSeek off (vibe-quant@4203896e). Supersedes the DeepSeek-default route for job 20261119-deferred5 onward until the user says otherwise. Superseded on 2026-11-27 (6aaa7ac4) and 2026-11-29 (13ae62ab), lines below.

- 2026-11-27: user (job 20261127-grind) routed every subagent role to Opus 5.5 high; deepseek-flash, sonnet and haiku marked off (vibe-quant@6aaa7ac4). Superseded on 2026-11-29 (next line).

- 2026-11-29: user moved makers back to DeepSeek V4.1 Flash and reviews to gpt-6.2-sol high, Opus fallback only ([user-preferences.md](user-preferences.md)). An Opus maker started minutes earlier for 0m4xm/gg36l was cancelled before any edit and re-dispatched to DeepSeek (job 20261129-bnb-exit-trend). Routing commit vibe-quant@13ae62ab.

- 2026-12-26 (vibe-quant@8d9fa7d6, bead fgha6): Fable 5.2 high added second in reviewer, design-review and money-verdict; `mkbrief --refused-by` sends a review brief to the next model. Why (commit body): the GPT reviewer refused five trading-safety reviews as a security risk (2026-11-22 and 11-29), each waiting for the user.

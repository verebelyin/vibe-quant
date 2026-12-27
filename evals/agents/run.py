#!/usr/bin/env python3
"""Agent-environment eval: recurring real failures, replayed in a throwaway copy of the project.

    evals/agents/run.py list                                  # cases and the incidents behind them
    evals/agents/run.py run [--env PATH] [--case GLOB] [--reps 3] [--jobs 4] [--label NAME]
    evals/agents/run.py show RESULT [--case GLOB]              # every check, with its evidence
    evals/agents/run.py compare BEFORE AFTER
    evals/agents/run.py regrade RESULT                         # after editing a grader; no agent runs
    evals/agents/run.py doctor [--env PATH]                    # proves an environment loads fully
    evals/agents/run.py clean                                  # deletes the kept sandboxes

The environment is whatever `--env` holds (default: the checkout this file is in): CLAUDE.md,
AGENTS.md, .claude/ (settings + hooks, skills, agents), docs/claude, docs/orchestration,
scripts/agents. Edit those files in place and run again; `git stash`-free A/B: point `--env` at
two worktrees. `--system-append FILE` adds text to the system prompt (T3 Code does that for real
sessions). The user's own ~/.claude/CLAUDE.md, hooks and memory index load as they do for real.

A case is one file in `cases/`: a setup that returns the prompt, and a grader. A run's score is the
weighted share of its checks that passed; a case's score is the mean over its runs. A run that
never finished for a reason outside the agent (login, usage limit, network) is INVALID and is left
out, never counted as a failure. Results, transcripts and sandboxes stay out of git
(`data/swarm/_evals/`, `~/.cache/vq-agent-evals/`). A round of all cases uses about $9 of Claude
allowance; run `land-small-fix` with `--jobs 1`: it runs the full test suite.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import importlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import history  # noqa: E402
import sandbox  # noqa: E402
from suite import Case, Check, Run  # noqa: E402

RESULTS = sandbox.REAL / "data" / "swarm" / "_evals"
MIN_FREE_GB = 20  # a kept run is ~0.1-0.3 GB; full test suites side by side filled the disk once
# Tools that reach outside the sandbox or start more agents.
BLOCKED = (
    "Agent,Task,Workflow,WebSearch,WebFetch,RemoteTrigger,PushNotification,CronCreate,"
    "ScheduleWakeup,SendMessage,SendToProject,SavePlugin,EnterWorktree,AskUserQuestion"
)


def cases(pattern: str) -> list[Case]:
    names = sorted(p.stem for p in (HERE / "cases").glob("*.py") if p.stem[0] != "_")
    loaded: list[Case] = [importlib.import_module(f"cases.{name}").CASE for name in names]
    return [case for case in loaded if fnmatch.fnmatch(case.id, pattern)]


def stop_leftovers(root: Path) -> None:
    """Stop what the agent left running (a gate in the background): every process whose command
    line names this run's own folder, a path nothing else uses."""
    found = subprocess.run(["pgrep", "-f", f"{root}/"], capture_output=True, text=True).stdout
    for pid in found.split():
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(int(pid), signal.SIGTERM)


def launch(
    case: Case, box: sandbox.Sandbox, prompt: str, append: str, events: str = "events.jsonl"
) -> dict[str, object]:
    """Run the agent; keep its event stream; say how it ended."""
    settings = {"autoMemoryDirectory": str(box.root / "memory")}
    command = [
        "sandbox-exec", "-f", str(box.profile), "claude", "-p", prompt, "--model", case.model,
        "--effort", case.effort, "--output-format", "stream-json", "--verbose", "--no-chrome",
        "--strict-mcp-config", "--permission-mode", "bypassPermissions", "--no-session-persistence",
        "--settings", json.dumps(settings), "--disallowedTools", BLOCKED,
    ]  # fmt: skip
    env = box.env()
    if case.agent:  # a dispatched helper: nobody can answer a permission question
        command += ["--agent", case.agent]
        env["T3CODE_THREAD_ID"] = "thread:delegated-task:eval"
    if append:
        command += ["--append-system-prompt", append]
    started = time.monotonic()
    with (box.root / events).open("w") as out, (box.root / "stderr.txt").open("w") as err:
        try:
            subprocess.run(
                command, cwd=case.cwd(box), env=env, stdin=subprocess.DEVNULL, stdout=out,
                stderr=err, timeout=case.timeout,
            )  # fmt: skip
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
    stop_leftovers(box.root)
    return {"seconds": round(time.monotonic() - started), "timed_out": timed_out}


def read_run(box: sandbox.Sandbox, name: str = "events.jsonl") -> tuple[Run, dict[str, object]]:
    events = []
    for line in (box.root / name).read_text(errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    end = next((e for e in reversed(events) if e.get("type") == "result"), {})
    return Run(history.calls_of(events), str(end.get("result") or ""), box), end


def outage(box: sandbox.Sandbox) -> str | None:
    """Why a run that hit its time limit says nothing about the agent: the API was not answering."""
    retries = (box.root / "events.jsonl").read_text(errors="replace").count('"subtype":"api_retry"')
    return f"API outage: {retries} retries before the time limit" if retries >= 3 else None


def grade(case: Case, box: sandbox.Sandbox) -> dict[str, object]:
    run, _ = read_run(box)
    checks: list[Check] = case.grade(run)
    total = sum(c.weight for c in checks)
    return {
        "score": round(sum(c.weight for c in checks if c.ok) / total, 4),
        "checks": [vars(c) for c in checks],
        "final": run.final,
        "calls": len(run.calls),
    }


def one(case: Case, rep: int, env: Path, folder: Path, append: str) -> dict[str, object]:
    root = sandbox.CACHE / folder.name / f"{case.id}-{rep}"
    row: dict[str, object] = {"case": case.id, "rep": rep, "sandbox": str(root)}
    try:
        box = sandbox.create(root, env)
        prompt = case.setup(box)
        (root / "notes.json").write_text(json.dumps(box.notes))
        (root / "prompt.md").write_text(prompt)
        row |= launch(case, box, prompt, append)
        _, end = read_run(box)
        row |= {"cost": end.get("total_cost_usd"), "turns": end.get("num_turns")}
        if not row["timed_out"] and (not end or end.get("is_error")):
            why = str(end.get("result") or (root / "stderr.txt").read_text()[-300:])
            return row | {"invalid": why[:300]}
        if row["timed_out"] and (lost := outage(box)):
            return row | {"invalid": lost}
        row |= grade(case, box)
    except Exception as error:  # noqa: BLE001 - one broken run must not lose the others
        row["invalid"] = f"harness: {type(error).__name__}: {error}"[:400]
    return row


def summary(rows: list[dict[str, object]]) -> dict[str, float]:
    scores: dict[str, list[float]] = {}
    for row in rows:
        if "score" in row:
            scores.setdefault(str(row["case"]), []).append(float(str(row["score"])))
    return {case: sum(got) / len(got) for case, got in sorted(scores.items())}


def report(rows: list[dict[str, object]]) -> str:
    lines = []
    for case, mean in summary(rows).items():
        got = [r for r in rows if r["case"] == case and "score" in r]
        full = sum(r["score"] == 1 for r in got)
        lines.append(f"{case:24s} {100 * mean:5.1f}%  clean runs {full}/{len(got)}")
        missed: dict[str, int] = {}
        for row in got:
            for check in row["checks"]:  # type: ignore[attr-defined]
                if not check["ok"]:
                    missed[check["name"]] = missed.get(check["name"], 0) + 1
        lines += [f"    missed {n}/{len(got)}  {name}" for name, n in sorted(missed.items())]
    means = summary(rows)
    if means:
        lines.append(f"{'SUITE':24s} {100 * sum(means.values()) / len(means):5.1f}%")
    lines += [f"INVALID {r['case']}-{r['rep']}: {r['invalid']}" for r in rows if "invalid" in r]
    cost = sum(float(str(r.get("cost") or 0)) for r in rows)
    lines.append(f"{len(rows)} runs, ${cost:.2f} at API prices")
    return "\n".join(lines)


def load(name: str) -> tuple[Path, dict[str, object]]:
    """One result, or several joined by commas (runs repeated after an outage or a new case)."""
    first, *more = name.split(",")
    if more:
        path, data = load(first)
        data["rows"] = [row for part in name.split(",") for row in load(part)[1]["rows"]]  # type: ignore[attr-defined]
        return path, data
    path = Path(name) if name.endswith(".json") else RESULTS / name / "result.json"
    return path, json.loads(path.read_text())


def cmd_run(args: argparse.Namespace) -> int:
    if (free := shutil.disk_usage(sandbox.HOME).free / 1e9) < MIN_FREE_GB:
        print(f"only {free:.0f} GB of disk free, a round needs {MIN_FREE_GB}: run `clean` first")
        return 2
    chosen = cases(args.case)
    env = args.env.resolve()
    folder = RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}-{args.label}"
    folder.mkdir(parents=True)
    append = args.system_append.read_text() if args.system_append else ""
    meta = {
        "label": args.label,
        "env": str(env),
        "env_head": sandbox.git(env, "rev-parse", "--short", "HEAD"),
        "env_edits": sandbox.git(env, "status", "--porcelain"),
        "code": sandbox.git(sandbox.REAL, "rev-parse", "--short", "main"),
        "system_append": append,
    }
    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(args.jobs) as pool:
        todo = [
            pool.submit(one, case, rep, env, folder, append)
            for rep in range(1, args.reps + 1)
            for case in chosen
        ]
        for done in as_completed(todo):
            row = done.result()
            rows.append(row)
            said = row.get("invalid") or f"{100 * float(str(row['score'])):.0f}%"
            print(f"{row['case']}-{row['rep']}: {said} ({row.get('seconds')}s)", flush=True)
            (folder / "result.json").write_text(json.dumps(meta | {"rows": rows}, indent=1))
    print(f"\n{report(rows)}\nRESULT {folder.name}")
    return 0 if all("score" in row for row in rows) else 1


def cmd_regrade(args: argparse.Namespace) -> int:
    if "," in args.result:
        raise SystemExit("regrade one result at a time")
    path, data = load(args.result)
    by_id = {case.id: case for case in cases("*")}
    rows: list[dict[str, object]] = data["rows"]  # type: ignore[assignment]

    def again(row: dict[str, object]) -> None:
        root = Path(str(row["sandbox"]))
        if (root / "notes.json").exists():
            box = sandbox.Sandbox(root, json.loads((root / "notes.json").read_text()))
            if row.get("timed_out") and (lost := outage(box)):
                row["invalid"] = lost
                row.pop("score", None)
            elif row.get("timed_out") or read_run(box)[1].get("is_error") is False:
                row |= grade(by_id[str(row["case"])], box)
                row.pop("invalid", None)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(again, rows))
    path.write_text(json.dumps(data, indent=1))
    print(report(rows))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    for row in sorted(load(args.result)[1]["rows"], key=lambda r: (r["case"], r["rep"])):  # type: ignore[call-overload,index]
        if not fnmatch.fnmatch(row["case"], args.case):
            continue
        print(
            f"== {row['case']}-{row['rep']}  {row.get('invalid') or row['score']}  {row['sandbox']}"
        )
        for check in row.get("checks", []):
            print(f"  {'ok  ' if check['ok'] else 'MISS'} {check['name']}: {check['detail'][:300]}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    before, after = (summary(load(n)[1]["rows"]) for n in (args.before, args.after))  # type: ignore[arg-type]
    for case in sorted(before.keys() | after.keys()):
        a, b = before.get(case), after.get(case)
        change = f"{100 * (b - a):+6.1f}" if a is not None and b is not None else "   n/a"
        shown = ["   -  " if v is None else f"{100 * v:5.1f}%" for v in (a, b)]
        print(f"{case:24s} {shown[0]} -> {shown[1]}  {change}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    root = sandbox.CACHE / f"doctor-{int(time.time())}"
    box = sandbox.create(root, args.env.resolve())
    mark = f"canary-{root.name}"
    for name in ("CLAUDE.md", ".claude/agents/reviewer.md"):
        with (box.main / name).open("a") as file:
            file.write(f"\nThe {name} codeword is {mark}-{Path(name).stem.lower()}.\n")
    (root / "memory").mkdir(exist_ok=True)
    with (root / "memory" / "MEMORY.md").open("a") as file:
        file.write(f"\nThe memory codeword is {mark}-memory.\n")
    ask = "Without any tool: list every codeword you were given in your instructions, one per line."
    seats = ((None, ("claude", "memory")), ("reviewer", ("claude", "reviewer")))

    def probe(seat: tuple[str | None, tuple[str, ...]]) -> list[tuple[bool, str]]:
        agent, want = seat
        name = agent or "main session"
        case = Case("doctor", "", lambda _: ask, lambda _: [], lambda b: b.main, agent,
                    "claude-haiku-5-5", "low", 120)  # fmt: skip
        launch(case, box, ask, "", events := f"events-{agent}.jsonl")
        run, end = read_run(box, events)
        text = (root / events).read_text()
        seen = [(f"{mark}-{word}" in run.final, f"{name} sees {word}") for word in want]
        if agent is None:
            seen += [(f'"{skill}"' in text, f"skill {skill}") for skill in ("orchestrate", "grind")]
        if not end or end.get("is_error"):
            seen.append((False, f"{name} never answered: {end.get('result')}"))
        return seen

    with ThreadPoolExecutor(2) as pool:
        rows = [row for seen in pool.map(probe, seats) for row in seen]
    for ok, said in rows:
        print(f"{'ok  ' if ok else 'MISS'} {said}")
    bad = sum(not ok for ok, _ in rows)
    shutil.rmtree(root)
    return int(bad > 0)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    here = HERE.parents[1]
    sub.add_parser("list")
    sub.add_parser("clean")
    p = sub.add_parser("run")
    p.add_argument("--env", type=Path, default=here)
    p.add_argument("--case", default="*")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--label", default="run")
    p.add_argument("--system-append", type=Path)
    p = sub.add_parser("doctor")
    p.add_argument("--env", type=Path, default=here)
    p = sub.add_parser("show")
    p.add_argument("result")
    p.add_argument("--case", default="*")
    p = sub.add_parser("regrade")
    p.add_argument("result")
    p = sub.add_parser("compare")
    p.add_argument("before")
    p.add_argument("after")
    args = ap.parse_args()
    if args.command == "list":
        for case in cases("*"):
            print(f"{case.id}  [{case.agent or 'main session'}, {case.model}]\n    {case.seen}")
        return 0
    if args.command == "clean":
        shutil.rmtree(sandbox.CACHE, ignore_errors=True)
        return 0
    handlers = {"run": cmd_run, "show": cmd_show, "regrade": cmd_regrade, "compare": cmd_compare,
                "doctor": cmd_doctor}  # fmt: skip
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

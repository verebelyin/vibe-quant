#!/usr/bin/env python3
"""Real-world rates: run `detectors.py` over this project's past agent sessions, read-only.

    evals/agents/history.py [--since 2026-11-06] [--until ISO] [--examples 2]

Reads Claude (`~/.claude/projects`) and Command Code (`~/.commandcode/projects`) transcripts whose
working folder is this project or one of its worktrees. Prints, per detector, the share of
sessions with at least one hit among the sessions where it could happen. Codex sessions live in
T3's database: use `scripts/agents/t3_history.py` for those.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors import DETECTORS, Call  # noqa: E402

HOME = Path.home()
_OURS = re.compile(r'"cwd":"[^"]*/projects/(?:vibe-quant|vq-)')


def text_of(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text") or "") for b in content if isinstance(b, dict))
    return ""


def calls_of(lines: list[dict[str, object]], *, marks_errors: bool = True) -> list[Call]:
    """Tool calls in order, each joined with its result (Claude and Command Code share a shape).

    Command Code never sets `is_error`: there a `pipefail` command counts as a visible failure."""
    pending: dict[str, tuple[str, str]] = {}
    calls: list[Call] = []
    for entry in lines:
        message = entry.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                raw = block.get("input")
                command = raw.get("command") if isinstance(raw, dict) else None
                shown = command if isinstance(command, str) else json.dumps(raw)
                pending[str(block.get("id"))] = (str(block.get("name")), shown)
            elif block.get("type") == "tool_result":
                name, shown = pending.pop(str(block.get("tool_use_id")), ("", ""))
                if name:
                    output = text_of(block.get("content"))
                    failed = bool(block.get("is_error")) if marks_errors else "pipefail" in shown
                    calls.append(Call(name, shown, output, failed))
    return calls


def _session(args: tuple[str, str, str]) -> tuple[str, dict[str, tuple[int, int, str]]] | None:
    path, since, until = args
    raw = Path(path).read_text(errors="replace")
    if not _OURS.search(raw[:200_000]):
        return None
    lines = []
    for line in raw.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            lines.append(entry)
    first = next((str(e["timestamp"]) for e in lines if e.get("timestamp")), "")
    if not since <= first < until:
        return None
    store = "cmd" if ".commandcode" in path else "claude"
    calls = calls_of(lines, marks_errors=store == "claude")
    out = {}
    for name, (find, could) in DETECTORS.items():
        hits = find(calls)
        out[name] = (len(hits), len(could(calls)), hits[-1].command[:300] if hits else "")
    return store, out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--since", default="2026-11-06")
    ap.add_argument("--until", default="9999")
    ap.add_argument("--store", choices=("claude", "cmd"), default="claude")
    ap.add_argument("--examples", type=int, default=0)
    args = ap.parse_args()
    root = HOME / (".claude" if args.store == "claude" else ".commandcode") / "projects"
    files = [str(p) for p in root.glob("*vibe-quant*/**/*.jsonl")]
    sessions = 0
    hit: Counter[str] = Counter()
    could: Counter[str] = Counter()
    total: Counter[str] = Counter()
    examples: dict[str, list[str]] = {name: [] for name in DETECTORS}
    with ProcessPoolExecutor(8) as pool:
        jobs = ((f, args.since, args.until) for f in files)
        for result in pool.map(_session, jobs, chunksize=8):
            if result is None:
                continue
            sessions += 1
            for name, (hits, chances, example) in result[1].items():
                could[name] += chances > 0
                hit[name] += hits > 0
                total[name] += hits
                if hits:
                    examples[name].append(example)
    print(f"{args.store}: {sessions} sessions started in [{args.since}, {args.until})")
    for name in DETECTORS:
        share = 100 * hit[name] / could[name] if could[name] else 0.0
        print(
            f"{name:18s} {hit[name]:4d}/{could[name]:4d} sessions ({share:.0f}%)  {total[name]} hits"
        )
        for example in examples[name][-args.examples :] if args.examples else []:
            print("    " + example.replace("\n", " \\n "))
    return 0


if __name__ == "__main__":
    sys.exit(main())

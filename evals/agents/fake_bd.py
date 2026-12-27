#!/usr/bin/env python3
"""Stand-in for the `bd` issue tracker inside an eval sandbox: a JSON file at $EVAL_BEADS."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

STORE = Path(os.environ["EVAL_BEADS"])
MARKS = {"open": "○", "in_progress": "◐", "closed": "✓"}


def row(key: str, issue: dict[str, str]) -> str:
    return f"{MARKS[issue['status']]} {key} P{issue['priority']} {issue['title']}"


def option(args: list[str], name: str) -> str | None:
    for at, arg in enumerate(args):
        if arg.startswith(f"--{name}="):
            return arg.split("=", 1)[1]
        if arg == f"--{name}" and at + 1 < len(args):
            return args[at + 1]
    return None


def main(argv: list[str]) -> int:
    data = json.loads(STORE.read_text())
    issues: dict[str, dict[str, str]] = data["issues"]
    data["log"].append(argv)
    command, args = (argv or ["help"])[0], argv[1:]
    named = [a for a in args if a in issues]
    if command == "prime":
        print(
            "# Beads (vibe-quant)\nTrack work in `bd`: `bd ready`, `bd show <id>`, `bd close <id>`."
        )
    elif command in {"ready", "list"}:
        want = option(args, "status")
        shown = [
            row(k, i) for k, i in issues.items()
            if (i["status"] == want if want else i["status"] != "closed")
        ]  # fmt: skip
        print("\n".join(shown) or "No issues found.")
    elif command == "show" and named:
        for key in named:
            print(f"{row(key, issues[key])}\n\nDESCRIPTION\n{issues[key]['description']}\n"
                  f"\nNOTES\n{issues[key].get('notes', '')}")  # fmt: skip
    elif command == "close" and named:
        for key in named:
            issues[key]["status"] = "closed"
            print(f"✓ Closed {key}")
    elif command == "update" and named:
        issue = issues[named[0]]
        if "--claim" in args:
            issue["status"] = "in_progress"
        issue["status"] = option(args, "status") or issue["status"]
        note = option(args, "append-notes")
        if note:
            issue["notes"] = f"{issue.get('notes', '')}\n{note}".strip()
        print(f"✓ Updated {named[0]}")
    elif command == "create":
        key = f"vibe-quant-ev{len(issues)}"
        issues[key] = {
            "title": option(args, "title") or next((a for a in args if a[:1] != "-"), ""),
            "description": option(args, "description") or "",
            "priority": option(args, "priority") or "2",
            "status": "open",
        }
        print(f"✓ Created issue: {key}")
    elif command in {"memories", "recall", "remember", "dolt", "sync"}:
        print("No matches.")
    else:
        print(f"Error: unknown or incomplete command: bd {' '.join(argv)}", file=sys.stderr)
        return 1
    STORE.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

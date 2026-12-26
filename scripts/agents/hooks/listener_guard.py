#!/usr/bin/env python3
"""PostToolUse (delegate_task) and Stop hook: a chief with running helpers keeps a listener.

A helper's question waited 22 min and an idle one 54 min because `bus.py wait-asks` was never
started. After a briefed dispatch, and once when the chief ends its turn while briefed helpers
of its own thread run, this exits 2 with the exact command when no listener process exists.
Silent for everything else and on any error: it must never trap a session.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MESSAGE = (
    "listener_guard: helpers are running and nothing waits for their questions. Start it now, "
    "run_in_background, timeout 7200000: "
    "python3 scripts/agents/bus.py --as chief wait-asks --timeout 7000"
)


def listening() -> bool:
    cmd = ["pgrep", "-f", r"bus\.py.*wait-asks"]
    return subprocess.run(cmd, capture_output=True, check=False).returncode == 0


def helpers_running(payload: dict[str, object]) -> bool:
    import t3_watch

    if payload.get("hook_event_name") == "PostToolUse":
        tool_input = payload.get("tool_input")
        task = tool_input.get("task") if isinstance(tool_input, dict) else None
        return isinstance(task, str) and t3_watch._BRIEF_RE.search(task) is not None
    thread = os.environ.get("T3CODE_THREAD_ID", "")
    if not thread or payload.get("stop_hook_active"):
        return False
    with t3_watch.connect() as db:
        return bool(t3_watch.running_children(db, thread))


def main() -> int:
    try:
        if helpers_running(json.load(sys.stdin)) and not listening():
            print(MESSAGE, file=sys.stderr)
            return 2
    except Exception:  # a broken guard must not block the session
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

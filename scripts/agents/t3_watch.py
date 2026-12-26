#!/usr/bin/env python3
"""Watch T3 Code's threads for this repo: stuck helpers, and chats a connection cut stopped.

    scripts/agents/t3_watch.py stalled            # helpers that went quiet or stopped editing
    scripts/agents/t3_watch.py resume [--dry-run] # restart chats a connection cut stopped
    scripts/agents/t3_watch.py install|uninstall  # run `resume` every 5 minutes (launchd)

``stalled`` (also polled by ``bus.py wait-asks``): a running child whose brief lies in
data/swarm/<job>/prompts/ is stalled after QUIET_S without any new item (the longest quiet
stretch of 187 healthy child runs, 2026-11-20..12-26, was 10 min), or, for a maker, after
EDIT_IDLE_S without a file change or commit in its worktree.

``resume``: T3 restarts a thread after a usage limit (setting `autoResumeLimitedThreads`) but
not after a lost connection, and such stops waited 4-83 h for the user to notice. A thread is
restarted only when all hold: it is top level in this repo's project (a helper is its chief's
to restart), not settled/archived/deleted, its LAST run failed with a connection error less
than MAX_AGE_S ago, the API host answers now, that run was not restarted before, and the
thread had fewer than MAX_PER_DAY restarts in 24 h. A thread the user stopped is
`interrupted`, never `failed`. The message grants nothing: approvals still wait for the user.

The T3 database is only ever read (`mode=ro`); messages go through T3's own `thread send`.
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

T3_DB = Path.home() / ".t3" / "userdata" / "statev2.sqlite"
T3_CLI = Path.home() / "projects" / "t3code" / "apps" / "server" / "dist" / "bin.mjs"
API_HOST = "api.anthropic.com"

QUIET_S = 15 * 60
EDIT_IDLE_S = 25 * 60
SETTLE_S = 120
MAX_AGE_S = 96 * 3600
MAX_PER_DAY = 4

LABEL = "local.vibe-quant.t3-resume"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
INTERVAL_S = 300

RESUME_TEXT = (
    "The connection was cut and this chat stopped (automatic restart). Continue where you left "
    "off: check first which helpers stopped too and what is already done. This message approves "
    "nothing: whatever waited for the user, and every paper or live step, still waits."
)
_BRIEF_RE = re.compile(r"Read your brief at (\S+/data/swarm/([^/\s]+)/prompts/([^/\s]+)\.md)")
_MAKER_RE = re.compile(r"(?:cc|impl)-")
_CUT_RE = re.compile(
    r"ENOTFOUND|ECONNREFUSED|ECONNRESET|ETIMEDOUT|EHOSTUNREACH|ENETUNREACH|EAI_AGAIN"
    r"|fetch failed|network error|can't reach the api|repeated api errors|stream disconnected",
    re.IGNORECASE,
)


class Child(NamedTuple):
    """A running helper: its brief id, job, run id, start and newest item (epoch seconds)."""

    agent: str
    job: str
    run_id: str
    started: float
    last_item: float


class Cut(NamedTuple):
    """A top-level thread whose last run a lost connection ended."""

    thread_id: str
    title: str
    run_id: str
    failed_at: float


def _epoch(stamp: str) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def connect(path: Path = T3_DB) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)


def running_children(db: sqlite3.Connection, parent: str = "") -> list[Child]:
    """Running helpers with a swarm brief, of every chief or of the thread ``parent``."""
    rows = db.execute(
        "select r.run_id, r.thread_id, r.requested_at from orchestration_v2_projection_runs r"
        " join orchestration_v2_projection_threads t using (thread_id)"
        " where r.status in ('running', 'starting', 'waiting') and t.deleted_at is null"
        " and json_extract(t.payload_json, '$.lineage.relationshipToParent') = 'subagent'"
        " and (? = '' or json_extract(t.payload_json, '$.lineage.parentThreadId') = ?)",
        (parent, parent),
    ).fetchall()
    out: list[Child] = []
    for run_id, thread_id, requested in rows:
        first = db.execute(
            "select json_extract(payload_json, '$.text') from orchestration_v2_projection_messages"
            " where thread_id = ? and role = 'user' order by created_at limit 1",
            (thread_id,),
        ).fetchone()
        brief = _BRIEF_RE.search(first[0] or "") if first else None
        if brief is None:
            continue
        newest = db.execute(
            "select max(updated_at) from orchestration_v2_projection_turn_items where run_id = ?",
            (run_id,),
        ).fetchone()[0]
        started = _epoch(requested)
        last = max(started, _epoch(newest)) if newest else started
        out.append(Child(brief.group(3), brief.group(2), run_id, started, last))
    return out


def last_edit(worktree: Path) -> float:
    """Epoch of the newest change in a worktree: its HEAD commit or a changed/new file."""

    def git(*args: str) -> str:
        cmd = ["git", "-C", str(worktree), *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20).stdout

    newest = float(git("log", "-1", "--format=%ct").strip())
    names = git("ls-files", "-z", "--modified", "--others", "--exclude-standard").split("\0")
    for name in filter(None, names):
        path = worktree / name
        if path.exists():
            newest = max(newest, path.stat().st_mtime)
    return newest


def stall_reason(child: Child, edited: float | None, now: float) -> str:
    """Why a running helper needs a look, or ""; ``edited`` None = not a maker."""
    quiet = now - child.last_item
    if quiet >= QUIET_S:
        return f"no activity for {int(quiet // 60)} min"
    if edited is not None and now - max(edited, child.started) >= EDIT_IDLE_S:
        idle = int((now - max(edited, child.started)) // 60)
        return f"busy, but no file change for {idle} min"
    return ""


def stalled(root: Path, now: float, db_path: Path = T3_DB) -> dict[str, str]:
    """run id -> one line per stalled helper of the repo at ``root``."""
    from chief import latest_rows

    out: dict[str, str] = {}
    with connect(db_path) as db:
        children = running_children(db)
    for child in children:
        ledger = root / "data" / "swarm" / child.job / "ledger.md"
        row = latest_rows(ledger).get(child.agent)
        edited: float | None = None
        if row is not None and _MAKER_RE.match(child.agent) and Path(row[5]).is_dir():
            edited = last_edit(Path(row[5]))
        if reason := stall_reason(child, edited, now):
            ran = int((now - child.started) // 60)
            out[child.run_id] = (
                f"[stalled] {child.agent} @{child.job}: {reason} (running {ran} min)"
            )
    return out


def is_cut(failure: dict[str, object]) -> bool:
    """A failure that a working connection would have avoided (never a limit or a refusal)."""
    if failure.get("class") == "transport_error":
        return True
    return (
        failure.get("class") == "provider_error"
        and _CUT_RE.search(str(failure.get("message"))) is not None
    )


def cut_threads(db: sqlite3.Connection, root: Path, now: float) -> list[Cut]:
    """Top-level threads of the project at ``root`` whose last run a lost connection ended."""
    rows = db.execute(
        "select t.thread_id, t.title, r.run_id, r.completed_at,"
        " (select i.payload_json from orchestration_v2_projection_turn_items i"
        "  where i.run_id = r.run_id and i.type = 'error' and i.status = 'failed'"
        "  order by i.updated_at desc limit 1)"
        " from orchestration_v2_projection_threads t"
        " join projection_projects p on p.project_id = t.project_id and p.workspace_root = ?"
        " join orchestration_v2_projection_runs r on r.run_id = ("
        "  select x.run_id from orchestration_v2_projection_runs x"
        "  where x.thread_id = t.thread_id order by x.ordinal desc limit 1)"
        " where r.status = 'failed' and t.archived_at is null and t.deleted_at is null"
        " and json_extract(t.payload_json, '$.settledOverride') is not 'settled'"
        " and json_extract(t.payload_json, '$.lineage.relationshipToParent') is not 'subagent'",
        (str(root),),
    ).fetchall()
    out: list[Cut] = []
    for thread_id, title, run_id, completed, item in rows:
        if not completed or not item:
            continue
        failed_at = _epoch(completed)
        failure = json.loads(item).get("failure") or {}
        if SETTLE_S <= now - failed_at <= MAX_AGE_S and is_cut(failure):
            out.append(Cut(thread_id, title, run_id, failed_at))
    return out


def due(cuts: list[Cut], log: list[dict[str, object]], now: float) -> list[Cut]:
    """The cut threads that may be restarted now, given the restarts already made."""
    done = {row.get("run") for row in log}
    recent = [row.get("thread") for row in log if now - float(str(row.get("ts", 0))) < 86400]
    return [c for c in cuts if c.run_id not in done and recent.count(c.thread_id) < MAX_PER_DAY]


def online(host: str = API_HOST) -> bool:
    try:
        socket.create_connection((host, 443), timeout=5).close()
    except OSError:
        return False
    return True


def _node() -> str:
    """launchd has no shell PATH: the newest nvm node, else whatever PATH has."""
    found = (Path.home() / ".nvm" / "versions" / "node").glob("v*/bin/node")
    newest = sorted(found, key=lambda p: [int(n) for n in re.findall(r"\d+", p.parts[-3])])
    return str(newest[-1]) if newest else "node"


def send(thread_id: str) -> str:
    """Send RESUME_TEXT through T3's own command; "" when accepted, else its error."""
    cmd = [_node(), str(T3_CLI), "thread", "send", thread_id, RESUME_TEXT]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"{type(exc).__name__}: {exc}"
    return "" if proc.returncode == 0 else (proc.stderr or proc.stdout).strip()[-300:]


def notify(text: str) -> None:
    """A macOS notification: the user is the only one left who can restart that chat."""
    script = f"display notification {json.dumps(text)} with title {json.dumps('T3 chat stopped')}"
    subprocess.run(["osascript", "-e", script], capture_output=True, check=False)


def resume(root: Path, now: float, dry_run: bool, db_path: Path = T3_DB) -> int:
    log_path = root / "data" / "swarm" / "_t3-resumes.jsonl"
    log = (
        [json.loads(line) for line in log_path.read_text().splitlines()]
        if log_path.exists()
        else []
    )
    with connect(db_path) as db:
        todo = due(cut_threads(db, root, now), log, now)
    if not todo or not online():
        return 0
    failed = 0
    for cut in todo:
        stamp = datetime.fromtimestamp(now, UTC).isoformat(timespec="seconds")
        if dry_run:
            print(f"{stamp} would restart: {cut.title} ({cut.thread_id})")
            continue
        error = send(cut.thread_id)
        print(f"{stamp} {'FAILED ' + error if error else 'restarted'}: {cut.title}", flush=True)
        row: dict[str, object] = {"ts": now, "thread": cut.thread_id, "run": cut.run_id}
        if error:  # not logged as done: the next tick tries again; the user is told once
            failed = 1
            row = {"ts": now, "told": cut.run_id}
            if any(r.get("told") == cut.run_id for r in log):
                continue
            notify(f"{cut.title}: the connection was cut and the automatic restart failed")
        with log_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
    return failed


def _launchctl(*args: str) -> int:
    return subprocess.run(["launchctl", *args], capture_output=True, check=False).returncode


def install(root: Path) -> int:
    log = root / "logs" / "t3_resume.log"
    log.parent.mkdir(exist_ok=True)
    python, script = root / ".venv" / "bin" / "python", root / "scripts/agents/t3_watch.py"
    PLIST.write_bytes(
        plistlib.dumps(
            {
                "Label": LABEL,
                "ProgramArguments": [str(python), str(script), "resume"],
                "StartInterval": INTERVAL_S,  # a tick missed asleep runs at wake
                "RunAtLoad": True,
                "StandardOutPath": str(log),
                "StandardErrorPath": str(log),
            }
        )
    )
    domain = f"gui/{os.getuid()}"
    _launchctl("bootout", f"{domain}/{LABEL}")
    return _launchctl("bootstrap", domain, str(PLIST))


def uninstall() -> int:
    _launchctl("bootout", f"gui/{os.getuid()}/{LABEL}")
    PLIST.unlink(missing_ok=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("cmd", choices=("stalled", "resume", "install", "uninstall"))
    parser.add_argument("--dry-run", action="store_true", help="resume: print, send nothing")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if args.cmd == "install":
        return install(root)
    if args.cmd == "uninstall":
        return uninstall()
    if args.cmd == "resume":
        return resume(root, time.time(), args.dry_run)
    for line in stalled(root, time.time()).values():
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

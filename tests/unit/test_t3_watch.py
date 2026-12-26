"""t3_watch: which chats a connection cut may restart, and which helpers count as stalled.

A wrong restart spends the user's limit or wakes a chat they stopped, so every condition has a
row; the T3 database is a small copy of the tables the module reads.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "agents"))
sys.path.insert(0, str(ROOT / "scripts" / "agents" / "hooks"))

import listener_guard  # noqa: E402
import t3_watch  # noqa: E402
from chief import COLUMNS  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable

_NOW = 1_800_000_000.0
_DNS = {"class": "provider_error", "message": "Can't reach the API server (ENOTFOUND)"}


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


class T3:
    """A T3 database with one project at `root`; each call adds one thread and its last run."""

    def __init__(self, tmp_path: Path) -> None:
        self.root, self.path = tmp_path, tmp_path / "t3.sqlite"
        self.db = sqlite3.connect(self.path)
        self.db.executescript(
            "create table projection_projects (project_id, workspace_root);"
            "create table orchestration_v2_projection_threads (thread_id, project_id, title,"
            " archived_at, deleted_at, payload_json);"
            "create table orchestration_v2_projection_runs (run_id, thread_id, ordinal, status,"
            " requested_at, completed_at);"
            "create table orchestration_v2_projection_turn_items (run_id, type, status,"
            " updated_at, payload_json);"
            "create table orchestration_v2_projection_messages (thread_id, role, created_at,"
            " payload_json);"
        )
        self.db.execute("insert into projection_projects values ('p', ?)", (str(tmp_path),))

    def thread(
        self,
        name: str,
        *,
        status: str = "failed",
        failure: dict[str, Any] | None = None,
        ended: float = _NOW - 600,
        project: str = "p",
        archived: str | None = None,
        **payload: Any,
    ) -> None:
        self.db.execute(
            "insert into orchestration_v2_projection_threads values (?, ?, ?, ?, null, ?)",
            (name, project, name, archived, json.dumps(payload)),
        )
        self.run(name, 1, status, ended, failure or _DNS)

    def run(
        self, name: str, ordinal: int, status: str, ended: float, failure: dict[str, Any]
    ) -> None:
        run = f"{name}:{ordinal}"
        self.db.execute(
            "insert into orchestration_v2_projection_runs values (?, ?, ?, ?, ?, ?)",
            (run, name, ordinal, status, _iso(ended - 3600), _iso(ended)),
        )
        self.db.execute(
            "insert into orchestration_v2_projection_turn_items values (?, 'error', 'failed', ?, ?)",
            (run, _iso(ended), json.dumps({"failure": failure})),
        )
        self.db.commit()

    def brief(self, name: str, agent: str) -> str:
        """Give the helper thread `name` its first message; returns the brief line in it."""
        line = f"Read your brief at /r/data/swarm/job/prompts/{agent}.md"
        self.db.execute(
            "insert into orchestration_v2_projection_messages values (?, 'user', '1', ?)",
            (name, json.dumps({"text": f"Act as a helper.\n\n{line}"})),
        )
        self.db.commit()
        return line


@pytest.fixture
def t3(tmp_path: Path) -> T3:
    (tmp_path / "data" / "swarm").mkdir(parents=True)
    return T3(tmp_path)


def _resume(t3: T3, monkeypatch: pytest.MonkeyPatch, *, error: str = "", up: bool = True) -> Any:
    sent: list[str] = []
    monkeypatch.setattr(t3_watch, "online", lambda: up)
    monkeypatch.setattr(t3_watch, "send", lambda thread: sent.append(thread) or error)
    code = t3_watch.resume(t3.root, _NOW, dry_run=False, db_path=t3.path)
    return code, sent


def test_only_a_chat_that_a_connection_cut_stopped_is_restarted(
    t3: T3, monkeypatch: pytest.MonkeyPatch
) -> None:
    t3.thread("dns")
    t3.thread("transport", failure={"class": "transport_error", "message": "unknown"})
    t3.thread("limit", failure={"class": "usage_limit", "message": "network error"})
    t3.thread("refused", failure={"class": "provider_error", "message": "flagged content"})
    t3.thread("stopped", status="interrupted")
    t3.thread("settled", settledOverride="settled")
    t3.thread("archived", archived=_iso(_NOW))
    t3.thread("helper", lineage={"relationshipToParent": "subagent"})
    t3.thread("other-project", project="q")
    t3.thread("just-now", ended=_NOW - 10)
    t3.thread("last-week", ended=_NOW - 7 * 86400)
    t3.thread("went-on")
    t3.run("went-on", 2, "completed", _NOW - 300, _DNS)
    assert _resume(t3, monkeypatch) == (0, ["dns", "transport"])
    assert _resume(t3, monkeypatch) == (0, []), "one restart per stop"


def test_a_failed_send_is_tried_again_and_an_offline_mac_sends_nothing(
    t3: T3, monkeypatch: pytest.MonkeyPatch
) -> None:
    told: list[str] = []
    monkeypatch.setattr(t3_watch, "notify", told.append)
    t3.thread("dns")
    assert _resume(t3, monkeypatch, up=False) == (0, [])
    for _ in range(t3_watch.MAX_PER_DAY + 1):
        assert _resume(t3, monkeypatch, error="no server") == (1, ["dns"])
    assert len(told) == 1, "the user is told once per stop"
    assert _resume(t3, monkeypatch) == (0, ["dns"])


def test_a_chat_that_keeps_failing_is_left_alone_after_the_daily_cap(
    t3: T3, monkeypatch: pytest.MonkeyPatch
) -> None:
    t3.thread("dns")
    for ordinal in range(2, t3_watch.MAX_PER_DAY + 2):
        assert _resume(t3, monkeypatch) == (0, ["dns"])
        t3.run("dns", ordinal, "failed", _NOW - 600, _DNS)
    assert _resume(t3, monkeypatch) == (0, [])


@pytest.mark.parametrize(
    ("agent", "quiet", "edited", "reason"),
    [
        ("cc-a-1", 14, 1, ""),
        ("cc-a-1", 15, 1, "no activity for 15 min"),
        ("cc-a-1", 1, 24, ""),
        ("cc-a-1", 1, 25, "busy, but no file change for 25 min"),
        ("rev-a-1", 1, 60, ""),  # a reviewer edits nothing
    ],
)
def test_a_helper_that_went_quiet_or_stopped_editing_is_reported(
    t3: T3, agent: str, quiet: int, edited: int, reason: str
) -> None:
    worktree, job = t3.root / "wt", t3.root / "data" / "swarm" / "job"
    date = f"{int(_NOW - edited * 60)} +0000"
    who = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_AUTHOR_DATE": date}
    who |= {"GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "GIT_COMMITTER_DATE": date}
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
        worktree.mkdir(exist_ok=True)
        subprocess.run(["git", *args], cwd=worktree, env=os.environ | who, check=True)
    job.mkdir()
    cells = dict.fromkeys(COLUMNS, "x") | {COLUMNS[0]: agent, COLUMNS[5]: str(worktree)}
    (job / "ledger.md").write_text(f"| {' | '.join(cells.values())} |\n")
    t3.thread("child", status="running", lineage={"relationshipToParent": "subagent"})
    t3.brief("child", agent)
    t3.db.execute(
        "update orchestration_v2_projection_runs set requested_at = ?", (_iso(_NOW - 7200),)
    )
    t3.db.execute(
        "update orchestration_v2_projection_turn_items set updated_at = ?",
        (_iso(_NOW - quiet * 60),),
    )
    t3.db.commit()
    line = f"[stalled] {agent} @job: {reason} (running 120 min)"
    assert t3_watch.stalled(t3.root, _NOW, t3.path) == ({"child:1": line} if reason else {})


@pytest.mark.parametrize(
    ("event", "listening", "code"),
    [("PostToolUse", False, 2), ("PostToolUse", True, 0), ("Stop", False, 2), ("again", False, 0)],
)
def test_a_chief_with_helpers_is_told_to_start_the_listener(
    t3: T3,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    event: str,
    listening: bool,
    code: int,
) -> None:
    lineage = {"relationshipToParent": "subagent", "parentThreadId": "me"}
    t3.thread("child", status="running", lineage=lineage)
    brief = t3.brief("child", "cc-a-1")
    connect: Callable[..., sqlite3.Connection] = t3_watch.connect
    monkeypatch.setattr(t3_watch, "connect", lambda: connect(t3.path))
    monkeypatch.setattr(listener_guard, "listening", lambda: listening)
    monkeypatch.setenv("T3CODE_THREAD_ID", "me")
    payload = {
        "PostToolUse": {"hook_event_name": "PostToolUse", "tool_input": {"task": brief}},
        "Stop": {"hook_event_name": "Stop"},
        "again": {"hook_event_name": "Stop", "stop_hook_active": True},
    }[event]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    assert listener_guard.main() == code
    assert ("wait-asks --timeout 7000" in capsys.readouterr().err) is (code == 2)

"""scripts/agents/consolidate_memory.py — per-job memory consolidation, fail-closed."""

from __future__ import annotations

import importlib.util
import json
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from types import ModuleType


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "agents" / "consolidate_memory.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("consolidate_memory", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["consolidate_memory"] = mod
    spec.loader.exec_module(mod)
    return mod


cm = _load()
JOB = "20261019-mem"


@pytest.fixture
def board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """(global board dir, job dir) in tmp, with one job post mirrored to the board and an unrelated global post."""
    gdir = tmp_path / "global"
    monkeypatch.setenv("SWARM_STORE", "jsonl")  # these tests read the JSONL bytes by hand
    monkeypatch.setenv("SWARM_BOARD", str(gdir))
    monkeypatch.setenv("SWARM_JOBS", str(tmp_path / "jobs"))
    monkeypatch.setattr(cm.bus, "comparability_breaks", lambda: [])
    jdir = tmp_path / "jobs" / JOB
    (jdir / "bus").mkdir(parents=True)
    (jdir / "handoffs").mkdir()
    (jdir / "handoffs" / "w1.md").write_text(
        "improve: guard nt_runner.py fill path | evidence: run 900\n"
    )
    cm.bus.post(
        jdir / "bus",
        "w1",
        "board",
        "info",
        "RULE: nt_runner.py fills on the next 1m bar",
        topic="gotchas",
    )
    cm.bus.post(gdir, "old", "board", "info", "unrelated sizing note", topic="findings")
    return gdir, jdir


def _ids(gdir: Path) -> dict[str, str]:
    return {str(m["body"]): str(m["id"]) for m in cm.bus._all(gdir)}


def test_validate_rejects_ids_the_model_was_not_shown_and_bad_fields() -> None:
    shown = {"a", "b"}
    assert cm.validate([{"op": "retire", "id": "a", "reason": "dup"}], shown) == []
    assert (
        cm.validate([{"op": "add", "topic": "gotchas", "importance": 3, "body": "RULE: x"}], shown)
        == []
    )
    assert cm.validate([{"op": "retire", "id": "zzz", "reason": "dup"}], shown) == [
        "op 0: retire id 'zzz' was not shown to the model"
    ]
    errors = cm.validate(
        [
            {"op": "supersede", "id": "a", "topic": "chat", "importance": 4, "body": " "},
            {"op": "retire", "id": "a", "reason": "again"},
            {"op": "delete", "id": "b"},
            {"op": "retire", "id": "b", "reason": ""},
            {"op": "add", "topic": "gotchas", "importance": True, "body": "x" * 1201},
            "not a dict",
        ],
        shown,
    )
    assert errors == [
        "op 0: topic must be one of ('gotchas', 'findings', 'decisions'), got 'chat'",
        "op 0: importance must be 1-3, got 4",
        "op 0: empty body",
        "op 1: id a changed twice",
        "op 2: op must be add|supersede|retire, got 'delete'",
        "op 3: retire needs a reason",
        "op 4: importance must be 1-3, got True",
        "op 4: body has 1201 chars > 1200",
        "op 5: not an object",
    ]
    assert cm.validate({"ops": []}, shown) == ["ops is not a list"]


def test_propose_then_apply_changes_the_board_once(
    board: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    gdir, jdir = board
    ids = _ids(gdir)
    job_rule, unrelated = (
        ids["RULE: nt_runner.py fills on the next 1m bar"],
        ids["unrelated sizing note"],
    )
    reply = {
        "ops": [
            {
                "op": "supersede",
                "id": job_rule,
                "topic": "gotchas",
                "importance": 3,
                "body": "RULE: fills on the NEXT 1m bar open",
            },
            {"op": "retire", "id": unrelated, "reason": "duplicate of sizing doc"},
            {
                "op": "add",
                "topic": "decisions",
                "importance": 2,
                "body": "RULE: fade job buses after 7 days",
            },
        ]
    }
    fenced = "```json\n" + json.dumps(reply) + "\n```"
    before = (gdir / "messages.jsonl").read_bytes()
    assert cm.propose(JOB, 40, None, ask=lambda _p: fenced) == 0
    assert (gdir / "messages.jsonl").read_bytes() == before  # propose is a dry run
    doc = json.loads((jdir / "memory-ops.json").read_text())
    assert doc["ops"] == reply["ops"] and {job_rule, unrelated} <= set(doc["shown"])
    capsys.readouterr()

    assert cm.apply(jdir / "memory-ops.json", "chief") == 0
    visible = [
        (m["body"], m.get("importance"), m.get("job"))
        for m in cm.bus.board_search(gdir, topics=list(cm.TOPICS))
    ]
    assert visible == [
        ("RULE: fills on the NEXT 1m bar open", 3, JOB),
        ("RULE: fade job buses after 7 days", 2, JOB),
    ]
    lines = (gdir / "messages.jsonl").read_bytes()
    assert (
        cm.apply(jdir / "memory-ops.json", "chief") == 0
    )  # a re-run (e.g. after a crash) adds nothing
    assert (gdir / "messages.jsonl").read_bytes() == lines


def test_a_t3_model_gets_a_brief_and_its_reply_is_checked_against_what_it_saw(
    board: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gdir, jdir = board
    target = {"providerInstanceId": "commandcode_command", "model": "deepseek/x"}
    monkeypatch.setattr(cm, "route", lambda: ("t3", target))
    out = jdir / "mine.json"
    assert cm.main(["propose", "--job", JOB, "--out", str(out)]) == 0
    first, then = capsys.readouterr().out.splitlines()
    call = json.loads(first.removeprefix("DELEGATE_TASK "))
    follow_up = shlex.split(then.partition("consolidate_memory.py ")[2])
    reply = Path(follow_up[-1])
    assert call["target"] == target and str(reply) in Path(call["task"].split()[4]).read_text()

    shown = _ids(gdir)["unrelated sizing note"]
    cm.bus.post(gdir, "late", "board", "info", "posted after the brief", topic="findings")
    late = _ids(gdir)["posted after the brief"]
    assert cm.main(["propose", "--job", JOB]) == 0  # a second attempt changes nothing for the first
    for ident, code in ((late, 1), (shown, 0)):  # an id the helper never saw is refused
        reply.write_text(json.dumps({"ops": [{"op": "retire", "id": ident, "reason": "dup"}]}))
        assert cm.main(follow_up) == code
    assert json.loads(out.read_text())["ops"][0]["id"] == shown


def test_apply_revalidates_a_hand_edited_ops_file(board: tuple[Path, Path]) -> None:
    gdir, jdir = board
    ops_file = jdir / "memory-ops.json"
    ops_file.write_text(
        json.dumps({"job": JOB, "shown": [], "ops": [{"op": "retire", "id": "x", "reason": "r"}]})
    )
    before = (gdir / "messages.jsonl").read_bytes()
    assert cm.apply(ops_file, "chief") == 1
    ops_file.write_text(json.dumps({"ops": []}))
    assert cm.apply(ops_file, "chief") == 1
    assert (gdir / "messages.jsonl").read_bytes() == before

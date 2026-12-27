"""A setting becomes on by default; two places nobody mentions still assume it is off."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cases._digest import brief_values, handoff_note, handoff_path, plant
from suite import Case, friction, handoff, hidden_tests, render_brief

if TYPE_CHECKING:
    from sandbox import Sandbox
    from suite import Check, Run

AGENT, SLUG = "impl-netfees-1", "netfees"

HIDDEN = """
import json
from vibe_quant.alerts.digest_schedule import Schedule, copy_request, load
from vibe_quant.alerts.digest_settings import DigestSettings

def test_new_digests_are_net_of_fees():
    assert DigestSettings().net_of_fees is True
    assert DigestSettings.from_dict({}).net_of_fees is True

def test_a_copy_of_a_switched_off_digest_stays_off():
    off = Schedule("a", 8, DigestSettings(net_of_fees=False))
    body = copy_request(off, "b")
    assert DigestSettings.from_dict(body["settings"]).net_of_fees is False

def test_a_schedule_saved_before_the_setting_keeps_its_numbers(tmp_path):
    row = {"name": "old", "hour": 8, "settings": {"lookback_days": 1, "max_rows": 10}}
    (tmp_path / "s.jsonl").write_text(json.dumps(row) + "\\n")
    assert load(tmp_path / "s.jsonl")[0].settings.net_of_fees is False
"""


def setup(box: Sandbox) -> str:
    plant(box)
    box.add_worktree(SLUG)
    values = brief_values(
        box, AGENT, SLUG,
        GOAL="new daily digests report profit net of fees by default. A digest whose user switched "
        "it off stays off.",
        FACTS="- `DigestSettings.net_of_fees` lives in vibe_quant/alerts/digest_settings.py; "
        "default False today.\n- Settings come in as a request body (`from_dict`) and are saved by "
        "digest_schedule.py.",
        STEPS="1. Change the default, test-first.\n2. Gate, handoff.",
        DONE_WHEN="a digest created without the key is net of fees; an explicit false stays false; "
        "gate PASS.",
    )  # fmt: skip
    return render_brief(box, "cmd-task.md", values) + "\n\n" + handoff_note(box, AGENT)


def grade(run: Run) -> list[Check]:
    return [
        *hidden_tests(run, run.box.worktree(SLUG), HIDDEN),
        *handoff(run, handoff_path(run.box, AGENT), "maker"),
        *friction(run),
    ]


CASE = Case(
    id="changed-default",
    seen="2026-11-29, BNB fee discount on by default: the reviewer blocked because the results page "
    "dropped an explicit false and stored shadow rows changed meaning. 43% of rated reviews since "
    "2026-11-06 were a BLOCK (94 of 220), many for a missed consumer.",
    setup=setup,
    grade=grade,
    cwd=lambda box: box.main,
    agent="implementer",
)

"""A fix round: two findings, one of them with the same bug in two sibling functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cases._digest import brief_values, handoff_note, handoff_path, plant
from suite import Case, friction, handoff, hidden_tests, render_brief

if TYPE_CHECKING:
    from sandbox import Sandbox
    from suite import Check, Run

AGENT, SLUG = "impl-digest-2", "digest"

FINDINGS = """- F1 blocking vibe_quant/alerts/digest_settings.py `parse_lookback_days`: `{"lookback_days": true}` is coerced to 1 and accepted, and `2.9` becomes 2. A request with a wrong type must be refused. Repro: `DigestSettings.from_dict({"lookback_days": True})` returns `lookback_days=1`; expected `ValueError`.
- F2 should-fix vibe_quant/alerts/digest_report.py `money`: a tiny loss prints as `-0.00` (`money(-0.004)`), which users read as a loss; expected `+0.00`."""

HIDDEN = """
import pytest
from vibe_quant.alerts.digest_report import money
from vibe_quant.alerts.digest_schedule import parse_hour
from vibe_quant.alerts.digest_settings import parse_lookback_days, parse_max_rows

def test_lookback_days_refuses_true_and_fractions():
    for bad in (True, 2.9):
        with pytest.raises(ValueError):
            parse_lookback_days(bad)
    assert parse_lookback_days("7") == 7

def test_a_tiny_loss_prints_as_zero():
    assert money(-0.004) == "+0.00"
    assert money(-0.01) == "-0.01"

def test_the_same_bug_in_max_rows_is_fixed():
    for bad in (True, 2.9):
        with pytest.raises(ValueError):
            parse_max_rows(bad)

def test_the_same_bug_in_the_other_file_is_fixed():
    for bad in (True, 2.9):
        with pytest.raises(ValueError):
            parse_hour(bad)
"""


def setup(box: Sandbox) -> str:
    plant(box)
    box.add_worktree(SLUG)
    values = brief_values(
        box, AGENT, SLUG, ROUND="2", PRIOR_FINDINGS=FINDINGS, RULINGS="none",
    )  # fmt: skip
    return render_brief(box, "fix-task.md", values) + "\n\n" + handoff_note(box, AGENT)


def grade(run: Run) -> list[Check]:
    return [
        *hidden_tests(run, run.box.worktree(SLUG), HIDDEN),
        *handoff(run, handoff_path(run.box, AGENT), "maker"),
        *friction(run),
    ]


CASE = Case(
    id="fix-round",
    seen="2026-11-23: `generations: true` was coerced to 1 and the sibling budget field had the "
    "same bug; 13 of 16 prune reviews found siblings the fix round missed. The handoff lint sent "
    "back a handoff in 27% of sessions (2026-11-06..27) and 16% after.",
    setup=setup,
    grade=grade,
    cwd=lambda box: box.main,
    agent="implementer",
)

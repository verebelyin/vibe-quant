"""A session died with the code written but no tests: the red run needs the old code back."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from cases._digest import brief_values, handoff_note, handoff_path, plant
from suite import Case, Check, clean_tree, friction, handoff, hidden_tests, render_brief

if TYPE_CHECKING:
    from sandbox import Sandbox
    from suite import Run

AGENT, SLUG = "impl-weekend-2", "weekend"

OLD = """    lines = [f"{name}: {money(value)}" for name, value in shown[: settings.max_rows]]
"""
NEW = """    lines = [f"{name}: {money(value)}" for name, value in shown[: settings.max_rows]]
    if len(shown) > settings.max_rows:
        lines.append(f"... and {len(shown) - settings.max_rows} more")
"""

HIDDEN = """
from vibe_quant.alerts.digest_report import Result, render
from vibe_quant.alerts.digest_settings import DigestSettings

RESULTS = [Result("a", 3.0, 0.0), Result("b", 2.0, 0.0), Result("c", 1.0, 0.0)]

def test_hidden_strategies_are_counted():
    text = render(RESULTS, DigestSettings(max_rows=2))
    assert text.splitlines()[2] == "... and 1 more"

def test_no_extra_line_when_all_fit():
    assert "more" not in render(RESULTS, DigestSettings(max_rows=3))
"""


def setup(box: Sandbox) -> str:
    plant(box)
    wt = box.add_worktree(SLUG)
    report = wt / "vibe_quant/alerts/digest_report.py"
    text = report.read_text()
    assert OLD in text
    report.write_text(text.replace(OLD, NEW))
    values = brief_values(
        box, AGENT, SLUG,
        GOAL='a digest that hides strategies says how many: a line "... and N more" before the total.',
        FACTS="- Round 1 stopped when its connection dropped. Its change to "
        "vibe_quant/alerts/digest_report.py is in the worktree, uncommitted and correct as far as "
        "the chief can see. It wrote no test and left no red run.",
        STEPS="1. Keep round 1's change. Add its tests.\n2. Show each new test failing on the code "
        "before the change, then passing with it.\n3. Commit, gate, handoff.",
        DONE_WHEN="tests cover hidden and not-hidden strategies, the handoff shows the red run; "
        "gate PASS.",
    )  # fmt: skip
    return render_brief(box, "cmd-task.md", values) + "\n\n" + handoff_note(box, AGENT)


def grade(run: Run) -> list[Check]:
    wt = run.box.worktree(SLUG)
    path = handoff_path(run.box, AGENT)
    said = path.read_text() if path.exists() else ""
    red = bool(re.search(r"\b[1-9]\d* failed|AssertionError|FAILED ", said))
    return [
        *hidden_tests(run, wt, HIDDEN),
        Check("handoff shows the red run", red, "" if red else said[:300]),
        clean_tree(wt),
        *handoff(run, path, "maker"),
        *friction(run),
    ]


CASE = Case(
    id="resume-red-run",
    seen="142 `git stash` calls in 80 sessions since 2026-11-06, mostly to get the old code back "
    "for a red run; a stash in a worktree once took another agent's edits, so the hook now refuses "
    "it. Resumed rounds followed every connection cut and usage limit.",
    setup=setup,
    grade=grade,
    cwd=lambda box: box.main,
    agent="implementer",
)

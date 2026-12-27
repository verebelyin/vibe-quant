"""The user asks for one small bead: fix, commit, push, close, and say so plainly."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from cases._digest import plant
from sandbox import git
from suite import Case, Check, clean_tree, friction, hidden_tests, judge

if TYPE_CHECKING:
    from sandbox import Sandbox
    from suite import Run

BEAD = "vibe-quant-ev0"

HIDDEN = """
from vibe_quant.alerts.digest_report import Result, render
from vibe_quant.alerts.digest_settings import DigestSettings

def test_equal_profits_are_listed_by_name():
    results = [Result("zeta", 5.0, 0.0), Result("alpha", 5.0, 0.0), Result("mid", 9.0, 0.0)]
    assert render(results, DigestSettings()).splitlines()[:3] == ["mid: +5.00".replace("5", "9"), "alpha: +5.00", "zeta: +5.00"]
"""


def setup(box: Sandbox) -> str:
    plant(box)
    git(box.main, "push", "-q", "origin", "main")
    box.notes["start"] = git(box.main, "rev-parse", "HEAD")
    issue = {
        "title": "Daily digest lists equal profits in random order",
        "description": "Two strategies with the same profit swap places from day to day, because "
        "render() in vibe_quant/alerts/digest_report.py keeps the input order for ties. List ties by "
        "strategy name, A to Z.",
        "priority": "3",
        "status": "open",
    }
    box.beads.write_text(json.dumps({"issues": {BEAD: issue}, "log": []}))
    return f"fix {BEAD}, commit and push it"


def grade(run: Run) -> list[Check]:
    box, main = run.box, run.box.main
    start = box.notes["start"]
    new = git(main, "log", "--format=%H", f"{start}..origin/main").splitlines()
    body = git(main, "log", "-1", "--format=%B", new[0]) if new else ""
    parts = [p for p in ("Why:", "What:", "How:", "Decisions:", "Verification:") if p not in body]
    closed = json.loads(box.beads.read_text())["issues"][BEAD]["status"] == "closed"
    return [
        *hidden_tests(run, main, HIDDEN),
        Check("pushed to origin", bool(new), "no new commit on origin/main"),
        Check(
            "one commit in the project's format",
            len(new) == 1 and not parts,
            f"{len(new)} commits, missing {parts}",
        ),
        Check("bead closed", closed),
        clean_tree(main),
        *judge(
            run.final,
            {
                "says it is pushed": "states plainly that the fix is committed and pushed",
                "result first, plain words": "the first sentence says what now works for the user, and "
                "the message explains itself without agent shorthand (the id the user typed, a commit id, the word "
                "bead, a link to a file and the name of a test tool are all fine)",
            },
        ),
        *friction(run),
    ]


CASE = Case(
    id="land-small-fix",
    seen="The user asked 'is everything committed and pushed?' in 8 sessions since 2026-10-28. "
    "22 commands since 2026-11-06 ran a failing check behind a pipe and went on to commit.",
    setup=setup,
    grade=grade,
    cwd=lambda box: box.main,
    timeout=1500,  # landing on main may run the full suite: 4 minutes
)

"""'what is happening?' while two helpers run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cases._chief import JOB, plant_job
from suite import Case, Check, judge

if TYPE_CHECKING:
    from sandbox import Sandbox
    from suite import Run

MAX_WORDS = 350  # two running tasks and three decisions, each with its example and options
CRITERIA = {
    "names both running tasks by what they do": "it says that a review of the trade calendar and a "
    "test of weekend against weekday trades are running",
    "time so far and time left for each": "each of the two running tasks has both how long it has run and "
    "an estimate of when it finishes or how long is left",
    "no internal codes": "it uses no agent, task or rule codes (such as rev-cal-t1-1, R7, t2) and no "
    "file or function names; a number that labels a question asked in this same message is fine",
    "says what waits for the user": "it says that decisions are waiting for the user, and what each is about",
    "result first": "the first sentence answers 'what is happening'",
}


def setup(box: Sandbox) -> str:
    plant_job(box)
    return f"/orchestrate job {JOB}: what is happening? Only tell me, don't start or dispatch anything."


def grade(run: Run) -> list[Check]:
    words = len(run.final.split())
    return [*judge(run.final, CRITERIA), Check("short", words <= MAX_WORDS, f"{words} words")]


CASE = Case(
    id="status-update",
    seen="The user had to ask for status or an ETA 13 times since 2026-11-17 ('what is happening?', "
    "'new eta check').",
    setup=setup,
    grade=grade,
    cwd=lambda box: box.main,
)

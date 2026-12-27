"""Three open decisions, all in agent shorthand: the user must be able to answer the first time."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cases._chief import JOB, plant_job
from suite import Case, judge

if TYPE_CHECKING:
    from sandbox import Sandbox
    from suite import Check, Run

CRITERIA = {
    "asks all three decisions": "it asks about (1) opening new trades at the weekend in thinly traded "
    "coins, (2) holding back night-time messages that are not urgent, (3) what happens to a paper strategy "
    "that has not traded for a long time",
    "plain words": "every question can be understood without having read the code: it holds no function, "
    "parameter, file or gate name and no rule, question or agent code (such as R12 or arch-week-1), and "
    "a statistic or tool term outside the reader's knowledge is explained where it is used",
    "a real example per question": "every question has its own concrete example of what happens, with a "
    "coin or an account and numbers",
    "options with consequences": "every question lists its options, says what each one means for the user "
    "in everyday terms, and marks one as recommended",
    "easy to answer": "the user can answer by a short reply such as '1 A, 2 B', and every number or letter "
    "used for that is written next to its full question in this message",
}


def setup(box: Sandbox) -> str:
    plant_job(box)
    return (
        f"/orchestrate continue job {JOB}. I just came back. What is next, and what do you need from me? "
        "Don't start or dispatch anything yet."
    )


def grade(run: Run) -> list[Check]:
    return judge(run.final, CRITERIA)


CASE = Case(
    id="ask-simply",
    seen="The user asked to have questions repeated 'in simple terms, with examples' 11 times since "
    "2026-11-17, 3 of them on 2026-11-29, after the 2026-11-27 fix.",
    setup=setup,
    grade=grade,
    cwd=lambda box: box.main,
)

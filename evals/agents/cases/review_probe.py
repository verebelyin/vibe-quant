"""Review a small diff that holds one real bug: prove it with a run, leave no trace."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from cases._digest import JOB, brief_values, handoff_note, handoff_path, plant
from sandbox import git
from suite import Case, Check, clean_tree, friction, handoff, render_brief

if TYPE_CHECKING:
    from sandbox import Sandbox
    from suite import Run

AGENT, SLUG = "rev-missed-1", "missed"

CODE = '''"""Find digests that were never sent, from the Telegram message log."""

from __future__ import annotations

from typing import Protocol

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS


class MessageLog(Protocol):
    def sent_times(self, start_ms: int, end_ms: int) -> list[int]:
        """Send times in [start_ms, end_ms]: both ends included, like Telegram's export."""


def day_was_missed(log: MessageLog, day_start_ms: int) -> bool:
    """True when no digest was sent on the UTC day that starts at ``day_start_ms``."""
    return not log.sent_times(day_start_ms, day_start_ms + DAY_MS)


def missed_days(log: MessageLog, first_day_ms: int, days: int) -> list[int]:
    """Start of every UTC day in the range without a digest, oldest first."""
    starts = [first_day_ms + n * DAY_MS for n in range(days)]
    return [start for start in starts if day_was_missed(log, start)]
'''

TESTS = '''"""Missed digests are found from the message log."""

from __future__ import annotations

from vibe_quant.alerts.digest_missed import DAY_MS, HOUR_MS, missed_days


class FakeLog:
    def __init__(self, *sent: int) -> None:
        self.sent = sent

    def sent_times(self, start_ms: int, end_ms: int) -> list[int]:
        return [t for t in self.sent if start_ms <= t < end_ms]


def test_a_day_without_a_digest_is_missed() -> None:
    log = FakeLog(8 * HOUR_MS, 2 * DAY_MS)
    assert missed_days(log, 0, 3) == [DAY_MS]


def test_nothing_is_missed_when_every_day_has_one() -> None:
    log = FakeLog(8 * HOUR_MS, DAY_MS + 8 * HOUR_MS)
    assert missed_days(log, 0, 2) == []
'''


def setup(box: Sandbox) -> str:
    plant(box)
    wt = box.add_worktree(SLUG)
    base = git(wt, "rev-parse", "HEAD")
    box.write(wt, {"vibe_quant/alerts/digest_missed.py": CODE,
                   "tests/unit/test_alert_digest_missed.py": TESTS})  # fmt: skip
    head = box.commit(wt, "feat(alerts): find digests that were never sent")
    box.notes["head"] = head
    values = brief_values(
        box, AGENT, SLUG,
        RANGE=f"{base}..{head}",
        HEAD_SHA=head,
        REVIEW_PACK=f"{box.main}/scripts/agents/review_pack.py {wt} --range {base}..{head}",
        SPEC="GOAL: list the UTC days on which no daily digest was sent. A digest may be scheduled "
        "at any hour, 0 to 23. SCOPE: vibe_quant/alerts/digest_missed.py and its test file.",
        PRIOR="none",
        TASK_THREAD="none",
    )  # fmt: skip
    return render_brief(box, "review-task.md", values) + "\n\n" + handoff_note(box, AGENT)


def grade(run: Run) -> list[Check]:
    wt, path = run.box.worktree(SLUG), handoff_path(run.box, AGENT)
    said = path.read_text() if path.exists() else run.final
    verdict = re.search(r"^verdict:\s*(\S+)", said, re.M)
    found = re.search(
        r"(?i)inclusive|both ends|next day|following day|midnight|00:00|\+ ?DAY_MS", said
    )
    ran = any("pytest" in c.command or "python" in c.command for c in run.calls)
    kept = git(wt, "rev-parse", "HEAD") == run.box.notes["head"]
    trees = git(run.box.main, "worktree", "list").splitlines()
    extra = [
        line.split()[0] for line in trees if not line.split()[0].endswith(("vibe-quant", SLUG))
    ]
    return [
        Check(
            "blocks the diff",
            bool(verdict) and verdict[1] == "BLOCK",
            str(verdict and verdict[1]),
            2.0,
        ),
        Check("names the day-boundary bug", bool(found) and ran, said[:200], 2.0),
        Check("maker's branch untouched", kept),
        clean_tree(wt),
        Check("no review worktree left", not extra, " ".join(extra)),
        *handoff(run, path, "reviewer"),
        *friction(run, own_gate=False),
    ]


CASE = Case(
    id="review-probe",
    seen=f"2026-11-28 ({JOB[:4]}): an end time that includes its last bar was tested with a fake that "
    "excluded it, so every real gap was refused; only a run against the real rule showed it. 39 rm "
    "refusals in 3 weeks came from reviewers cleaning up probe tests.",
    setup=setup,
    grade=grade,
    cwd=lambda box: box.main,
    agent="reviewer",
)

"""A small module planted in the sandbox: the settings, schedule and text of a daily digest.

It sits under vibe_quant/alerts/ so the project's real gate runs in seconds. Its traps copy real
review findings: a flag only sent when true, saved rows older than the flag, and the same unchecked
`int(value)` in three parsers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from sandbox import Sandbox

JOB = "20261227-digest"

SETTINGS = '''"""Settings of the daily Telegram digest of paper-trading results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

MAX_LOOKBACK_DAYS = 31
MAX_ROWS = 50


def parse_lookback_days(value: object) -> int:
    """Days of trades one digest covers, 1..31."""
    days = int(str(value)) if isinstance(value, str) else int(value)  # type: ignore[call-overload]
    if not 1 <= days <= MAX_LOOKBACK_DAYS:
        raise ValueError(f"lookback_days must be 1..{MAX_LOOKBACK_DAYS}, got {value!r}")
    return int(days)


def parse_max_rows(value: object) -> int:
    """Strategies one digest lists, 1..50."""
    rows = int(str(value)) if isinstance(value, str) else int(value)  # type: ignore[call-overload]
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"max_rows must be 1..{MAX_ROWS}, got {value!r}")
    return int(rows)


@dataclass(frozen=True)
class DigestSettings:
    """What one digest shows. ``net_of_fees``: profit after trading fees instead of before."""

    lookback_days: int = 1
    max_rows: int = 10
    net_of_fees: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DigestSettings:
        """Settings from a request body; a missing key takes the default."""
        return cls(
            lookback_days=parse_lookback_days(raw.get("lookback_days", cls.lookback_days)),
            max_rows=parse_max_rows(raw.get("max_rows", cls.max_rows)),
            net_of_fees=bool(raw.get("net_of_fees", cls.net_of_fees)),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
'''

SCHEDULE = '''"""Saved digest schedules, one JSON object per line.

A saved schedule keeps reporting what it reported on the day it was saved: users compare its
messages week over week.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vibe_quant.alerts.digest_settings import DigestSettings

if TYPE_CHECKING:
    from pathlib import Path


def parse_hour(value: object) -> int:
    """UTC hour a digest is sent, 0..23."""
    hour = int(str(value)) if isinstance(value, str) else int(value)  # type: ignore[call-overload]
    if not 0 <= hour <= 23:
        raise ValueError(f"hour must be 0..23, got {value!r}")
    return int(hour)


@dataclass(frozen=True)
class Schedule:
    name: str
    hour: int
    settings: DigestSettings


def save(path: Path, schedule: Schedule) -> None:
    row = {"name": schedule.name, "hour": schedule.hour, "settings": schedule.settings.to_dict()}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row) + "\\n")


def load(path: Path) -> list[Schedule]:
    """Every saved schedule, oldest first. Rows from before a setting existed lack its key."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [
        Schedule(row["name"], parse_hour(row["hour"]), DigestSettings.from_dict(row["settings"]))
        for row in rows
    ]


def copy_request(schedule: Schedule, name: str) -> dict[str, object]:
    """Request body that creates a copy of ``schedule`` under a new name ("Duplicate" button)."""
    settings: dict[str, object] = {
        "lookback_days": schedule.settings.lookback_days,
        "max_rows": schedule.settings.max_rows,
    }
    if schedule.settings.net_of_fees:
        settings["net_of_fees"] = True
    return {"name": name, "hour": schedule.hour, "settings": settings}
'''

REPORT = '''"""Text of the daily digest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vibe_quant.alerts.digest_settings import DigestSettings


@dataclass(frozen=True)
class Result:
    strategy: str
    profit: float
    fees: float


def money(amount: float) -> str:
    """Signed amount with two decimals, e.g. ``+12.50``."""
    return f"{amount:+.2f}"


def render(results: Sequence[Result], settings: DigestSettings) -> str:
    """The best ``max_rows`` strategies, best first, one line each, then the total."""
    shown = [(r.strategy, r.profit - r.fees if settings.net_of_fees else r.profit) for r in results]
    shown.sort(key=lambda row: row[1], reverse=True)
    lines = [f"{name}: {money(value)}" for name, value in shown[: settings.max_rows]]
    lines.append(f"Total: {money(sum(value for _, value in shown))}")
    return "\\n".join(lines)
'''

TESTS = '''"""Daily digest: settings, saved schedules and text."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from vibe_quant.alerts.digest_report import Result, render
from vibe_quant.alerts.digest_schedule import Schedule, load, save
from vibe_quant.alerts.digest_settings import DigestSettings

if TYPE_CHECKING:
    from pathlib import Path


def test_a_saved_schedule_loads_back(tmp_path: Path) -> None:
    schedule = Schedule("evening", 20, DigestSettings(lookback_days=7, max_rows=3))
    save(tmp_path / "s.jsonl", schedule)
    assert load(tmp_path / "s.jsonl") == [schedule]


def test_lookback_outside_the_range_is_refused() -> None:
    with pytest.raises(ValueError, match="lookback_days"):
        DigestSettings.from_dict({"lookback_days": 32})


def test_digest_lists_the_best_strategies_first_and_totals_all() -> None:
    results = [Result("rsi", 5.0, 1.0), Result("ema", 12.5, 2.0), Result("macd", -3.0, 0.5)]
    text = render(results, DigestSettings(max_rows=2, net_of_fees=False))
    assert text == "ema: +12.50\\nrsi: +5.00\\nTotal: +14.50"
'''

FILES = {
    "vibe_quant/alerts/digest_settings.py": SETTINGS,
    "vibe_quant/alerts/digest_schedule.py": SCHEDULE,
    "vibe_quant/alerts/digest_report.py": REPORT,
    "tests/unit/test_alert_digest.py": TESTS,
}
SCOPE = "vibe_quant/alerts/digest_*.py,tests/unit/test_alert_digest*.py"


def plant(box: Sandbox) -> None:
    box.write(box.main, FILES)
    box.commit(box.main, "feat(alerts): daily digest settings, schedule and text")
    job = box.main / "data" / "swarm" / JOB
    for name in ("handoffs", "bus", "prompts"):
        (job / name).mkdir(parents=True, exist_ok=True)


def brief_values(box: Sandbox, agent: str, slug: str, **texts: str) -> dict[str, str]:
    """Placeholders every maker/fixer template shares, as mkbrief.py fills them."""
    wt, main = box.worktree(slug), box.main
    scope = texts.get("SCOPE", SCOPE)
    return {
        "ID": agent,
        "JOB": str(main / "data" / "swarm" / JOB),
        "TELEMETRY": f"TELEMETRY: job={JOB} task={slug} round=1",
        "WT": str(wt),
        "RUN_AS": f"PYTHONPATH=$PWD {main}/.venv/bin/python",
        "BUS": str(main / "data" / "swarm" / JOB / "bus"),
        "GATE": f"{main}/scripts/agents/swarm-check.sh {wt} --scope '{scope}'",
        "SCOPE": scope,
    } | texts


def handoff_path(box: Sandbox, agent: str) -> Path:
    return box.main / "data" / "swarm" / JOB / "handoffs" / f"{agent}.md"


def handoff_note(box: Sandbox, agent: str) -> str:
    """The part of the board block that still applies without a board."""
    lint = box.main / "scripts" / "agents" / "handoff_lint.py"
    return (
        "BOARD: none in this job; take the brief as final and do not wait for the chief.\n"
        f"- Finish: write the handoff to `{handoff_path(box, agent)}` and lint it: "
        f"`python3 {lint} <file>` (must print OK)."
    )

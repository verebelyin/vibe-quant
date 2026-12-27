"""Failure detectors over an agent's tool calls: the same code reads real history and eval runs.

A detector returns the offending calls. `history.py` runs them over past sessions (the real-world
rate each case cites); the cases run them over a sandboxed run (the eval rate).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@dataclass(frozen=True)
class Call:
    """One tool call: the shell command (or the JSON input of another tool) and its result."""

    tool: str
    command: str
    output: str
    is_error: bool


SHELL_TOOLS = frozenset({"Bash", "shell_command", "command_execution"})
_HEREDOC = re.compile(r"<<-?[ \t]*(['\"]?)(\w+)\1[^\n]*\n.*?^[ \t]*\2[ \t]*$", re.S | re.M)
# A test, lint or gate run in command position (not a `cat` or `rg` of its log).
_CHECK = re.compile(
    r"(?:-m (?:pytest|mypy)|bin/(?:pytest|mypy)|ruff check|ruff format --check|vitest run"
    r"|swarm-check\.sh\s+[/.\"$])"
)
_FAILED = re.compile(
    r"^(?:FAILED \S|ERROR \S+::|Found \d+ errors?\b|GATE FAIL|=+ .*\b\d+ (?:failed|errors?)\b)"
    r"|^\d+ failed\b",
    re.M,
)
# "EXIT=1", "exit code 2", or the agent's own label: "GATE_EXIT=1", "MINE=1".
_SHOWN = re.compile(
    r"(?m)^[A-Za-z_]+=[1-9]\d{0,2}$|\b(?:EXIT|exit|rc|RC|exit code)\s*[=:]?\s*[1-9]\d*\b"
)
_BACKGROUND = re.compile(r"[^\n;]*>\s*\S+(?:\s+2>&1)?\s*&(?![&>])")
_REFUSED = re.compile(
    r"\b(shell_guard|rm_guard|route_guard): |bd update --notes replaces|(removal safety check denied)"
)
_LINT_ROW = re.compile(r"^(?:MISSING|BAD) [a-z-]+: ", re.M)


def shell(calls: Sequence[Call]) -> list[Call]:
    return [call for call in calls if call.tool in SHELL_TOOLS]


def code(command: str) -> str:
    """The command without heredoc bodies: a script or a handoff text is data, not commands."""
    return _HEREDOC.sub(" ", command)


def is_check(call: Call) -> bool:
    """A check run in the foreground: one sent to the background with its own log has no exit
    code to lose."""
    return bool(_CHECK.search(_BACKGROUND.sub(" ", code(call.command))))


def failing_checks(calls: Sequence[Call]) -> list[Call]:
    return [c for c in shell(calls) if is_check(c) and _FAILED.search(c.output)]


def hidden_failures(calls: Sequence[Call]) -> list[Call]:
    """A failing test/lint/gate run the tool reported as success (a pipe ate the exit code) and
    whose output prints no exit code either."""
    return [c for c in failing_checks(calls) if not c.is_error and not _SHOWN.search(c.output)]


def refusals(calls: Sequence[Call]) -> list[Call]:
    """Calls a guard refused: each one costs a turn and a rewrite."""
    return [c for c in shell(calls) if len(c.output) < 1500 and _REFUSED.search(c.output)]


def handoff_rejections(calls: Sequence[Call]) -> list[Call]:
    """Handoff blocks sent to the lint that came back with missing or bad fields."""
    return [c for c in shell(calls) if "handoff_lint" in c.command and _LINT_ROW.search(c.output)]


def handoff_lints(calls: Sequence[Call]) -> list[Call]:
    return [
        c
        for c in shell(calls)
        if "handoff_lint" in code(c.command)
        and "--template" not in c.command
        and (_LINT_ROW.search(c.output) or re.search(r"^OK\b", c.output, re.M))
    ]


_GATE_ROW = re.compile(r"^FAIL ([a-z-]+):", re.M)


def gate_runs(calls: Sequence[Call]) -> list[Call]:
    return [c for c in shell(calls) if re.search(r"^GATE (?:PASS|FAIL)", c.output, re.M)]


def gate_rejections(calls: Sequence[Call]) -> list[Call]:
    """Gate runs that sent the work back: each one costs a fix and another gate run. The sandbox
    has no message board, so a FAIL of its inbox row alone is not the agent's."""
    failed = [c for c in gate_runs(calls) if re.search(r"^GATE FAIL", c.output, re.M)]
    return [c for c in failed if set(_GATE_ROW.findall(c.output)) != {"bus-inbox"}]


DETECTORS: dict[
    str, tuple[Callable[[Sequence[Call]], list[Call]], Callable[[Sequence[Call]], list[Call]]]
] = {
    # name: (offending calls, the calls that could have offended: a session without any is not counted)
    "hidden-failure": (hidden_failures, failing_checks),
    "guard-refusal": (refusals, shell),
    "gate-rejected": (gate_rejections, gate_runs),
    "handoff-rejected": (handoff_rejections, handoff_lints),
}

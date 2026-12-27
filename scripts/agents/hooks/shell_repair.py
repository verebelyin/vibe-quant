"""Rewrites shell_guard.py applies to a command instead of refusing it or letting it mislead.

- a backtick in an unquoted heredoc body is escaped: the text arrives as written instead of being
  run (21 refusals 2026-11-06..12-27, nearly all while writing a handoff).
- `sed -i 's…'` gets the empty backup suffix macOS needs.
- a test, lint, type or gate run whose exit code would be lost (`pytest | tail`, `mypy; git status`)
  prints `CHECK FAILED, exit code N` and, in a pipe, fails the pipe: 441 of 1,604 such runs failed
  while the tool reported success, and some went on to commit.
- a command with a heredoc keeps the tool's open stdin, so a later `rg <pattern>` without a path
  reads it and waits forever: stdin is closed first.

Only text the scanner fully understands is touched; a command that reads `pipestatus` handles its
exit codes itself.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field

_OPENER = re.compile(r"<<(-?)[ \t]*(?:'([^'\n]+)'|\"([^\"\n]+)\"|(\\?)([A-Za-z_][\w.-]*))")
_BACKTICK = re.compile(r"(?<!\\)((?:\\\\)*)`")
_CHECK = re.compile(
    r"^(\s*(?:(?:do|then|else|\{)\s+)*)"  # kept in front of the rewritten command
    r"(?:(?:[A-Za-z_]\w*=\S*|env|time|(?:\S*/)?timeout(?:\s+-\S+)*\s+\d\S*|uv\s+run|pnpm(?:\s+exec)?|npx|bash)\s+)*"
    r"(?:[\"']?[^\s'\"=]+[\"']?\s+(?:-\w\s+)*-m\s+(?:pytest|mypy|ruff\s+(?:check|format\s+--check))\b"
    r"|[\"']?(?:[^\s'\"=]*/)?(?:(?:pytest|mypy|vitest|tsc|swarm-check\.sh)[\"']?(?=\s|$)"
    r"|ruff[\"']?\s+(?:check|format\s+--check)\b))"
)
_PIPES = {"|", "|&"}


@dataclass
class _Scan:
    """What a command consists of, as offsets into its text."""

    bodies: list[tuple[int, int]] = field(default_factory=list)  # unquoted heredoc bodies
    marks: list[tuple[int, str]] = field(default_factory=list)  # top-level separators
    heredocs: list[int] = field(default_factory=list)  # where a heredoc opens
    balanced: bool = True


def _body_end(text: str, start: int, word: str, tabs: bool) -> tuple[int, int] | None:
    """(start, end) of the terminator line; None without one (then it was no heredoc)."""
    at = start
    while at <= len(text):
        stop = text.find("\n", at)
        stop = len(text) if stop < 0 else stop
        line = text[at:stop]
        if (line.lstrip("\t") if tabs else line) == word:
            return at, stop
        at = stop + 1
    return None


def _scan(text: str) -> _Scan:
    found = _Scan()
    stack: list[str] = []  # '"' inside double quotes, ')' inside (…) or $(…)
    pending: list[tuple[str, bool, bool]] = []  # (terminator, strip tabs, plain)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
        elif c == "\n" and pending:
            for word, tabs, plain in pending:
                body = _body_end(text, i + 1, word, tabs)
                if body is not None:
                    if plain:
                        found.bodies.append((i + 1, body[0]))
                    i = body[1]
            pending = []
            if not stack:
                found.marks.append((i, "\n"))
            i += 1
        elif text.startswith("$(", i):
            stack.append(")")
            i += 2
        elif stack and stack[-1] == '"':
            if c == '"':
                stack.pop()
            i += 1
        elif c == "'":
            end = text.find("'", i + 1)
            if end < 0:
                found.balanced = False
                return found
            i = end + 1
        elif c in '"(':
            stack.append('"' if c == '"' else ")")
            i += 1
        elif c == ")":
            if stack:
                stack.pop()
            i += 1
        elif c == "#" and (i == 0 or text[i - 1] in " \t\n;"):
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif text.startswith("<<<", i):
            i += 3
        elif c == "<" and (m := _OPENER.match(text, i)):
            plain = m.group(5) is not None and not m.group(4)
            pending.append((m.group(2) or m.group(3) or m.group(5), bool(m.group(1)), plain))
            found.heredocs.append(i)
            i = m.end()
        elif not stack and c in ";&|\n":
            if c == "&" and (text[i - 1 : i] in {"<", ">"} or text.startswith("&>", i)):
                i += 1  # a redirection: 2>&1, &>file
                continue
            two = text[i : i + 2]
            mark = two if two in {"&&", "||", "|&", ";;"} else c
            found.marks.append((i, mark))
            i += len(mark)
        else:
            i += 1
    found.balanced = not stack
    return found


def _parts(text: str, scan: _Scan) -> list[tuple[int, int, str]]:
    """(start, end, separator after it) of every top-level simple command."""
    parts, start = [], 0
    for at, mark in [*scan.marks, (len(text), "")]:
        parts.append((start, at, mark))
        start = at + len(mark)
    return parts


def _escape_backticks(text: str) -> str:
    for start, end in reversed(_scan(text).bodies):
        text = text[:start] + _BACKTICK.sub(r"\1\\`", text[start:end]) + text[end:]
    return text


def gnu_sed_in_place(words: list[str]) -> bool:
    """`sed ... -i <word>` where <word> is not '' or a `.suffix` (BSD takes it as the suffix)."""
    for at, word in enumerate(words):
        if word != "sed" and not word.endswith("/sed"):
            continue
        args = words[at + 1 :]
        if "-i" in args:
            nxt = args[args.index("-i") + 1 : args.index("-i") + 2]
            return bool(nxt) and nxt[0] != "" and not nxt[0].startswith(".")
    return False


def _suffix_sed(text: str) -> str:
    for start, end, _ in reversed(_parts(text, _scan(text))):
        try:
            words = shlex.split(text[start:end])
        except ValueError:
            continue
        if gnu_sed_in_place(words):
            fixed = re.sub(
                r"(\bsed\b.*?\s-i)(?=\s)", r"\1 ''", text[start:end], count=1, flags=re.S
            )
            text = text[:start] + fixed + text[end:]
    return text


def _show_lost_failures(text: str) -> str:
    scan = _scan(text)
    parts = _parts(text, scan)
    if not scan.balanced or "pipestatus" in text.lower():
        return text
    edits: list[tuple[int, int, str]] = []
    for n, (a, b, _) in enumerate(parts):
        piped_into = n > 0 and parts[n - 1][2] in _PIPES
        check = _CHECK.match(text[a:b])
        if piped_into or check is None or any(a <= h < b for h in scan.heredocs):
            continue
        last = n
        while parts[last][2] in _PIPES:
            last += 1
        if parts[last][2] == "&":
            continue  # a background job reports through its own log
        piped, end = last > n, parts[last][1]
        overwritten = any(
            sep in {";", "\n", "||"} and text[stop + len(sep) :].strip()
            for _, stop, sep in parts[last:]
        )
        if not piped and not overwritten:
            continue
        shown = (
            f"{{ {text[a + check.end(1) : b].strip()}\n__rc=$?; [ $__rc -eq 0 ] || "
            'echo "CHECK FAILED, exit code $__rc" >&2; (exit $__rc); }'
        )
        if piped:
            shown = f"( set -o pipefail; {shown} {text[b:end].strip()} )"
        edits.append((a, end, f"{check[1] or ' '}{shown} "))
    for a, end, new in reversed(edits):
        text = text[:a] + new + text[end:]
    return text


def repair(command: str, *, checks: bool) -> str:
    """The command with every known slip fixed; ``checks`` also makes lost failures visible."""
    command = _suffix_sed(_escape_backticks(command))
    if not checks:
        return command
    waits = _scan(command).heredocs and re.search(r"\brg\b", command)
    return ("exec </dev/null\n" if waits else "") + _show_lost_failures(command)

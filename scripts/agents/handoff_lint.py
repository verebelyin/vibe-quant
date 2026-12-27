#!/usr/bin/env python3
"""Check a swarm handoff block for the fields the orchestrator counts.

    handoff_lint.py [--role maker|reviewer|research] [--mutants] <file | ->
    handoff_lint.py --template maker|reviewer|research      # print a block to fill in

`--template` prints the contract (docs/orchestration/README.md#handoff-contract) with the
role's required lines already in place: 6 of 13 makers in the 2026-11-03 jobs failed lint on
the first try (mostly no `_gate-logs/` LOG path) and agents grepped the README for the format.

Finds the LAST `## Handoff` block and prints `OK` (exit 0), or one
`MISSING <field>: <detail>` / `BAD <field>: <detail>` line per problem (exit 1). Field keys are
matched case-insensitively; values are compared case-sensitively after stripping.

Always required:
    status:   done | blocked | failed | needs-decision
    evidence: at least one following `- ` item (not required when status is blocked)
    improve:  present, any value (a bare `none` is fine)
Maker blocks with `status: done` (not reviewer) also require, anywhere in the block, a `GATE PASS` line and a
`_gate-logs/` LOG path (a maker once reported done with "GATE: see the swarm-check run below").
A research agent (alpha-scout, backtest-operator, strategy-author, architect; `--role research`, or a
`role:` that contains one of those ids) runs no gate: that block instead needs at least one
`- ` bullet under `artifacts:`; each bullet's first path-like token (holds a `/`, or is a bare
`name.ext`; absolute, or relative to the main checkout) must exist on disk (its tickets/YAML/reports
stay untracked): `MISSING artifact: <path>`. A bullet with no path (`- none`) is refused too.
A research block that is also a checker still needs verdict + fix-route.
Every cited LOG must exist (a relative path is read from the main checkout) and end with swarm_check's
`HEAD <sha> TREE <tree>` + GATE lines; at least one must end `GATE PASS` with the tree of a commit sha
cited in the block (`git rev-parse <sha>^{tree}`, so a message-only amend still matches; a TREE `dirty`
gate never does). 61 of 204 LOGs cited by makers in Oct 14-28 did not exist.
A gate that FAILed only on rows the chief ruled harmless counts when the block cites
`absorbed: <bus message id>` and that id is a chief message whose body says "absorbed" (searched in
`data/swarm/*/bus/messages.jsonl` under the main checkout); the FAIL LOG must still be on the tree of a
cited commit. Makers handed off `blocked` with a done round twice in one job for want of this.
A `done` maker block reporting findings (`fixed: <id> ...`) needs, for each id, a
`sibling-scan: <id> <rg command> -> <N> sites (...)` line in the block — 13 of 16 prune
reviews found a bug whose siblings the fix round missed, so a fixer says where it looked.
With `--mutants` such a maker block also needs mutate.py's summary `MUTANTS compared=N lost=0
errors=0` with N >= 1 (13 of 16 prune reviews found a kill the round had lost). Brief text no
longer triggers it (any brief naming `--compare-rev` did).
Checker blocks also require (with `--role reviewer`, or when the block's `role:` contains
"review" / "verifier", starts with "risk-" or "ver-", or contains "risk-officer" / "overfit-auditor" — so the real
`risk-midnight-1`, `risk-officer (risk-paper2-1)` and `risk-closeall-1 (risk-officer, ...)` forms count):
    verdict:    PASS | SHOULD-FIX | BLOCK | FAIL | VETO | REJECT | INSUFFICIENT   (exactly one token: qualifiers go in claims)
    fix-route:  deepseek | sonnet | architect | none   (architect: a design review; the line may sit just above the block)
A BLOCK verdict also needs an `open:` bullet naming a blocking finding (`B<n>`, `F<n>` or the word
`blocking`): rv-vc-b-1 kept B1-B5 only in a table and mkbrief --prior-from dropped them all.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType

_HEADING = re.compile(r"^##\s+handoff\s*$", re.IGNORECASE)
_ANY_HEADING = re.compile(r"^#{1,6}\s")
_FIELD = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_-]*)\s*:[ \t]*(.*)$")
_BULLET = re.compile(r"^\s*-\s")
_MUTANTS_CLEAN = re.compile(r"MUTANTS compared=([1-9]\d*) lost=0 errors=0\b")
_FIXED = re.compile(r"^\s*(?:[-*]\s+)?fixed\s*:\s*([A-Za-z0-9_.-]+)", re.IGNORECASE)
_SIBLING_SCAN = (
    r"^\s*(?:[-*]\s+)?sibling-scan\s*:\s*{name}(?![A-Za-z0-9_.-]).*(?:->|→)\s*\d+\s+site"
)
_GATE_LOG = re.compile(r"[^\s`'\"(]*_gate-logs/[^\s`'\")\]]+\.log")
_SHA = re.compile(r"(?<![0-9A-Za-z_])[0-9a-f]{7,40}(?![0-9A-Za-z_])")
_TRAILER = re.compile(r"^HEAD (\S+) TREE (\S+)$")
_BLOCKER = re.compile(r"\b[BF]\d+\b|\b(?i:blocking)\b")  # also mkbrief.py's prior-from check
_TOP_FIELD = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*\s*:")

_STATUSES = ("done", "blocked", "failed", "needs-decision")
_VERDICTS = ("PASS", "SHOULD-FIX", "BLOCK", "FAIL", "VETO", "REJECT", "INSUFFICIENT")
_FIX_ROUTES = ("deepseek", "sonnet", "architect", "none")
_VERDICT_HINT = "one token; put qualifiers in claims"

_BLOCK = "the last '## Handoff' block"
NO_GATED_COMMIT = (
    f"BAD gate: no commit cited in {_BLOCK} has the tree a PASSing LOG gated (cite the gated"
    " commit sha; TREE 'dirty'/'moved' = the gate read edits no commit holds)"
)


def _fields(block: list[str]) -> dict[str, tuple[int, str]]:
    found: dict[str, tuple[int, str]] = {}
    for index, line in enumerate(block):
        match = _FIELD.match(line)
        if match is not None:
            found.setdefault(match.group(1).lower(), (index, match.group(2).strip()))
    return found


def _has_bullet(block: list[str], evidence: tuple[int, str] | None) -> bool:
    if evidence is None:
        return False
    for line in block[evidence[0] + 1 :]:
        if _BULLET.match(line):
            return True
        if line.strip():
            return False
    return False


def _fix_route(fields: dict[str, tuple[int, str]], above: list[str]) -> str | None:
    if "fix-route" in fields:
        return fields["fix-route"][1]
    for line in reversed(above):
        match = _FIELD.match(line)
        if match is not None and match.group(1).lower() == "fix-route":
            return match.group(2).strip()
    return None


def _enum(problems: list[str], name: str, value: str | None, allowed: tuple[str, ...]) -> None:
    if value is None:
        problems.append(f"MISSING {name}: no '{name}:' line in or just above {_BLOCK}")
    elif value not in allowed:
        problems.append(f"BAD {name}: {value!r} is not one of {', '.join(allowed)}")


def _open_text(block: list[str], open_field: tuple[int, str]) -> str:
    """The ``open:`` field: its inline value and the lines up to the next top-level field
    outside a fence."""
    index, inline = open_field
    lines = [inline]
    in_fence = False
    for line in block[index + 1 :]:
        if not in_fence and _TOP_FIELD.match(line):
            break
        if line.startswith("```"):
            in_fence = not in_fence
        lines.append(line)
    return "\n".join(lines)


def _fixed_ids(block: list[str]) -> list[str]:
    """Finding ids the block reports as fixed, in first-mention order."""
    ids: list[str] = []
    for line in block:
        match = _FIXED.match(line)
        if match is not None and match.group(1) not in ids:
            ids.append(match.group(1))
    return ids


def _has_sibling_scan(block: list[str], finding: str) -> bool:
    """A ``sibling-scan: <finding> ... -> <N> sites`` line for exactly this id."""
    pattern = re.compile(_SIBLING_SCAN.format(name=re.escape(finding)), re.IGNORECASE)
    return any(pattern.match(line) for line in block)


def _main_root() -> Path:
    """The main checkout (gate LOGs live there), also when this script runs from a worktree."""
    here = Path(__file__).resolve().parent
    proc = subprocess.run(
        ["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
    )
    common = proc.stdout.strip()
    return Path(common).parent if proc.returncode == 0 and common else here.parents[1]


def _tree(sha: str, cwd: Path) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(cwd), "rev-parse", "--verify", "--quiet", f"{sha}^{{tree}}"],
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def _trailer(log: Path) -> tuple[str, str] | None:
    """(TREE, GATE line) from the LOG's last two non-blank lines, or None without them."""
    lines = [line for line in log.read_text(errors="replace").splitlines() if line.strip()]
    match = _TRAILER.match(lines[-2]) if len(lines) >= 2 else None
    return (match.group(2), lines[-1]) if match else None


# an old bus id; on the board store also a board id (digits; opaque: never ordered or compared
# as numbers). Elsewhere digits stay prose (`absorbed: 3 nits`), as before the board store.
_ABSORB_WORD = re.compile(r"\b(absorbed|waived)\b", re.IGNORECASE)  # the chief's ruling word
_ABSORBED = re.compile(r"absorbed:\s*([0-9a-f]{16}-\d{4})")
_ABSORBED_BOARD = re.compile(r"absorbed:\s*([0-9a-f]{16}-\d{4}|\d+(?![0-9A-Za-z_.-]))")


def _bus_module() -> ModuleType:
    """bus.py, loaded lazily by path: bus.py loads this file by path on every done post."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "handoff_lint_bus", Path(__file__).with_name("bus.py")
    )
    assert spec is not None and spec.loader is not None
    bus = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bus)
    return bus


def _absorbed_ids(body: str) -> list[str]:
    """The ruling ids cited as `absorbed: <id>`; board ids only on the board store."""
    board = "absorbed:" in body and _bus_module().store_kind() == "board"
    return list(dict.fromkeys((_ABSORBED_BOARD if board else _ABSORBED).findall(body)))


def _board_message(msg_id: str) -> dict[str, object] | None:
    """On the board store (SWARM_STORE=board): the old-shape message behind ``msg_id`` (a
    legacy-id label or a board id), else None. A handoff that cites no ruling needs no board.
    A board that cannot be read exits (bus: ... unreachable), never a silent miss."""
    if _bus_module().store_kind() != "board":
        return None
    import board_store  # on sys.path: bus.py puts its own dir there

    hit = board_store.lookup(msg_id)
    if hit is None:
        return None
    mapped: list[dict[str, object]] = board_store.map_messages([hit], prefix=board_store.ns())
    return mapped[0] if mapped else None


def _ruling(root: Path, msg_id: str) -> dict[str, object] | None:
    """The bus message with this id: on the board store the board first, then any job bus
    file under the main checkout (old job buses stay on disk), or None."""
    on_board = _board_message(msg_id)
    if on_board is not None:
        return on_board
    for bus in sorted((root / "data" / "swarm").glob("*/bus/messages.jsonl")):
        try:
            text = bus.read_text(errors="replace")
        except OSError:
            continue
        if msg_id not in text:
            continue
        for line in text.splitlines():
            if msg_id not in line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict) and msg.get("id") == msg_id:
                return msg
    return None


def absorbed_problems(body: str, root: Path) -> tuple[bool, list[str]]:
    """(a valid chief 'absorbed' ruling is cited, problems with the cited ids)."""
    problems: list[str] = []
    ids = _absorbed_ids(body)
    for msg_id in ids:
        msg = _ruling(root, msg_id)
        if msg is None:
            problems.append(f"BAD gate: absorbed ruling {msg_id} is not on any job bus")
        elif msg.get("from") != "chief" or not _ABSORB_WORD.search(str(msg.get("body", ""))):
            problems.append(
                f"BAD gate: bus message {msg_id} is not a chief ruling saying 'absorbed'"
            )
    return bool(ids) and not problems, problems


def gate_log_problems(body: str, root: Path | None = None) -> list[str]:
    """The cited gate LOGs exist and one PASSed on the tree of a commit the block cites."""
    cited = list(dict.fromkeys(_GATE_LOG.findall(body)))
    if not cited:
        return ["BAD gate: '_gate-logs/' appears but no '_gate-logs/<name>.log' path is cited"]
    root = _main_root() if root is None else root
    problems: list[str] = []
    passed: dict[str, Path] = {}
    failed: dict[str, Path] = {}
    for raw in cited:
        log = Path(raw).expanduser()
        log = log if log.is_absolute() else root / log
        if not log.is_file():
            problems.append(f"BAD gate: cited LOG {raw} does not exist")
            continue
        trailer = _trailer(log)
        if trailer is None:
            problems.append(
                f"BAD gate: LOG {raw} does not end with 'HEAD <sha> TREE <tree>' and a GATE line"
                " (written before the gate recorded them: re-run the gate)"
            )
        elif trailer[1] == "GATE PASS":
            passed.setdefault(trailer[0], log)
        elif trailer[1].startswith("GATE FAIL"):
            failed.setdefault(trailer[0], log)
    if problems:
        return problems
    if not passed:
        absorbed, ruling_problems = absorbed_problems(body, root)
        if ruling_problems:
            return ruling_problems
        if not absorbed or not failed:
            return ["BAD gate: no cited LOG ends with 'GATE PASS'"]
        passed = failed
    cwd = next(iter(passed.values())).parent
    shas = dict.fromkeys(_SHA.findall(_GATE_LOG.sub(" ", body)))
    if any(_tree(sha, cwd) in passed for sha in shas):
        return []
    return [NO_GATED_COMMIT]


def check(
    text: str, role: str | None, mutants: bool = False, root: Path | None = None
) -> list[str]:
    lines = text.splitlines()
    headings = [i for i, line in enumerate(lines) if _HEADING.match(line)]
    if not headings:
        return ["MISSING handoff: no '## Handoff' block found"]
    start = headings[-1]
    end = next(
        (i for i in range(start + 1, len(lines)) if _ANY_HEADING.match(lines[i])), len(lines)
    )
    block = lines[start + 1 : end]
    fields = _fields(block)

    problems: list[str] = []
    status = fields.get("status")
    _enum(problems, "status", None if status is None else status[1], _STATUSES)

    blocked = status is not None and status[1] == "blocked"
    if not blocked and not _has_bullet(block, fields.get("evidence")):
        problems.append(f"MISSING evidence: no '- ' item follows 'evidence:' in {_BLOCK}")

    if "improve" not in fields:
        problems.append(f"MISSING improve: no 'improve:' line in {_BLOCK}")

    checker = role == "reviewer" or _is_reviewer(fields)
    research = role == "research" or _is_researcher(fields)
    done = status is not None and status[1] == "done"
    if done and research:
        problems.extend(artifact_problems(block, fields, root))  # also for a checker block
    if not checker and not research and done:
        body = "\n".join(block)
        if "GATE PASS" not in body and not _absorbed_ids(body):
            problems.append(f"MISSING gate: no 'GATE PASS' line in {_BLOCK}")
        if "_gate-logs/" not in body:
            problems.append(f"MISSING gate: no _gate-logs/ LOG path in {_BLOCK}")
        else:
            problems.extend(gate_log_problems(body, root))
        for finding in _fixed_ids(block):
            if not _has_sibling_scan(block, finding):
                problems.append(
                    f"MISSING sibling-scan: {finding}"
                    f" (one line: sibling-scan: {finding} <rg command> -> <N> sites (<fixed | why not>))"
                )
        if mutants and _MUTANTS_CLEAN.search(body) is None:
            problems.append(
                f"MISSING mutants: no 'MUTANTS compared=N lost=0 errors=0' line (mutate.py --compare-rev) in {_BLOCK}"
            )

    if checker:
        verdict = fields.get("verdict")
        if verdict is None:
            problems.append(f"MISSING verdict: no 'verdict:' line in or just above {_BLOCK}")
        elif verdict[1] not in _VERDICTS:
            problems.append(
                f"BAD verdict: {verdict[1]!r} is not one of {', '.join(_VERDICTS)}"
                f" ({_VERDICT_HINT})"
            )
        elif verdict[1] == "BLOCK":
            open_field = fields.get("open")
            if open_field is None or not _BLOCKER.search(_open_text(block, open_field)):
                problems.append(
                    "MISSING open: verdict BLOCK but no 'open:' bullet names a blocking finding"
                    " (B<n>, F<n> or 'blocking')"
                )
        _enum(problems, "fix-route", _fix_route(fields, lines[:start]), _FIX_ROUTES)

    return problems


_VERDICT_LINE = re.compile(r"^\s*verdict\s*:", re.IGNORECASE | re.MULTILINE)


def role_of(text: str) -> str | None:
    """The lint role of a handoff file: `reviewer` when it has a `verdict:` line, else None
    (the block's own fields decide). One rule for every done check (gate, chief.py step)."""
    return "reviewer" if _VERDICT_LINE.search(text) else None


def done_without_handoff(msgs: list[dict[str, object]], job: Path) -> list[tuple[str, str, str]]:
    """(agent, message id, problem) for every ``done`` message whose sender has no
    ``<job>/handoffs/<sender>.md`` or whose file fails :func:`check`; the chief's own skipped.

    Old-shape messages (bus._all), so the gate and chief.py status flag a raw `vb reply
    '[done] ...'` on the board exactly as a JSONL done post (bus.py refuses that one up front).
    """
    out: list[tuple[str, str, str]] = []
    verdicts: dict[str, str | None] = {}
    for msg in msgs:
        sender = str(msg.get("from"))
        if msg.get("kind") != "done" or sender == "chief":
            continue
        if sender not in verdicts:
            path = job / "handoffs" / f"{sender}.md"
            if not path.is_file():
                verdicts[sender] = f"{path} is missing"
            else:
                text = path.read_text(encoding="utf-8", errors="replace")
                problems = check(text, role_of(text))
                verdicts[sender] = f"{path} fails lint: {'; '.join(problems)}" if problems else None
        problem = verdicts[sender]
        if problem is not None:
            out.append((sender, str(msg.get("id")), problem))
    return out


_CHECKER_ROLES = ("risk-officer", "overfit-auditor", "verifier")
_RESEARCH_ROLES = ("alpha-scout", "backtest-operator", "strategy-author", "architect")
_ARTIFACT_STRIP = "`'\"<>()[],;:*"


def _is_researcher(fields: dict[str, tuple[int, str]]) -> bool:
    """The block's own ``role:`` names a research agent (no gate; deliverables are files)."""
    role = fields.get("role")
    if role is None:
        return False
    value = role[1].lower()
    return any(marker in value for marker in _RESEARCH_ROLES)


def _artifact_bullets(block: list[str], start: int) -> list[str]:
    """The ``- `` items under ``artifacts:``, up to the next top-level field or heading."""
    bullets: list[str] = []
    for line in block[start + 1 :]:
        if _ANY_HEADING.match(line):
            break
        if _BULLET.match(line):
            bullets.append(line)
        elif line.strip() and not line[:1].isspace():
            break  # the next field: `evidence:`, `claims:`, ...
    return bullets


_BARE_FILE = re.compile(r"^[\w.-]+\.[A-Za-z][A-Za-z0-9]{0,7}$")


def _path_token(bullet: str) -> str | None:
    """The first bullet token that names a path (holds a ``/`` or is ``name.ext``), quotes stripped."""
    for raw in bullet.split():
        token = raw.strip(_ARTIFACT_STRIP)
        if "/" in token or _BARE_FILE.match(token):
            return token
    return None


def artifact_problems(
    block: list[str], fields: dict[str, tuple[int, str]], root: Path | None = None
) -> list[str]:
    """A research handoff: at least one ``- `` artifact bullet, and every path in one exists.

    A research agent's deliverables (tickets, YAML, reports) stay untracked under the job
    dir, so existence on disk is the only proof it has; a relative path is read from the
    main checkout, where the job dir lives.
    """
    artifacts = fields.get("artifacts")
    if artifacts is None:
        return [f"MISSING artifacts: no 'artifacts:' line in {_BLOCK}"]
    bullets = _artifact_bullets(block, artifacts[0])
    if not bullets:
        return [f"MISSING artifacts: no '- ' item follows 'artifacts:' in {_BLOCK}"]
    root = _main_root() if root is None else root
    problems: list[str] = []
    for bullet in bullets:
        token = _path_token(bullet)
        if token is None:
            problems.append(f"MISSING artifact: no file path in {bullet.strip()!r}")
            continue
        path = Path(token).expanduser()
        path = path if path.is_absolute() else root / path
        if not path.exists():
            problems.append(f"MISSING artifact: {token}")
    return problems


def _is_reviewer(fields: dict[str, tuple[int, str]]) -> bool:
    """The block's own ``role:`` marks a checker verdict (reviewer, risk officer, overfit auditor)."""
    role = fields.get("role")
    if role is None:
        return False
    value = role[1].lower()
    return (
        "review" in value
        or value.startswith(("risk-", "ver-"))
        or any(marker in value for marker in _CHECKER_ROLES)
    )


_TEMPLATE_HEAD = """## Handoff
status: done
role: <agent id>
task: <one line>
artifacts:
  - <absolute path (probe scripts and their output too) | run id | bead id | commit sha | worktree + branch>
evidence:
"""
_TEMPLATE_MAKER = """  - `scripts/agents/swarm-check.sh <worktree> --scope '<globs>'` → GATE PASS
  - LOG <the absolute _gate-logs/ path the gate printed right above GATE PASS>
  - commit <sha whose tree the gate checked>
  - `<other command>` → <decisive output line, verbatim numbers>
"""
_TEMPLATE_REVIEWER = """  - `<command>` → <decisive output line, verbatim numbers>
verdict: <PASS | SHOULD-FIX | BLOCK>
fix-route: <deepseek | sonnet | architect | none>
"""
_TEMPLATE_RESEARCH = """  - `<command>` → <decisive output line; every metric with its run id>
"""
_TEMPLATE_TAIL = """claims:
  - <claim> — VERIFIED (<how>) | UNVERIFIED (<why not>)
open:
  - <follow-up, suspected bug, decision needed; one line each> | none
comms: asked=<n> dms=<n> replies=<n>; board posts relied on: <ids | none>
improve: <one change to a script, check or brief template that would have saved a round, with evidence> | none
"""


def template(role: str) -> str:
    """The handoff block to fill in for ``role`` (maker, reviewer or research)."""
    if role == "research":
        head = _TEMPLATE_HEAD.replace("role: <agent id>", "role: <role name> (<agent id>)")
        return head + _TEMPLATE_RESEARCH + _TEMPLATE_TAIL
    if role == "maker":
        return _TEMPLATE_HEAD + _TEMPLATE_MAKER + _TEMPLATE_TAIL
    tail = _TEMPLATE_TAIL.replace(
        "open:\n",
        "open:\n  - B1 blocking: <the finding, file:line>   (one per blocking finding when BLOCK)\n",
    )
    return _TEMPLATE_HEAD + _TEMPLATE_REVIEWER + tail


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="handoff_lint.py", description="Lint a swarm handoff block."
    )
    parser.add_argument(
        "--role", choices=("maker", "reviewer", "research"), help="force the required field set"
    )
    parser.add_argument(
        "--mutants", action="store_true", help="require a clean mutate.py --compare-rev summary"
    )
    parser.add_argument(
        "--template", choices=("maker", "reviewer", "research"), help="print a block to fill in and exit"
    )  # fmt: skip
    parser.add_argument("path", nargs="?", metavar="file|-", help="handoff file, or - for stdin")
    args = parser.parse_args(argv)
    if args.template:
        print(template(args.template), end="")
        return 0
    if args.path is None:
        parser.error("a handoff file (or -) is required unless --template is given")

    if args.path == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(args.path).read_text()
        except OSError as exc:
            print(f"MISSING handoff: cannot read {args.path}: {exc}")
            return 1

    problems = check(text, args.role, args.mutants)
    if problems:
        print("\n".join(problems))
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

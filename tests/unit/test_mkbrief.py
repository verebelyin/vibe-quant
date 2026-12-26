"""Tests for scripts/agents/mkbrief.py — the brief generator.

The CLI is driven end-to-end against throwaway git repos in tmp_path (glob
validation walks the --worktree filesystem; review mode runs real `git
merge-base`/`git rev-parse`), so no real project checkout is ever touched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tests.unit.conftest import BoardServer

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "agents" / "mkbrief.py"
_spec = importlib.util.spec_from_file_location("mkbrief", _SCRIPT)
assert _spec is not None and _spec.loader is not None
mkbrief = importlib.util.module_from_spec(_spec)
sys.modules["mkbrief"] = mkbrief
_spec.loader.exec_module(mkbrief)

# Hermetic, non-interactive git so a throwaway repo needs no config and no hooks.
_GIT_ENV = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "mkbrief",
    "GIT_AUTHOR_EMAIL": "mkbrief@test",
    "GIT_COMMITTER_NAME": "mkbrief",
    "GIT_COMMITTER_EMAIL": "mkbrief@test",
}

_TEMPLATE = """# Task: {TASK}
{TELEMETRY}

ID: {ID}
JOB: {JOB}
BUS: {BUS}
WT: {WT}
RUN_AS: {RUN_AS}
SCOPE: {SCOPE}
GATE: {GATE}
"""

_REVIEW_TEMPLATE = """# Review: {TASK}
{TELEMETRY}
BASE_SHA: {BASE_SHA}
HEAD_SHA: {HEAD_SHA}
RANGE: {RANGE}
REVIEW_PACK: {REVIEW_PACK}
"""


def _git(repo: Path, *args: str) -> str:
    drop = {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(_GIT_ENV)
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env
    )
    return out.stdout.strip()


def _build_repo(repo: Path) -> Path:
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "a.py").write_text("A = 1\n")
    (repo / "tests" / "unit" / "sub").mkdir(parents=True)
    (repo / "tests" / "unit" / "test_x.py").write_text("def test_x() -> None:\n    assert True\n")
    (repo / "tests" / "unit" / "sub" / "test_y.py").write_text(
        "def test_y() -> None:\n    assert True\n"
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


_REPO_TEMPLATE: Path | None = None


@pytest.fixture(scope="module", autouse=True)
def _repo_template_fixture(tmp_path_factory: pytest.TempPathFactory) -> None:
    """One committed base repo; each test gets a private copy (8ms) instead of a fresh
    `git init`+`add`+`commit` (131ms). Tests then branch/commit on their own copy."""
    global _REPO_TEMPLATE
    _REPO_TEMPLATE = _build_repo(tmp_path_factory.mktemp("mkbrief-template") / "wt")


def _repo(tmp_path: Path, name: str = "wt") -> Path:
    assert _REPO_TEMPLATE is not None, "the module template fixture did not run"
    repo = tmp_path / name
    shutil.copytree(_REPO_TEMPLATE, repo)
    return repo


def _job(tmp_path: Path) -> Path:
    job = tmp_path / "job"
    (job / "prompts").mkdir(parents=True)
    return job


def _template(tmp_path: Path, text: str = _TEMPLATE, name: str = "t.md") -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def _argv(
    job: Path,
    template: Path,
    *,
    request_id: str = "cc-rd-demo-1",
    scope: str = "a.py",
    worktree: Path | None = None,
    extra: list[str] | None = None,
) -> list[str]:
    args = ["--job", str(job), "--id", request_id, "--template", str(template)]
    if worktree is not None:
        args += ["--worktree", str(worktree)]
    if scope is not None:
        args += ["--scope", scope]
    return args + (extra or [])


def test_dispatch_text_carries_telemetry_and_file_exists_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    job = _job(tmp_path)
    template = _template(tmp_path)

    rc = mkbrief.main(_argv(job, template, request_id="cc-rd-demo-1", scope="a.py", worktree=repo))

    out_path = job / "prompts" / "cc-rd-demo-1.md"
    assert rc == 0
    assert out_path.exists()
    assert capsys.readouterr().out == (
        f"Read your brief at {out_path.resolve()} and follow it exactly.\n"
        "TELEMETRY: task=rd-demo round=1\n"
    )
    assert "TELEMETRY: task=rd-demo round=1" in out_path.read_text()


def test_review_mode_pins_merge_base_after_parent_moves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    fork = _git(repo, "rev-parse", "HEAD")
    _git(repo, "branch", "parent")

    _git(repo, "checkout", "-qb", "feat")
    (repo / "feat.py").write_text("FEAT = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "feat work")
    head = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-q", "parent")
    (repo / "parent.py").write_text("PARENT = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "parent moves on")
    parent_tip = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "feat")

    job = _job(tmp_path)
    template = _template(tmp_path, _REVIEW_TEMPLATE)
    rc = mkbrief.main(
        _argv(
            job,
            template,
            scope="a.py",
            worktree=repo,
            extra=["--review", "feat", "--parent", "parent"],
        )
    )

    assert rc == 0
    capsys.readouterr()
    text = (job / "prompts" / "cc-rd-demo-1.md").read_text()
    assert f"BASE_SHA: {fork}" in text
    assert f"HEAD_SHA: {head}" in text
    assert f"RANGE: {fork}..{head}" in text
    assert (
        f"REVIEW_PACK: python3 scripts/agents/review_pack.py {repo} --range {fork}..{head}" in text
    )
    assert parent_tip not in text


def test_refuses_to_overwrite_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    job = _job(tmp_path)
    template = _template(tmp_path)
    argv = _argv(job, template, worktree=repo)

    assert mkbrief.main(argv) == 0
    original = (job / "prompts" / "cc-rd-demo-1.md").read_text()
    capsys.readouterr()

    rc = mkbrief.main(argv)
    assert rc == 2
    assert "exists" in capsys.readouterr().err
    assert (job / "prompts" / "cc-rd-demo-1.md").read_text() == original

    assert mkbrief.main(argv + ["--force"]) == 0
    capsys.readouterr()


def _commit(repo: Path, fname: str) -> str:
    (repo / fname).write_text("X = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", fname)
    return _git(repo, "rev-parse", "HEAD")


def test_stacked_worktree_without_base_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _repo(tmp_path)
    _git(repo, "checkout", "-qb", "swarm/a")
    a_tip = _commit(repo, "a1.py")
    _git(repo, "checkout", "-qb", "swarm/b")
    _commit(repo, "b1.py")
    rc = mkbrief.main(_argv(_job(tmp_path), _template(tmp_path), worktree=repo))
    err = capsys.readouterr().err
    assert rc == 2
    assert "stacked worktree without .vq-base: pass --base <fork point>" in err
    assert a_tip in err
    assert not (tmp_path / "job" / "prompts" / "cc-rd-demo-1.md").exists()


# --- the verifier and research brief templates render ------------------------------------------

_PROMPTS = Path(__file__).resolve().parents[2] / "docs" / "orchestration" / "prompts"
_PLACEHOLDER = re.compile(r"\{[A-Z][A-Z0-9_]*\}")


@pytest.mark.parametrize(
    ("name", "request_id", "sets"),
    [
        ("verify-task.md", "ver-demo-1", {"EXTRA_CHECKS": "none"}),
        (
            "research-eval.md",
            "cc-demo-eval-1",
            {"GOAL": "evaluate S1", "FACTS": "none", "STEPS": "1. run it", "DONE_WHEN": "one run"},
        ),
    ],
)
def test_the_verifier_and_research_templates_render_without_placeholders(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    request_id: str,
    sets: dict[str, str],
) -> None:
    job = _job(tmp_path)
    argv = ["--job", str(job), "--id", request_id, "--template", str(_PROMPTS / name)]
    for key, value in sets.items():
        argv += ["--set", f"{key}={value}"]

    assert mkbrief.main(argv) == 0, capsys.readouterr().err
    text = (job / "prompts" / f"{request_id}.md").read_text()
    assert _PLACEHOLDER.findall(text) == []
    assert "Render: mkbrief.py" not in text


# --- board threads: one thread per task in job/<job> (R18-R21 of job 20261120-board) ------------

_BOARD_PROTO = _PROMPTS / "board-protocol.md"
_GOAL_TEMPLATE = _TEMPLATE + "GOAL: {GOAL}\n"
_MAIN_BIN = "/Users/verebelyin/projects/vibe-quant/scripts/agents/bin"
_OWN_BIN = str(Path(__file__).resolve().parents[2] / "scripts" / "agents" / "bin")


@pytest.fixture
def board(board_server: BoardServer, monkeypatch: pytest.MonkeyPatch) -> BoardServer:
    """The fixture board for in-process renders, in a channel namespace of its own."""
    for key in ("BOARD_URL", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, board_server.env[key])
    monkeypatch.setenv("SWARM_BOARD_NS", "t" + uuid.uuid4().hex[:12])
    return board_server


def _board_render(
    tmp_path: Path,
    request_id: str,
    goal: str = "ship the board",
    extra: list[str] | None = None,
    template: str = _GOAL_TEMPLATE,
) -> int:
    argv = _argv(
        _job(tmp_path) if not (tmp_path / "job").exists() else tmp_path / "job",
        _template(tmp_path, template),
        request_id=request_id,
    )
    argv += ["--set", f"GOAL={goal}", "--append", str(_BOARD_PROTO), *(extra or [])]
    rc: int = mkbrief.main(argv)
    return rc


def _brief(tmp_path: Path, request_id: str) -> str:
    return (tmp_path / "job" / "prompts" / f"{request_id}.md").read_text()


def _board_block(text: str) -> str:
    return text[text.index("BOARD (") :]


def _block_commands(text: str) -> tuple[str, list[str]]:
    """(the export line, every other `vb`/`q=` command of the rendered BOARD block), runnable here."""
    spans = [s.replace(_MAIN_BIN, _OWN_BIN) for s in re.findall(r"`([^`]+)`", _board_block(text))]
    export = next(s for s in spans if s.startswith("export BOARD_URL="))
    return export, [s for s in spans if s.startswith(("vb ", "q=$("))]


def _ask_and_wait(commands: list[str]) -> tuple[str, str, str]:
    """(the whole one-call ask, its `q=... && echo` half, its `vb wait` half)."""
    whole = next(c for c in commands if c.startswith("q="))
    ask, wait = whole.rsplit(" && vb wait ", 1)
    return whole, ask, "vb wait " + wait


def _sh(shell: str, script: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [shell, "-c", script], env=env, capture_output=True, text=True, timeout=120, check=False
    )


def _seed_kb(board: BoardServer) -> None:
    """`vb read kb/ ...` needs a kb channel: the real board has one from the import."""
    out = board.vb(
        "post",
        "kb/gotchas",
        "RULE: seed",
        "--label",
        "state=live",
        "--idempotency-key",
        "seed-kb",
        profile="chief",
    )
    assert out.returncode == 0, out.stderr


@pytest.mark.slow(
    reason="every block command as a real vb process (~0.2 s each) in a real bash/zsh"
)
@pytest.mark.parametrize("shell", ["/bin/bash", "/bin/zsh"])
def test_every_board_block_command_runs_unchanged(
    tmp_path: Path, board: BoardServer, shell: str
) -> None:
    """One shell run of every command, as written; the chief answers between the ask and the wait."""
    _seed_kb(board)
    assert _board_render(tmp_path, "cc-dash-1") == 0
    export, commands = _block_commands(_brief(tmp_path, "cc-dash-1"))
    whole, ask, wait = _ask_and_wait(commands)
    assert len(commands) == 6, commands
    lines = [export, *(f'{c} >/dev/null; echo "rc=$?"' for c in commands if c != whole)]
    lines += [
        ask,
        "BOARD_PROFILE=chief vb reply \"$q\" 'take a' >/dev/null",
        f'{wait}; echo "rc=$?"',
    ]

    out = _sh(shell, "\n".join(lines), board.env)

    assert re.findall(r"^rc=\d+$", out.stdout, re.M) == ["rc=0"] * 6, (out.stdout, out.stderr)
    assert "take a" in out.stdout


def test_prior_from_pastes_findings_written_outside_open(tmp_path: Path) -> None:
    """A BLOCK handoff whose open: only names B1-B2 still hands the fixer both bodies."""
    handoff = tmp_path / "rev-x-1.md"
    handoff.write_text(
        "## Handoff\nverdict: BLOCK\nopen:\n  - Blocking B1-B2 must be fixed.\n\n"
        "## Verdict 2\n- **B1 · Blocking · a.py:3.** cache keeps a stale PASS.\n  repro: x\n"
        "- **B2 · Blocking · b.py:9.** fixture change is not selected.\n\n## Repros\n"
    )
    lines, problems = mkbrief.prior_piece(handoff)
    assert problems == []
    text = "\n".join(lines)
    assert "cache keeps a stale PASS.\n  repro: x" in text
    assert "fixture change is not selected." in text


def test_a_fix_task_holds_at_most_four_findings(tmp_path: Path) -> None:
    handoff = tmp_path / "rev-x-1.md"
    handoff.write_text(
        "## Handoff\nverdict: BLOCK\nopen:\n"
        + "".join(f"  - B{n} blocking a{n}.py:3 wrong\n" for n in range(1, 6))
    )
    paths = [str(handoff)]
    text, problems = mkbrief.prior_findings(paths)
    assert text == "" and "5 findings in one fix task (max 4)" in problems[0]
    text, problems = mkbrief.prior_findings(paths, ["B1", "B4"])
    assert problems == [] and "a1.py" in text and "a4.py" in text and "a2.py" not in text
    assert "(3 other findings belong to other tasks: leave them alone)" in text
    assert mkbrief.prior_findings(paths, ["B9"])[1] == [
        "prior-from: --findings B9: no such finding"
    ]
    assert "a5.py" in mkbrief.prior_findings(paths, many="one function")[0]


def test_a_refused_review_goes_to_the_next_model_and_a_maker_never_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, models = _job(tmp_path), tmp_path / "models.json"
    entry = {"runtime": "t3", "enabled": True, "until": None}
    names = {k: {**entry, "target": {"model": f"m-{k}"}} for k in ("gpt", "opus")}
    route = ["gpt", "opus"]
    models.write_text(json.dumps({"models": names, "routes": {"reviewer": route, "maker": route}}))
    monkeypatch.setenv("VQ_MODELS_JSON", str(models))
    template = _template(tmp_path, "{ID}\n")

    def render(ident: str, *extra: str) -> int:
        return mkbrief.main(_argv(job, template, request_id=ident, extra=list(extra)))

    assert render("rev-a-1", "--route", "reviewer") == 0
    assert render("rev-b-1", "--route", "reviewer", "--refused-by", "gpt") == 0
    assert render("cc-a-1", "--route", "maker", "--refused-by", "gpt") == 2
    used = [
        json.loads((job / "prompts" / f"{ident}.delegate.json").read_text())["target"]["model"]
        for ident in ("rev-a-1", "rev-b-1")
    ]
    assert used == ["m-gpt", "m-opus"]


def test_an_order_code_brief_must_list_its_edge_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, job = _repo(tmp_path), _job(tmp_path)
    (repo / "vibe_quant" / "paper").mkdir(parents=True)
    (repo / "vibe_quant" / "paper" / "node.py").write_text("N = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "node")
    template = _template(tmp_path, _TEMPLATE + "FACTS: {FACTS}\n")
    scope = "vibe_quant/paper/node.py"

    def render(facts: str, *extra: str) -> int:
        args = ["--set", f"FACTS={facts}", "--force", *extra]
        return mkbrief.main(_argv(job, template, scope=scope, worktree=repo, extra=args))

    rows = "".join(f"| case {n} | flat |\n" for n in range(5))
    assert render("none") == 2
    assert "SCOPE touches order code (vibe_quant/paper/node.py)" in capsys.readouterr().err
    assert render("| Case | Expected |\n|---|---|\n" + rows) == 0
    assert render("none", "--no-input-table", "log text only") == 0


def test_a_reviewer_posts_findings_in_the_reviewed_task_thread(
    tmp_path: Path, board: BoardServer
) -> None:
    """The user follows a task in its own thread: a reviewer's [finding] replies go there."""
    assert _board_render(tmp_path, "cc-dash-1") == 0
    maker_thread = re.search(r"Your thread is (\d+)", _brief(tmp_path, "cc-dash-1"))
    template = _GOAL_TEMPLATE + "FINDINGS {TASK_THREAD} OWN {THREAD}\n"
    assert _board_render(tmp_path, "rev-dash-1", template=template) == 0
    brief = _brief(tmp_path, "rev-dash-1")
    found = re.search(r"FINDINGS (\d+) OWN (\d+)", brief)
    assert maker_thread is not None and found is not None, brief
    assert found.group(1) == maker_thread.group(1) != found.group(2)


def test_verifier_gate_has_no_bus_and_generated_client_needs_no_input_table(tmp_path: Path) -> None:
    """A verifier has no task thread (its bus-inbox row would FAIL: ver-c3-1, ver-null-1), and
    orval output under frontend/src/api/generated/ is never hand-edited, so no input table
    (R-c3t4-2: narrowing that scope missed orval's satellite files)."""
    bus = tmp_path / "bus"
    bus.mkdir()
    maker = mkbrief.gate_command("/wt", "a.py", "abc", bus, "cc-x-1")
    verifier = mkbrief.gate_command("/wt", "a.py", "abc", bus, "ver-x-1")
    assert f"--bus {bus} --bus-agent cc-x-1" in maker
    assert "--bus" not in verifier and "--full" in verifier
    generated = "frontend/src/api/generated/models/validationResult.ts"
    router = "vibe_quant/dsl/validator.py"
    assert mkbrief._input_table_scope_paths(
        ["frontend/src/api/generated/**", router], [generated]
    ) == [router]


# --- --design --task: the architect's task section and contract rows, verbatim ------------------

_DESIGN = """# Design

## 3. Contract table

| # | Input | Exact outcome | Owner |
|---|---|---|---|
| R1 | a | one | T1 |
| R2 | b | two | T2 |
| R3 | c | three | T2 |
| R3b | c' | three-b | T2 |
| R4 | d | four | T2 |
| R5 | e | five | T3 |

## 4. Task plan

### T2 — the middle task
- SCOPE: `a.py`, `+b.py`.
- Contract: R2–R3, R4 (TS).

### T2a — not this one
- Contract: R5.
"""


def test_design_task_appends_its_section_and_named_rows_verbatim(tmp_path: Path) -> None:
    """A brief's own FACTS paraphrased the design wrongly (retro: 67 improve lines); the
    design's section and every row its Contract line names travel verbatim, and only those."""
    design = tmp_path / "design.md"
    design.write_text(_DESIGN)
    job = _job(tmp_path)
    argv = _argv(
        job,
        _template(tmp_path),
        worktree=_repo(tmp_path),
        extra=["--design", str(design), "--task", "T2"],
    )
    assert mkbrief.main(argv) == 0
    text = (job / "prompts" / "cc-rd-demo-1.md").read_text()
    assert text.endswith(
        f"DESIGN (verbatim from {design.resolve()} — wins over any paraphrase above)\n\n"
        "### T2 — the middle task\n"
        "- SCOPE: `a.py`, `+b.py`.\n"
        "- Contract: R2–R3, R4 (TS).\n\n"
        "| # | Input | Exact outcome | Owner |\n"
        "|---|---|---|---|\n"
        "| R2 | b | two | T2 |\n"
        "| R3 | c | three | T2 |\n"
        "| R3b | c' | three-b | T2 |\n"
        "| R4 | d | four | T2 |\n"
    )


@pytest.mark.parametrize(
    ("task", "contract", "needle"),
    [("T9", "R2", "task T9: no '### T9' or '**T9' header"), ("T2", "R2, R7", "R7")],
)
def test_design_task_refuses_a_missing_header_or_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], task: str, contract: str, needle: str
) -> None:
    design = tmp_path / "design.md"
    design.write_text(_DESIGN.replace("R2–R3, R4 (TS)", contract))
    job = _job(tmp_path)
    argv = _argv(
        job,
        _template(tmp_path),
        worktree=_repo(tmp_path),
        extra=["--design", str(design), "--task", task],
    )
    assert mkbrief.main(argv) == 2
    assert needle in capsys.readouterr().err
    assert not (job / "prompts" / "cc-rd-demo-1.md").exists()


def test_a_brief_without_scope_takes_the_design_tasks_or_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two makers were sent out with an empty SCOPE because the design held it, not the call;
    a third brief failed on a row tagged with the question it answers."""
    design = tmp_path / "design.md"
    design.write_text(_DESIGN.replace("`+b.py`", "`c.py` (new)").replace("| R3 |", "| R3 [Q1a] |"))
    repo, template = _repo(tmp_path), _template(tmp_path)
    job = _job(tmp_path)
    brief = job / "prompts" / "cc-rd-demo-1.md"
    for empty in ("", " + ,"):
        assert mkbrief.main(_argv(job, template, scope=empty, worktree=repo)) == 2
        assert "no --scope" in capsys.readouterr().err
    assert not brief.exists()

    extra = ["--design", str(design), "--task", "T2"]
    assert mkbrief.main(_argv(job, template, scope="", worktree=repo, extra=extra)) == 0
    text = brief.read_text()
    assert "--scope 'a.py,c.py'" in text
    assert "| R3 [Q1a] | c | three | T2 |" in text


def test_a_review_brief_names_who_calls_the_changed_function(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.py").write_text(
        "def pick() -> int:\n    return 1\n\n\ndef same() -> int:\n    return 2\n"
    )
    (repo / "b.py").write_text("from a import pick, same\n\nX = pick() + same()\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    _git(repo, "checkout", "-qb", "feat")
    (repo / "a.py").write_text((repo / "a.py").read_text().replace("return 1", "return 3"))
    _git(repo, "commit", "-qam", "change pick")
    job = _job(tmp_path)
    argv = _argv(
        job,
        _template(tmp_path, _REVIEW_TEMPLATE),
        worktree=repo,
        extra=["--review", "feat", "--parent", "main"],
    )
    assert mkbrief.main(argv) == 0
    text = (job / "prompts" / "cc-rd-demo-1.md").read_text()
    assert text.endswith("get what it relies on?):\n- pick (a.py): b.py:1, b.py:3\n")


def test_a_budgeted_scope_file_gets_its_word_headroom(tmp_path: Path) -> None:
    """A maker whose SCOPE doc was already at its word budget had its commit refused by the
    hook (4 improve lines): the brief says how many words are left."""
    from tests.unit.test_steering_budget import BUDGETS

    repo = _repo(tmp_path)
    (repo / "docs" / "claude").mkdir(parents=True)
    (repo / "docs" / "claude" / "engine-modes.md").write_text("one two\nthree\n")
    job = _job(tmp_path)
    assert (
        mkbrief.main(_argv(job, _template(tmp_path), scope="a.py,docs/claude/*.md", worktree=repo))
        == 0
    )
    budget = BUDGETS["docs/claude/engine-modes.md"]
    text = (job / "prompts" / "cc-rd-demo-1.md").read_text()
    assert f"- docs/claude/engine-modes.md: 3/{budget} words (headroom {budget - 3})\n" in text

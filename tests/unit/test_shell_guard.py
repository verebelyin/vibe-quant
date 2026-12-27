import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts/agents/hooks/shell_guard.py"
_spec = importlib.util.spec_from_file_location("shell_guard", _PATH)
assert _spec and _spec.loader
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


@pytest.mark.parametrize(
    "command",
    [
        "pkill -f swarm-check",
        "cd /x && pkill -9f pytest",
        "killall python3",
        "while pgrep -f 'discovery run' >/dev/null; do sleep 5; done",
        "until ! pgrep -lf foo; do sleep 1; done",
        'AB="agent-browser --session vq-ui"; $AB open http://localhost:5188',
        "V='.venv/bin/python -m pytest' && cd x && ${V} -q",
    ],
)
def test_known_footguns_are_blocked(command: str) -> None:
    assert guard.reason(command)


@pytest.mark.parametrize(
    "command",
    [
        "kill 1234",
        "pkill -x vite",
        "pgrep -f uvicorn",
        "while kill -0 $pid; do sleep 5; done",
        "cat > /tmp/b.md <<'EOF'\nrun `scripts/x.sh` first\nEOF",
        'cat <<"EOF"\n`x`\nEOF',
        "cat <<EOF\nplain $HOME text\nEOF",
        "rg -n 'pkill -f' docs",
        "python3 - <<<'print(1)'",
        "git commit -F - <<'EOF'\nblocks while/until pgrep -f loops and pkill -f\nEOF",
        "sed -i '' 's/a/b/' f.py",
        "sed -i.bak 's/a/b/' f.py",
        "sed -i .bak 's/a/b/' f.py",
        "sed -n '1,5p' f.py",
        'rg -n "sed -i \'s" docs',
        'D="/tmp/a b"; ls "$D"; cd $D',
        'F="a.py b.py"; for f in $F; do echo $f; done',
        "bash -c 'AB=\"vb read\"; $AB kb/'",
    ],
)
def test_safe_commands_pass(command: str) -> None:
    assert guard.reason(command) is None


def _repaired(command: str, mode: str = "bypassPermissions") -> str:
    """The command the hook lets through: its rewrite, or the original when it says nothing."""
    payload = {"tool_name": "Bash", "tool_input": {"command": command}, "permission_mode": mode}
    out = subprocess.run(
        [sys.executable, str(_PATH)], input=json.dumps(payload), capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    if not out.stdout:
        return command
    answer = json.loads(out.stdout)["hookSpecificOutput"]
    assert "permissionDecision" not in answer  # a repair never approves anything
    return str(answer["updatedInput"]["command"])


def _run(command: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    shell = shutil.which("zsh") or "bash"
    return subprocess.run([shell, "-c", command], cwd=cwd, capture_output=True, text=True)


@pytest.fixture
def box(tmp_path: Path) -> Path:
    """A folder with a failing and a passing stand-in for a check."""
    for name, code in (("pytest", 1), ("mypy", 0)):
        tool = tmp_path / name
        tool.write_text(f"#!/bin/sh\necho one; echo two\nexit {code}\n")
        tool.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize(
    ("command", "written"),
    [
        ("V=7; cat > f <<EOF\nrun `date` $V \\`x\\`\nEOF", "run `date` 7 `x`\n"),
        ("cat > f <<-EOF\n\tsee `date`\n\tEOF", "see `date`\n"),
        ('printf %s "$(cat <<E\na `date`\nE\n)" > f', "a `date`"),
        ("cat > f <<'EOF'\ncat <<E\n`date`\nE\nEOF", "cat <<E\n`date`\nE\n"),
        ("printf 'a\\n' > f; sed -i 's/a/b/' f", "b\n"),
        ("printf 'a\\n' > f; sed -i -e 's/a/`/' f", "`\n"),
    ],
)
def test_text_arrives_as_it_was_written(command: str, written: str, tmp_path: Path) -> None:
    """A backtick in a heredoc body used to be refused; GNU `sed -i` fails on macOS."""
    done = _run(_repaired(command, "default"), tmp_path)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "f").read_text() == written


@pytest.mark.parametrize(
    ("command", "code"),
    [
        ("./pytest -q 2>&1 | tail -1", 1),
        ("set -o pipefail; ./pytest | tail -1; echo done", 0),
        ("./pytest; echo done", 0),
        ('B=$PWD; "$B/pytest" -q; echo done', 0),
        ("./pytest > log 2>&1\ncat log", 0),
        ("X=1 ./pytest | tail -1 && echo COMMITTED", 1),
        ("for f in a b; do ./pytest $f | tail -1; done; echo done", 0),
    ],
)
def test_a_failing_check_is_always_visible(command: str, code: int, box: Path) -> None:
    """441 of 1,604 piped or chained checks failed while the tool reported success."""
    done = _run(_repaired(command), box)
    assert "CHECK FAILED, exit code 1" in done.stderr
    assert done.returncode == code
    assert "COMMITTED" not in done.stdout


@pytest.mark.parametrize(
    "command",
    [
        "./mypy | tail -1; echo done",
        "./mypy && echo done",
        "echo './pytest | tail'",
        "cat <<'E'\n./pytest | tail\nE",
        "./pytest | tail -1; echo ${pipestatus[1]}",
        "./pytest > log 2>&1 &\nwait; echo $((1<<2))",
    ],
)
def test_other_commands_behave_as_before(command: str, box: Path) -> None:
    before, after = _run(command, box), _run(_repaired(command), box)
    assert (after.returncode, after.stdout, after.stderr) == (
        before.returncode,
        before.stdout,
        before.stderr,
    )


def test_a_search_without_a_path_does_not_wait_for_stdin_after_a_heredoc(tmp_path: Path) -> None:
    """Two eval runs and one real session hung on it until the tool's time limit."""
    (tmp_path / "f.txt").write_text("needle\n")
    command = _repaired("cat <<E\ntext\nE\nrg needle | head -1")
    shell = shutil.which("zsh") or "bash"
    with subprocess.Popen(
        [shell, "-c", command],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        assert proc.stdout
        try:
            proc.wait(timeout=20)  # stdin stays open: rg would read it
        finally:
            proc.kill()
        assert proc.stdout.read() == "text\nf.txt:needle\n"


def test_checks_keep_their_text_where_permission_rules_match_on_it() -> None:
    assert _repaired("pytest | tail", "default") == "pytest | tail"


def test_hook_blocks_with_exit_2_and_reason_on_stderr() -> None:
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": "pkill -f swarm-check"}})
    out = subprocess.run(
        [sys.executable, str(_PATH)], input=payload, capture_output=True, text=True
    )
    assert out.returncode == 2
    assert "kill the pid you started" in out.stderr


def test_stash_is_blocked_in_a_linked_worktree_only(tmp_path: Path) -> None:
    """A maker's `git stash pop` took another worktree's edits: they share one stash list."""
    main, linked = tmp_path / "main", tmp_path / "wt"
    (main / ".git").mkdir(parents=True)
    (linked / "sub").mkdir(parents=True)
    (linked / ".git").write_text("gitdir: ../main/.git/worktrees/wt\n")
    for command in (
        f"cd {linked} && git stash",
        f"cd {linked}/sub && git stash pop",
        f"git -C {linked} -c x.y=z stash push -m wip",
        "cd ../wt && git stash apply",
    ):
        assert guard.reason(command, main), command
    assert guard.reason("git stash drop", linked)
    for command in ("git stash pop", f"git -C {linked} stash list", f"cd {linked} && git status"):
        assert guard.reason(command, main) is None, command

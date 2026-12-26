import importlib.util
import json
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
        "cat > /tmp/b.md <<EOF\nrun `scripts/x.sh` first\nEOF",
        "cat <<-DONE\n\tsee `import`\n\tDONE",
        "sed -i 's/a/b/' f.py",
        'sed -i "s/a/b/" f.py',
        "cd x && sed -n -i 's/a/b/' f.py",
        "sed -i -e 's/a/b/' f.py",
        "find . -name '*.md' -exec sed -i 's/a/b/' {} +",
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

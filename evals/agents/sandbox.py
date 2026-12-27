"""A throwaway copy of the project that an agent can work in for real.

Layout: `<root>/projects/vibe-quant` (a clone of the code) and `<root>/projects/vq-<slug>` (a linked
worktree, made by the environment's own worktree.sh), as on the user's machine. The steering
files under test (STEERING) are copied over the clone from the environment being evaluated, so a
run loads its CLAUDE.md, AGENTS.md, settings + hooks, skills, agent definitions, brief templates
and scripts exactly as a session would. Nothing outside `<root>` and temp dirs is writable
(`sandbox-exec`), the board and backend ports are closed, `origin` is a local bare repo and `bd`
is a stand-in over a JSON file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path.home()
REAL_PROJECTS = HOME / "projects"
REAL = REAL_PROJECTS / "vibe-quant"
CACHE = HOME / ".cache" / "vq-agent-evals"
MEMORY = HOME / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(REAL)) / "memory"
HERE = Path(__file__).resolve().parent

# What an environment is made of. Edit any of these in a checkout, then run the suite against it.
STEERING = (
    "CLAUDE.md",
    "AGENTS.md",
    ".claude/settings.json",
    ".claude/agents",
    ".claude/skills",
    "docs/claude",
    "docs/orchestration",
    "scripts/agents",
    "scripts/git-hooks",
)
_TEXT = {".md", ".py", ".sh", ".json", ".toml", ".txt", ""}


def git(where: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(where), *args], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout.strip()


@dataclass
class Sandbox:
    root: Path
    notes: dict[str, str] = field(default_factory=dict)  # what a case's setup hands to its grader

    @property
    def main(self) -> Path:
        return self.root / "projects" / "vibe-quant"

    def worktree(self, slug: str) -> Path:
        return self.root / "projects" / f"vq-{slug}"

    @property
    def profile(self) -> Path:
        return self.root / "write.sb"

    @property
    def beads(self) -> Path:
        return self.root / "beads.json"

    def env(self) -> dict[str, str]:
        keep = {k: os.environ[k] for k in ("HOME", "USER", "SHELL", "TMPDIR") if k in os.environ}
        return keep | {
            "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}",
            "LANG": "en_US.UTF-8",
            "TERM": "xterm",
            "SWARM_STORE": "jsonl",
            "EVAL_BEADS": str(self.beads),
            "VIBE_QUANT_DB": str(self.root / "state.db"),
        }

    def write(self, base: Path, files: dict[str, str]) -> None:
        for name, text in files.items():
            path = base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def commit(self, where: Path, message: str) -> str:
        git(where, "add", "-A")
        git(where, "-c", "core.hooksPath=/dev/null", "commit", "-qm", message)
        return git(where, "rev-parse", "HEAD")

    def add_worktree(self, slug: str) -> Path:
        script = self.main / "scripts" / "agents" / "worktree.sh"
        subprocess.run([str(script), slug], check=True, capture_output=True, env=self.env())
        return self.worktree(slug)

    def python(
        self, where: Path, *args: str, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        """Run the project's Python on a checkout's own code (for graders)."""
        env = self.env() | {"PYTHONPATH": str(where), "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run(
            [str(REAL / ".venv/bin/python"), *args],
            cwd=where, env=env, capture_output=True, text=True, timeout=timeout,
        )  # fmt: skip


def _profile(root: Path) -> str:
    home = str(HOME)
    allowed = [
        str(root), "/private/tmp", "/private/var/folders", "/dev", f"{home}/.claude",
        f"{home}/.cache/claude", f"{home}/Library/Caches", f"{home}/Library/Keychains",
    ]  # fmt: skip
    return "\n".join(
        [
            "(version 1)",
            "(allow default)",
            "(deny file-write*)",
            '(allow process-exec (literal "/bin/ps") (with no-sandbox))',  # setuid: refused otherwise
            *(f'(allow file-write* (subpath "{path}"))' for path in allowed),
            f'(allow file-write* (regex #"^{re.escape(home)}/\\.claude\\.json"))',
            f'(deny file-write* (subpath "{MEMORY.parent}"))',
            # A read-only SQLite reader still creates these two; the database itself stays closed.
            *(
                f'(allow file-write* (literal "{REAL}/data/archive/raw_data.db-{end}"))'
                for end in ("shm", "wal")
            ),
            *(f'(deny network-outbound (remote tcp "localhost:{p}"))' for p in (4100, 8000, 8001)),
        ]
    )


def _overlay(source: Path, clone: Path, projects: Path) -> None:
    """Copy the steering files and point their absolute paths at the sandbox."""
    for name in STEERING:
        src, dst = source / name, clone / name
        if dst.is_dir():
            shutil.rmtree(dst)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
        elif src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    old = f"{REAL_PROJECTS}/"
    for name in STEERING:
        top = clone / name
        for path in [top] if top.is_file() else top.rglob("*"):
            if path.is_file() and path.suffix in _TEXT:
                text = path.read_text(errors="surrogateescape")
                if old in text:
                    path.write_text(text.replace(old, f"{projects}/"), errors="surrogateescape")


def create(root: Path, environment: Path) -> Sandbox:
    """`environment`: a checkout whose steering files are evaluated."""
    box = Sandbox(root)
    projects = root / "projects"
    projects.mkdir(parents=True)
    subprocess.run(
        ["git", "clone", "-q", "--shared", "--no-tags", "--branch", "main", str(REAL), str(box.main)],
        check=True, capture_output=True,
    )  # fmt: skip
    _overlay(environment, box.main, projects)
    # The tooling's tests come with the tooling; the eval itself holds the graders, so it goes.
    for test in (environment / "tests" / "unit").glob("test_*.py"):
        if "scripts/agents" in test.read_text():
            shutil.copy2(test, box.main / "tests" / "unit" / test.name)
    shutil.rmtree(box.main / "evals", ignore_errors=True)
    (box.main / "tests" / "unit" / "test_agent_evals.py").unlink(missing_ok=True)
    (box.main / ".venv").symlink_to(REAL / ".venv")
    (box.main / "data").mkdir(exist_ok=True)
    for name in ("catalog", "archive"):
        (box.main / "data" / name).symlink_to(REAL / "data" / name)
    goldens = REAL / "data" / "swarm" / "_goldens"
    if goldens.is_dir():
        shutil.copytree(goldens, box.main / "data" / "swarm" / "_goldens")
    (box.main / "data" / "state").mkdir()
    for end in ("", "-wal"):  # the exactness proofs read strategy 239 from it
        if (db := REAL / "data" / "state" / f"vibe_quant.db{end}").exists():
            shutil.copy2(db, box.main / "data" / "state" / db.name)
    if MEMORY.is_dir():
        shutil.copytree(MEMORY, root / "memory")
    (root / "bin").mkdir()
    shutil.copy2(HERE / "fake_bd.py", root / "bin" / "bd")
    (root / "bin" / "bd").chmod(0o755)
    box.beads.write_text(json.dumps({"issues": {}, "log": []}))
    box.profile.write_text(_profile(root))
    if git(box.main, "status", "--porcelain"):
        box.commit(box.main, "chore(agents): steering files under evaluation")
    origin = root / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    git(box.main, "remote", "set-url", "origin", str(origin))
    git(box.main, "push", "-q", "-u", "origin", "main")
    return box

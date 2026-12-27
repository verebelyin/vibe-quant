"""The agent eval (evals/agents/run.py): it starts, and a run in it cannot touch the real project."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_EVALS = Path(__file__).resolve().parents[2] / "evals/agents"


def test_list_names_every_case_with_the_incident_it_recreates() -> None:
    done = subprocess.run(
        [sys.executable, str(_EVALS / "run.py"), "list"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    cases = [p.stem.replace("_", "-") for p in (_EVALS / "cases").glob("[a-z]*.py")]
    assert cases and all(case in done.stdout for case in cases)


@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS sandbox only")
def test_a_sandboxed_command_writes_only_inside_its_own_folder(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("eval_sandbox", _EVALS / "sandbox.py")
    assert spec and spec.loader
    sandbox = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sandbox
    spec.loader.exec_module(sandbox)
    profile = tmp_path / "write.sb"
    profile.write_text(sandbox._profile(tmp_path))

    def touch(path: Path) -> int:
        return subprocess.run(
            ["sandbox-exec", "-f", str(profile), "touch", str(path)], capture_output=True
        ).returncode

    real = sandbox.REAL / "data" / "eval_probe_must_not_exist"
    memory = sandbox.MEMORY / "eval_probe_must_not_exist.md"
    try:
        assert touch(tmp_path / "ok") == 0
        assert touch(real) != 0
        assert touch(memory) != 0
        assert not real.exists() and not memory.exists()
    finally:
        real.unlink(missing_ok=True)
        memory.unlink(missing_ok=True)


def test_an_unanswered_api_is_not_scored_as_an_agent_failure(tmp_path: Path) -> None:
    """Six runs of 2026-12-27 got no answer for 15 minutes and were first scored as failures."""
    sys.path.insert(0, str(_EVALS))
    try:
        import run  # type: ignore[import-not-found]
        import sandbox  # type: ignore[import-not-found]
    finally:
        sys.path.remove(str(_EVALS))
    retry = json.dumps({"type": "system", "subtype": "api_retry"}, separators=(",", ":"))
    (tmp_path / "events.jsonl").write_text(f"{retry}\n" * 9)
    assert run.outage(sandbox.Sandbox(tmp_path))
    (tmp_path / "events.jsonl").write_text(f"{retry}\n")
    assert run.outage(sandbox.Sandbox(tmp_path)) is None

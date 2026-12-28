"""scripts/agents/restart_probe.py: the paper-node restart chain compared across git revs."""

from __future__ import annotations

import copy
import importlib.util
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "scripts" / "agents" / "restart_probe.py"
_spec = importlib.util.spec_from_file_location("restart_probe", _SCRIPT)
assert _spec is not None and _spec.loader is not None
restart_probe = importlib.util.module_from_spec(_spec)
sys.modules["restart_probe"] = restart_probe
_spec.loader.exec_module(restart_probe)

# the revision before the restart-chain fixes: S1 loses the manual halt + risk there
_KNOWN_BAD = "915fa5ac"


# the CLI archives revs of the checkout it lives in: a non-git copy (mutate.py's) has none
needs_git = pytest.mark.skipif(not (_ROOT / ".git").exists(), reason="not a git checkout")


@needs_git
@pytest.mark.slow(reason="replays the restart chain in two real child processes, ~5 s")
def test_cli_verdict_on_equal_records_and_on_the_known_bad_rev(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two equal records are IDENTICAL; HEAD against a rev whose restart chain is known to be
    broken (two real runs) DIFFERS at S1."""
    if subprocess.run(
        ["git", "-C", str(_ROOT), "cat-file", "-e", f"{_KNOWN_BAD}^{{commit}}"], capture_output=True
    ).returncode:
        pytest.skip(f"{_KNOWN_BAD} not in this clone")
    with ThreadPoolExecutor(max_workers=2) as pool:
        head, bad = pool.map(lambda rev: restart_probe.run_rev(_ROOT, rev), ("HEAD", _KNOWN_BAD))

    def cli(*records: tuple[str, dict[str, dict[str, object]]]) -> tuple[int, list[str]]:
        queue = {rev: [r for name, r in records if name == rev] for rev, _ in records}
        monkeypatch.setattr(restart_probe, "run_rev", lambda _repo, rev: queue[rev].pop())
        rc = restart_probe.main([arg for rev, _ in records for arg in ("--rev", rev)])
        return rc, capsys.readouterr().out.splitlines()

    rc, out = cli(("HEAD", head), ("HEAD", copy.deepcopy(head)))
    assert (rc, out[-1]) == (0, "IDENTICAL")
    assert "S1 IDENTICAL" in out and "LEAKS IDENTICAL" in out
    rc, out = cli(("HEAD", head), (_KNOWN_BAD, bad))
    assert (rc, out[-1]) == (1, "DIFFERS (first at S1)")
    assert "S1 DIFFERS" in out
    # the same name twice is two records, not one compared with itself
    rc, out = cli(("HEAD", head), ("HEAD", bad))
    assert (rc, out[-1]) == (1, "DIFFERS (first at S1)")

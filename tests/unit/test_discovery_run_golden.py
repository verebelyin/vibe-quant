"""Regression test for the brand-new-DB open race in ``discovery.__main__.main()``.

The old mock-run golden (which pinned every logged line and the notes bytes of
four success / four failure shapes) is gone with the closed epic; the one outcome a
reader depends on here: on a brand-new DB file, main()'s first
open and the heartbeat thread's first open must not race their WAL switch into
"database is locked".

regression: vibe-quant-mt0qw
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from tests.unit.test_discovery_notes_golden import MOCK_ARGV

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_main_on_a_brand_new_db_never_hits_database_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """main()'s first open and the heartbeat thread's first open of a brand-new DB file
    must not race their WAL switch into "database is locked".

    regression: vibe-quant-mt0qw
    """
    import vibe_quant.discovery.__main__ as dm

    codes = []
    for i in range(10):
        db = tmp_path / f"fresh{i}.db"
        monkeypatch.setattr(sys, "argv", ["prog", *MOCK_ARGV, "--run-id", "1", "--db", str(db)])
        codes.append(dm.main())

    out, err = capsys.readouterr()
    assert "database is locked" not in out + err
    assert out.count("Run 1 not found") == 10  # every run reached its real outcome
    assert codes == [1] * 10

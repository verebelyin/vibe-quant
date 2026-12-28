"""Shared fixtures for the research test modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from vibe_quant.research import worker as worker_mod

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def redirect_research_logs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_mod, "DEFAULT_LOG_ROOT", tmp_path / "worker-logs")
    from vibe_quant.research import extraction_log

    monkeypatch.setattr(extraction_log, "DEFAULT_LOG_ROOT", tmp_path / "extraction-logs")

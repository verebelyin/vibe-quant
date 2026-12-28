"""The funding caches are keyed on the archive's ABSOLUTE path.

``FundingCalculator()`` defaults to the relative ``data/archive/raw_data.db``; a cache
keyed on that string served the first root's funding rates to a later run whose cwd
holds a different archive, shifting a backtest's net return and Sharpe.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from vibe_quant.data.archive import RawDataArchive
from vibe_quant.validation import funding
from vibe_quant.validation.funding import FundingCalculator

if TYPE_CHECKING:
    from collections.abc import Iterator

_REL = Path("data/archive/raw_data.db")
_T0_MS = 1_704_067_200_000  # 2024-01-01 00:00 UTC


def _root(base: Path, name: str, rate: float) -> Path:
    root = base / name
    (root / "data" / "archive").mkdir(parents=True)
    archive = RawDataArchive(root / _REL)
    try:
        archive.insert_funding_rates("BTCUSDT", [(_T0_MS + 3, rate)], "test")
    finally:
        archive.close()
    return root


@pytest.fixture(autouse=True)
def _clean_cache() -> Iterator[None]:
    funding.clear_rate_cache()
    yield
    funding.clear_rate_cache()


def test_relative_archive_from_two_cwds_gets_each_roots_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = _root(tmp_path, "a", 0.0004)
    b = _root(tmp_path, "b", 0.0009)
    monkeypatch.chdir(a)
    assert FundingCalculator(_REL).settlements("BTCUSDT")[1] == (0.0004,)
    monkeypatch.chdir(b)
    assert FundingCalculator(_REL).settlements("BTCUSDT")[1] == (0.0009,)
    assert FundingCalculator().settlements("BTCUSDT")[1] == (0.0009,)  # default path, same cwd
    monkeypatch.chdir(a)
    assert FundingCalculator().settlements("BTCUSDT")[1] == (0.0004,)


def test_calculator_stays_bound_to_the_root_it_was_built_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = _root(tmp_path, "a", 0.0004)
    b = _root(tmp_path, "b", 0.0009)
    monkeypatch.chdir(a)
    calc = FundingCalculator(_REL)
    monkeypatch.chdir(b)
    assert calc.settlements("BTCUSDT")[1] == (0.0004,)

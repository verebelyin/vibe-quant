"""Launch-parameter parse phases through today's entry points (row R27e).

These probes pin WHEN each entry point parses each launch field, so
``launch_settings.iter_fields`` can move the parsing without moving
the errors. They are written on base and stay unchanged through S2/S3/S5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vibe_quant.dsl.parser import validate_strategy_dict
from vibe_quant.errors import MissingBarDataError
from vibe_quant.screening.pipeline import create_screening_pipeline

_DSL_GOLDEN = Path(__file__).parent / "goldens" / "strategy_239_dsl.json"


def _dsl() -> Any:
    return validate_strategy_dict(json.loads(_DSL_GOLDEN.read_text())["dsl"])


def test_mock_ignores_fee_tier() -> None:
    """The mock branch stops before the fee parse: a bad fee_tier cannot fail it."""
    pipeline = create_screening_pipeline(
        _dsl(), use_mock=True, max_workers=1, parameters={"fee_tier": "VIP99"}
    )
    result = pipeline.run()
    assert result.total_combinations == 1


def test_missing_ticks_beat_bad_fee_tier(tmp_path: Path) -> None:
    """Real branch: fill ticks resolve BEFORE the fee parse (pipeline.py:610/613)."""
    with pytest.raises(MissingBarDataError, match="no 1m bars"):
        create_screening_pipeline(
            _dsl(),
            use_mock=False,
            symbols=["BTCUSDT"],
            start_date="2024-01-01",
            end_date="2024-01-08",
            catalog_path=str(tmp_path),
            parameters={"fee_tier": "VIP99"},
        )

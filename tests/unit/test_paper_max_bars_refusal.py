"""Paper trading refuses strategies that set ``max_bars_in_trade`` (D1=A, T6).

The bar count is not restored after a restart, so a paper strategy with N set
would exit late (a BTC long filled Nov 3 08:00 with N=12 resets its count on a
Nov 4 08:00 restart and exits Nov 6 08:00, 18 bars instead of 12). Strategies
without the field are unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from tests.unit.test_audit_paper_node import DSL
from tests.unit.test_paper_unreviewed_features import _node, _write_strategy_db
from vibe_quant.paper.config import ConfigurationError
from vibe_quant.paper.node import PaperTradingNode
from vibe_quant.paper.run_config import load_strategy

#: Sentinel for "the DSL has no max_bars_in_trade key at all".
_ABSENT = object()


def _dsl_config(max_bars_in_trade: object = _ABSENT) -> dict[str, Any]:
    dsl: dict[str, Any] = {**DSL}
    if max_bars_in_trade is not _ABSENT:
        dsl["max_bars_in_trade"] = max_bars_in_trade
    return dsl


@pytest.mark.parametrize(
    ("max_bars_in_trade", "expected"),
    [
        (_ABSENT, None),
        (None, None),
    ],
    ids=["absent", "null"],
)
def test_unset_max_bars_in_trade_still_loads(
    tmp_path: Path, max_bars_in_trade: object, expected: int | None
) -> None:
    db_file = _write_strategy_db(tmp_path / "test_paper.db", _dsl_config(max_bars_in_trade))
    node = _node(db_file)
    try:
        strategy = load_strategy(node._config, node._state_manager)
        assert strategy.name == "test_strategy"
        assert strategy.max_bars_in_trade is expected
    finally:
        node._state_manager.close()


@pytest.mark.parametrize("n_bars", [1, 12])
def test_loader_refuses_max_bars_in_trade(tmp_path: Path, n_bars: int) -> None:
    """Any set value is refused by the loader, not only the example N=12."""
    db_file = _write_strategy_db(tmp_path / "test_paper.db", _dsl_config(n_bars))
    node = _node(db_file)
    try:
        with pytest.raises(ConfigurationError, match="does not support max_bars_in_trade"):
            load_strategy(node._config, node._state_manager)
    finally:
        node._state_manager.close()


@pytest.mark.asyncio
async def test_startup_refuses_max_bars_in_trade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = _write_strategy_db(tmp_path / "test_paper.db", _dsl_config(12))
    node = _node(db_file)

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("_create_live_trading_node must not run")

    monkeypatch.setattr(PaperTradingNode, "_create_live_trading_node", _fail)
    try:
        with pytest.raises(ConfigurationError, match="does not support max_bars_in_trade"):
            await node._initialize()
    finally:
        await node._shutdown()

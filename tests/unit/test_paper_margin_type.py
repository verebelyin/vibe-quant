"""Paper margin type derives from the validated run's liquidation mode (T6 / P2a).

Contract rows R39, R39b (incl. the API -> JSON -> loader -> node end-to-end case),
R40, R41 and R43.

``PaperTradingConfig.margin_type`` is ``None`` by default: the margin type is then
derived from the validated run's ``liquidation_mode`` (isolated -> ISOLATED, cross
and off -> CROSSED). An explicit ``CROSSED``/``ISOLATED`` in the config file is an
override and keeps producing the existing diff entry.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from tests.unit.api.test_paper_exposure_api import Ctx as _ExposureCtx
from tests.unit.test_audit_paper_node import (
    DSL,
    LIQ_OFF_ENTRY,
    _FakeTradingNode,
)
from tests.unit.test_audit_paper_node import (
    fake_tradingnode as _audit_fake_tradingnode,  # noqa: F401  (fixture)
)
from tests.unit.test_paper_leverage_rule import _config_file
from tests.unit.test_paper_self_register import _binance_env  # noqa: F401  (autouse fixture)
from vibe_quant.paper.cli import load_config_from_json
from vibe_quant.paper.config import (
    BinanceTestnetConfig,
    ConfigurationError,
    PaperTradingConfig,
)
from vibe_quant.paper.node import PaperTradingNode

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def fake_tradingnode(request: pytest.FixtureRequest) -> type[_FakeTradingNode]:
    return request.getfixturevalue("_audit_fake_tradingnode")


ISOLATED_PARAMS: dict[str, Any] = {
    "rsi_14_period": 21,
    "take_profit_risk_reward": 3.0,
    "liquidation_mode": "isolated",
}
OFF_PARAMS: dict[str, Any] = {
    "rsi_14_period": 21,
    "take_profit_risk_reward": 3.0,
    # The opt-out: paper's account charges BNB, so this schedule differs and still
    # produces a fee_schedule diff entry to check the ordering against.
    "bnb_discount": False,
}
CROSS_PARAMS: dict[str, Any] = {
    "rsi_14_period": 21,
    "take_profit_risk_reward": 3.0,
    "liquidation_mode": "cross",
}


class Ctx:
    def __init__(self, rig: Any) -> None:
        self.ac = rig.ac
        self.state = rig.state
        self.tmp = rig.tmp
        self.config_dir = rig.tmp / "paper_configs"
        self.strategy_id = self.state.create_strategy("test_strategy", DSL)
        self.isolated_run = self._completed_run(ISOLATED_PARAMS)
        self.off_run = self._completed_run(OFF_PARAMS)
        self.cross_run = self._completed_run(CROSS_PARAMS)

    _completed_run = _ExposureCtx._run

    def config_path(self, run_id: int) -> Path:
        return self.config_dir / f"paper_{run_id}.json"

    async def launch(self, payload: dict[str, Any]) -> Path:
        """POST /paper/start and return the config JSON the paper CLI would read."""
        r = await self.ac.post("/api/paper/start", json=payload)
        assert r.status_code == 201, r.text
        return self.config_path(r.json()["run_id"])


@pytest.fixture()
def ctx(paper_api_rig: Any) -> Ctx:
    return Ctx(paper_api_rig)


def test_loader_maps_absent_or_null_to_derive_and_keeps_both_explicit_types(
    tmp_path: Path,
) -> None:
    for explicit in ("CROSSED", "ISOLATED"):
        assert load_config_from_json(_config_file(tmp_path, margin_type=explicit)).margin_type == (
            explicit
        )
    assert load_config_from_json(_config_file(tmp_path)).margin_type is None
    null_config = load_config_from_json(_config_file(tmp_path, margin_type=None))
    assert null_config.margin_type is None


@pytest.mark.parametrize("written", ["None", "crossed", 5, True, ""])
def test_loader_refuses_a_margin_type_it_cannot_trust(tmp_path: Path, written: object) -> None:
    with pytest.raises(ConfigurationError, match="margin_type"):
        load_config_from_json(_config_file(tmp_path, margin_type=written))


def test_validate_accepts_derive_and_still_rejects_an_unknown_margin_type() -> None:

    def _config(margin_type: str | None) -> PaperTradingConfig:
        return PaperTradingConfig(
            trader_id="PAPER-001",
            binance=BinanceTestnetConfig(api_key="k", api_secret="s"),
            symbols=["BTCUSDT"],
            strategy_id=1,
            margin_type=margin_type,
        )

    assert _config(None).validate() == []
    assert _config("ISOLATED").validate() == []
    assert any("margin_type" in e for e in _config("crossed").validate())


async def test_api_launch_of_isolated_validation_run_trades_isolated_end_to_end(
    ctx: Ctx, fake_tradingnode: type[_FakeTradingNode]
) -> None:
    from nautilus_trader.adapters.binance.common.symbol import BinanceSymbol
    from nautilus_trader.adapters.binance.futures.enums import BinanceFuturesMarginType

    path = await ctx.launch({"validation_run_id": ctx.isolated_run})
    written = json.loads(path.read_text())
    assert written["validation_run_id"] == ctx.isolated_run
    assert "margin_type" not in written, "the API must not pin a margin type on the launch path"

    config = load_config_from_json(path)
    assert config.margin_type is None, "an absent margin_type means 'derive from the run'"

    node = PaperTradingNode(config)
    await node._initialize()
    try:
        resolved = node._resolved
        assert resolved is not None
        assert resolved.margin_type == "ISOLATED"
        assert resolved.diff == [], "a paper launch of the very run it validated must not diff"

        exec_cfg = fake_tradingnode.instances[0].config.exec_clients["BINANCE"]
        assert exec_cfg.futures_margin_types == {
            BinanceSymbol("BTCUSDT"): BinanceFuturesMarginType.ISOLATED
        }
    finally:
        await node._shutdown()


async def test_cross_mode_validation_resolves_crossed_without_a_liquidation_entry(
    ctx: Ctx, fake_tradingnode: type[_FakeTradingNode]
) -> None:
    path = await ctx.launch({"validation_run_id": ctx.cross_run})
    node = PaperTradingNode(load_config_from_json(path))
    await node._initialize()
    try:
        resolved = node._resolved
        assert resolved is not None
        assert resolved.margin_type == "CROSSED"
        assert resolved.diff == []
    finally:
        await node._shutdown()


async def test_launch_without_a_validation_run_stays_crossed(
    ctx: Ctx, fake_tradingnode: type[_FakeTradingNode]
) -> None:
    from nautilus_trader.adapters.binance.common.symbol import BinanceSymbol
    from nautilus_trader.adapters.binance.futures.enums import BinanceFuturesMarginType

    path = await ctx.launch({"strategy_id": ctx.strategy_id, "symbols": ["BTCUSDT"]})
    node = PaperTradingNode(load_config_from_json(path))
    await node._initialize()
    try:
        resolved = node._resolved
        assert resolved is not None
        assert resolved.margin_type == "CROSSED"
        assert resolved.validated is None
        assert resolved.diff == []
        exec_cfg = fake_tradingnode.instances[0].config.exec_clients["BINANCE"]
        assert exec_cfg.futures_margin_types == {
            BinanceSymbol("BTCUSDT"): BinanceFuturesMarginType.CROSS
        }
    finally:
        await node._shutdown()


async def test_explicit_margin_type_override_is_used_and_diffed(
    ctx: Ctx, fake_tradingnode: type[_FakeTradingNode]
) -> None:
    from nautilus_trader.adapters.binance.common.symbol import BinanceSymbol
    from nautilus_trader.adapters.binance.futures.enums import BinanceFuturesMarginType

    path = await ctx.launch({"validation_run_id": ctx.isolated_run})
    data = json.loads(path.read_text())
    data["margin_type"] = "CROSSED"
    path.write_text(json.dumps(data))

    config = load_config_from_json(path)
    assert config.margin_type == "CROSSED", "an explicit type is an override, not a hint"

    node = PaperTradingNode(config)
    await node._initialize()
    try:
        resolved = node._resolved
        assert resolved is not None
        assert resolved.margin_type == "CROSSED"
        assert [d for d in resolved.diff if d["field"] == "margin_type"] == [
            {"field": "margin_type", "validated": "ISOLATED", "paper": "CROSSED"}
        ]
        exec_cfg = fake_tradingnode.instances[0].config.exec_clients["BINANCE"]
        assert exec_cfg.futures_margin_types == {
            BinanceSymbol("BTCUSDT"): BinanceFuturesMarginType.CROSS
        }
    finally:
        await node._shutdown()


async def test_off_mode_validation_names_unverified_liquidation_before_fee_schedule(
    ctx: Ctx, fake_tradingnode: type[_FakeTradingNode]
) -> None:
    path = await ctx.launch({"validation_run_id": ctx.off_run})
    node = PaperTradingNode(load_config_from_json(path))
    await node._initialize()
    try:
        resolved = node._resolved
        assert resolved is not None
        assert resolved.margin_type == "CROSSED"
        assert [d["field"] for d in resolved.diff] == ["liquidation", "fee_schedule"]
        assert resolved.diff[0] == LIQ_OFF_ENTRY
        assert resolved.diff[1]["paper"] == "exchange commission (Binance live fee model)"
    finally:
        await node._shutdown()


async def test_off_mode_with_an_explicit_isolated_override_names_isolated_liquidation(
    ctx: Ctx, fake_tradingnode: type[_FakeTradingNode]
) -> None:
    """The off-mode note must name the *resolved* margin type, not CROSSED.

    An explicit ``ISOLATED`` override on an off-mode run makes paper apply the
    exchange's isolated-margin liquidation, so the unverified-parity entry has to
    read ``ISOLATED``. Regression against hard-coding the R43 text to CROSSED:
    here the derived value would be CROSSED and only the override differs.
    """
    path = await ctx.launch({"validation_run_id": ctx.off_run})
    data = json.loads(path.read_text())
    data["margin_type"] = "ISOLATED"
    path.write_text(json.dumps(data))

    config = load_config_from_json(path)
    assert config.margin_type == "ISOLATED", "an explicit type is an override, not a hint"

    node = PaperTradingNode(config)
    await node._initialize()
    try:
        resolved = node._resolved
        assert resolved is not None
        assert resolved.margin_type == "ISOLATED"
        # margin_type entry, then the R43 liquidation entry after symbols and
        # before fee_schedule.
        assert [d["field"] for d in resolved.diff] == [
            "margin_type",
            "liquidation",
            "fee_schedule",
        ]
        assert resolved.diff[0] == {
            "field": "margin_type",
            "validated": "CROSSED",
            "paper": "ISOLATED",
        }
        assert resolved.diff[1] == {
            "field": "liquidation",
            "validated": "off",
            "paper": "exchange liquidation (ISOLATED)",
            "note": (
                "validation did not simulate liquidation; paper liquidation parity is unverified"
            ),
        }
    finally:
        await node._shutdown()

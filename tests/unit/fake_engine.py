"""Shared fake NT engine for the tier-consistency tests.

The real screening (``NTScreeningRunner._extract_metrics``) and validation
(``extract_results``) extractors read positions, fills and execution bars
through NautilusTrader duck types. This module builds those objects without an
engine, so one scenario can be pinned through both tiers on the same inputs.

Nothing here constructs an NT engine: only the real ``OrderSide``/``OrderType``
enums are used, because the extractors compare against them.

``fake_engine`` serves ``engine.kernel.cache``:
``positions()`` returns every fake position (``position_snapshots()`` stays
empty), ``bar_types()`` lists the configured bar-type keys, ``bars(bar_type)``
returns the bars of one bar type (and, like NT 1.231, raises ``TypeError`` when
called without one), and ``orders()`` returns the empty list. ``trader`` exists only
when ``strategies`` is not ``None`` (an engine without a trader is a supported
case).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from nautilus_trader.model.enums import OrderSide, OrderType

from vibe_quant.fees import FeeSchedule
from vibe_quant.modeled_costs import SlippageLegModel


@dataclass
class FakeFill:
    """One NT fill: the attributes either extractor reads off a position event."""

    ts_event: int
    order_side: Any
    last_qty: float
    last_px: float
    commission: float = 0.0
    order_type: Any = OrderType.MARKET


@dataclass
class FakePosition:
    """NT position stub: every attribute the screening/validation extractors read.

    ``commissions()`` returns ``commission_list`` (the screening path sums the
    absolute values, validation sums them signed then takes the absolute total:
    a rebate leg therefore differs between tiers, as the real ones do).
    """

    id: str
    instrument_id: str
    ts_opened: int
    ts_closed: int
    events: list[FakeFill]
    realized_pnl: float
    is_closed: bool = True
    entry: Any = OrderSide.BUY
    avg_px_open: float = 0.0
    avg_px_close: float = 0.0
    peak_qty: float = 0.0
    signed_qty: float = 0.0
    commission_list: list[float] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        return not self.is_closed

    def commissions(self) -> list[float]:
        return self.commission_list

    @classmethod
    def closed(
        cls,
        pid: str,
        instrument_id: str,
        *,
        entry_ns: int,
        exit_ns: int,
        entry_price: float,
        exit_price: float,
        qty: float = 1.0,
        entry_side: Any = OrderSide.BUY,
        entry_fee: float = 0.0,
        exit_fee: float = 0.0,
    ) -> FakePosition:
        """A closed round trip whose realized PnL is NT's: price PnL minus commissions."""
        sign = 1.0 if entry_side == OrderSide.BUY else -1.0
        exit_side = OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY
        return cls(
            id=pid,
            instrument_id=instrument_id,
            ts_opened=entry_ns,
            ts_closed=exit_ns,
            events=[
                FakeFill(entry_ns, entry_side, qty, entry_price, entry_fee),
                FakeFill(exit_ns, exit_side, qty, exit_price, exit_fee),
            ],
            realized_pnl=sign * qty * (exit_price - entry_price) - (entry_fee + exit_fee),
            entry=entry_side,
            avg_px_open=entry_price,
            avg_px_close=exit_price,
            peak_qty=qty,
            signed_qty=0.0,
            commission_list=[entry_fee, exit_fee],
        )

    @classmethod
    def open(
        cls,
        pid: str,
        instrument_id: str,
        *,
        entry_ns: int,
        entry_price: float,
        qty: float = 1.0,
        entry_side: Any = OrderSide.BUY,
        entry_fee: float = 0.0,
    ) -> FakePosition:
        """A position still open at the run end (NT reports ``-entry_fee`` as realized)."""
        sign = 1.0 if entry_side == OrderSide.BUY else -1.0
        return cls(
            id=pid,
            instrument_id=instrument_id,
            ts_opened=entry_ns,
            ts_closed=0,
            events=[FakeFill(entry_ns, entry_side, qty, entry_price, entry_fee)],
            realized_pnl=-entry_fee,
            is_closed=False,
            entry=entry_side,
            avg_px_open=entry_price,
            avg_px_close=0.0,
            peak_qty=qty,
            signed_qty=sign * qty,
            commission_list=[entry_fee],
        )


def fake_engine(
    positions: list[FakePosition],
    bars_by_type: dict[str, list[Any]] | None = None,
    strategies: list[Any] | None = None,
    *,
    bars_fallback: list[Any] | None = None,
) -> Any:
    """NT engine stub serving ``kernel.cache`` (and ``cache``) to both extractors.

    Args:
        positions: every position the run touched (closed and open).
        bars_by_type: bar-type string -> bars (objects with ``bar_type``,
            ``ts_init``, ``open``, ``high``, ``low``, ``close``, ``volume``).
            ``None`` -> no bars: the mark-to-market path is unavailable.
        strategies: when not ``None``, ``engine.trader.strategies()`` returns it;
            ``None`` leaves the engine without a ``trader`` attribute.
        bars_fallback: bars served for a bar type absent from ``bars_by_type``.
            ``None`` -> no fallback, as before: an unknown bar type has no
            bars. One scenario can then be pinned on the same bars at every
            execution timeframe the extractor asks for.
    """
    groups = {} if bars_by_type is None else bars_by_type
    fallback = [] if bars_fallback is None else bars_fallback

    def cache_bars(bar_type: Any) -> list[Any]:
        # NT 1.231 requires a bar type: Cache().bars() raises TypeError.
        group = groups.get(str(bar_type))
        return list(fallback if group is None else group)

    cache = SimpleNamespace(
        positions=lambda: list(positions),
        position_snapshots=lambda position_id=None, account_id=None: [],
        bar_types=lambda: list(groups),
        bars=cache_bars,
        orders=lambda: [],
    )
    engine = SimpleNamespace(kernel=SimpleNamespace(cache=cache), cache=cache)
    if strategies is not None:
        engine.trader = SimpleNamespace(strategies=lambda: list(strategies))
    return engine


def fake_bt_result(
    total_positions: int = 0,
    stats_pnls: dict[str, dict[str, float]] | None = None,
    stats_returns: dict[str, float] | None = None,
) -> Any:
    """NT ``BacktestResult`` stub with deterministic (deliberately non-zero) stats."""
    if stats_pnls is None:
        stats_pnls = {
            "USDT": {
                "PnL% (total)": 1.5,
                "Sharpe Ratio (252 days)": 0.75,
                "Sortino Ratio (252 days)": 1.1,
                "Max Drawdown": 0.25,
                "Win Rate": 0.5,
                "Avg Winner": 3.0,
                "Avg Loser": -2.0,
            }
        }
    if stats_returns is None:
        stats_returns = {
            "Sharpe Ratio (252 days)": 0.8,
            "Sortino Ratio (252 days)": 1.2,
            "Max Drawdown": 0.3,
            "Win Rate": 0.4,
        }
    return SimpleNamespace(
        total_positions=total_positions,
        total_orders=0,
        total_events=0,
        elapsed_time=0.0,
        stats_pnls=stats_pnls,
        stats_returns=stats_returns,
    )


def fake_venue(
    slippage: float = 0.0,
    balance: float = 1000.0,
    leverage: int = 10,
) -> Any:
    """Validation ``VenueConfig`` stub.

    ``slippage`` is the venue's ``prob_slippage``: ``0.0`` leaves the post-fill
    SPEC estimator charged by the extraction active, a positive value makes the
    engine model slippage so the extraction charges none.
    """
    schedule = FeeSchedule()
    return SimpleNamespace(
        starting_balance_usdt=balance,
        default_leverage=leverage,
        fee_schedule=schedule,
        taker_fee=float(schedule.taker_rate),
        fill_config=SimpleNamespace(prob_slippage=slippage, impact_coefficient=0.1),
    )


def fake_slippage(
    prob_slippage: float = 0.0,
    *,
    stats: dict[str, Any] | None = None,
) -> SlippageLegModel:
    """The SPEC slippage legs the validation extractor is handed (design-costs T3).

    ``prob_slippage > 0`` is the engine-modeled shape: the estimator is off and every
    leg charges 0.0. Otherwise the SPEC estimator is on and an instrument absent from
    ``stats`` falls back to (1000.0, 0.02), as ``extraction.estimate_market_stats`` did.
    """
    from vibe_quant.validation.fill_model import SlippageEstimator

    estimator = None if prob_slippage > 0.0 else SlippageEstimator(0.1)
    return SlippageLegModel(estimator=estimator, stats=dict(stats or {}))


def direct_venue(
    runner: Any, run_config: dict[str, Any], latency_preset: Any = None, **kwargs: Any
) -> tuple[Any, Any]:
    """``runner._create_venue_config`` on the launch fields a validation run parses first."""
    from vibe_quant.launch_settings import PARSE_ORDER
    from vibe_quant.validation.runner import _launch_params, _parse_launch_fields

    pre = _parse_launch_fields(_launch_params(run_config), PARSE_ORDER["validation_pre_detail"])
    return runner._create_venue_config(run_config, latency_preset, pre=pre, **kwargs)  # type: ignore[no-any-return]

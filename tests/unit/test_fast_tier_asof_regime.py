"""BTC_TREND / OWN_TREND / BTC_ROC on the fast tier: whole-frame columns equal NT's feed.

All three specs answer from a DAILY reference series for the bar's OWN close time only:
the latest daily bar that closed at or before it, NaN when that bar is more than two days
old. So the fast tier computes one column over the whole run frame instead of replaying the
rolling buffer (``IndicatorSpec.asof_context``).

Every comparison is against the REAL generated ``_feed_pta_buffer`` +
``_update_pta_indicators`` (NT's source of truth), bitwise and NaN included, on a strategy
symbol whose daily bars are its own (ZECUSDT, OWN_TREND) and on a non-BTC symbol (ETHUSDT),
where BTC_TREND / BTC_ROC read an aux frame of another symbol.

Causality has two halves: the frame-level prefix test (later BARS cannot move an earlier
value) and the synthetic-reference tests, where each daily close is a distinct power of two
so the answer before / exactly at / after a daily close is a literal, and rewriting ONLY
future daily bars must leave the past bit-identical.

Failing before the flag flip: ``asof_context_columns`` skips unflagged specs (it returns
no column for them) and the end-to-end genomes fall back to NT with one recorded fallback.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from tests.unit.fast_tier_harness import (
    asof_column as _asof_column,
)
from tests.unit.fast_tier_harness import (
    bar_type as _bar_type,
)
from tests.unit.fast_tier_harness import (
    bits as _bits,
)
from tests.unit.fast_tier_harness import (
    capture_nt_positions,
    wired_strategy,
)
from tests.unit.fast_tier_harness import (
    feed_reference as _feed_reference,
)
from tests.unit.fast_tier_harness import (
    fills as _fills,
)
from tests.unit.fast_tier_harness import (
    frame as _frame,
)
from tests.unit.fast_tier_harness import (
    genome as _genome,
)
from tests.unit.fast_tier_harness import (
    instrument_id as _instrument_id,
)
from tests.unit.fast_tier_harness import (
    ts_init as _ts_init,
)
from vibe_quant.dsl import aux_data
from vibe_quant.dsl.indicators import indicator_registry, pta_lookback
from vibe_quant.dsl.pta_replay import bar_close_ns
from vibe_quant.fast_tier import fallbacks
from vibe_quant.fast_tier.backtest_fn import FastBacktestFn
from vibe_quant.fast_tier.signals import compute_signals, load_bars

if TYPE_CHECKING:
    from nautilus_trader.model.data import Bar

REPO = Path(__file__).resolve().parents[2]
CATALOG = REPO / "data" / "catalog"
MIN = 60_000_000_000
DAY = 86_400 * 1_000_000_000

REGIME_SPECS = ("BTC_TREND", "OWN_TREND", "BTC_ROC")


def _skip_without_data(symbol: str) -> None:
    """Skip (never fail) when this symbol's 1m catalog bars or daily bars are absent."""
    if not (CATALOG / "data" / "bar" / _bar_type(symbol)).is_dir():
        pytest.skip(f"needs the {symbol} 1m catalog")
    for ref in ("BTCUSDT", symbol):
        if not (CATALOG / "data" / "bar" / f"{_instrument_id(ref)}-1-DAY-LAST-EXTERNAL").is_dir():
            pytest.skip(f"needs the {ref} daily catalog")


def _strategy(symbol: str, indicator: str, params: dict[str, object], cap: int) -> Any:
    """A generated 1m strategy whose ``_pta_*`` state mirrors what its ``__init__`` builds."""
    return wired_strategy(
        {"ind": {"type": indicator, **params}},
        instrument_id=_instrument_id(symbol),
        entry="ind > 0",
        exit_="ind < 0",
        cap=cap,
    )


def _bars(symbol: str, start: str, end: str) -> list[Bar]:
    return load_bars(str(CATALOG), _bar_type(symbol), start, end)


CASES = [
    ("ZECUSDT", "BTC_TREND", {"period": 200}),
    ("ZECUSDT", "OWN_TREND", {"period": 200}),
    ("ZECUSDT", "BTC_ROC", {"period": 20}),
    ("ETHUSDT", "BTC_TREND", {"period": 200}),
    ("ETHUSDT", "OWN_TREND", {"period": 200}),
    ("ETHUSDT", "BTC_ROC", {"period": 20}),
]
CASE_IDS = [
    "ZEC_BTC_TREND",
    "ZEC_OWN_TREND",
    "ZEC_BTC_ROC",
    "ETH_BTC_TREND",
    "ETH_OWN_TREND",
    "ETH_BTC_ROC",
]


def test_regime_specs_are_flagged_asof_context() -> None:
    """BTC_TREND / OWN_TREND / BTC_ROC are pointwise as-of context specs."""
    for name in REGIME_SPECS:
        spec = indicator_registry.get(name)
        assert spec is not None, name
        assert spec.asof_context is True, name
        assert spec.needs_context is True, name
        assert spec.output_names == ("value",), name
        assert spec.compute_fn is not None, name
        assert pta_lookback(spec, dict(spec.default_params)) == 1, name


def test_each_spec_reads_its_own_reference(_aux_data: None) -> None:
    """The three columns of one ETHUSDT run are pairwise different and BTC_TREND != OWN_TREND.

    A name -> spec slip in the replay would make two columns identical; the parity runs
    cannot see that (NT calls the same helpers). OWN_TREND must be the strategy symbol's
    daily trend and BTC_TREND the BTCUSDT one, on data where the two differ everywhere.
    """
    _skip_without_data("ETHUSDT")
    bars = _bars("ETHUSDT", "2026-03-02", "2026-03-03")
    close = bar_close_ns(_ts_init(bars), MIN)
    frame = _frame(bars)
    columns = {}
    for name in REGIME_SPECS:
        spec = indicator_registry.get(name)
        assert spec is not None
        columns[name], _ = _asof_column("ETHUSDT", name, dict(spec.default_params), frame, close)

    for a, b in itertools.combinations(REGIME_SPECS, 2):
        assert not np.array_equal(_bits(columns[a]), _bits(columns[b])), f"{a} == {b}"

    btc = aux_data.ref_trend_asof("BTCUSDT", close, 200)
    own = aux_data.ref_trend_asof("ETHUSDT", close, 200)
    assert int((_bits(btc) != _bits(own)).sum()) == len(close), "fixture: BTC and ETH trends differ"
    assert np.array_equal(_bits(columns["BTC_TREND"]), _bits(btc))
    assert np.array_equal(_bits(columns["OWN_TREND"]), _bits(own))
    assert np.array_equal(
        _bits(columns["BTC_ROC"]), _bits(aux_data.ref_roc_asof("BTCUSDT", close, 20))
    )


@pytest.mark.parametrize(("symbol", "indicator", "params"), CASES, ids=CASE_IDS)
def test_row_matches_the_generated_feed(
    symbol: str, indicator: str, params: dict[str, object], _aux_data: None
) -> None:
    """1440 bars with cap 400 (trims run): column, signals and prefix values equal NT's feed.

    Same float bits on every bar, NaN included; the fast-tier signal arrays equal the same
    loop driven by NT's own feed values; and truncating the strategy frame after bar k
    leaves bar k's value. Only the strategy frame is truncated, so that last check is
    invariance to LATER BARS, not to the daily bars behind them (the reference series is
    the same in both calls): the daily-bar-level causality is pinned by the
    synthetic-reference tests below.
    """
    _skip_without_data(symbol)
    bars = _bars(symbol, "2026-03-02", "2026-03-03")
    assert len(bars) == 1440
    reference, fed = _feed_reference(_strategy(symbol, indicator, params, cap=400), bars)

    frame = _frame(bars)
    close = bar_close_ns(_ts_init(bars), MIN)
    column, first = _asof_column(symbol, indicator, params, frame, close)
    assert first == 0
    assert np.array_equal(_bits(fed), _bits(column)), "as-of column diverged from NT's feed"
    assert int(np.isnan(column).sum()) == 0

    fast = compute_signals(
        _strategy(symbol, indicator, params, cap=400), [], bars, {"ind": indicator}
    )
    assert np.array_equal(fast.ready, reference.ready)
    assert np.array_equal(fast.long_entry, reference.long_entry)
    assert np.array_equal(fast.short_entry, reference.short_entry)
    assert np.array_equal(fast.long_exit, reference.long_exit)
    assert np.array_equal(fast.short_exit, reference.short_exit)

    for k in (0, 1, 17, 359, 720, 1439):
        truncated, _ = _asof_column(
            symbol, indicator, params, frame.iloc[: k + 1].reset_index(drop=True), close[: k + 1]
        )
        assert int(_bits(truncated)[k]) == int(_bits(column)[k]), f"look-ahead at bar {k}"
        assert int(_bits(truncated)[k]) == int(_bits(fed)[k]), f"NT divergence at bar {k}"


# ---------------------------------------------------------------------------
# No look-ahead, daily-bar half: a synthetic reference with known closes.
#
# Every close is a distinct power of two, so the ROC answer is an exact binary literal
# (2x -> 1.0, /4 -> -0.75, 3x -> 2.0). The answer immediately before, exactly at and
# immediately after a daily close is therefore a literal, and rewriting ONLY future
# daily bars must leave the past bit-identical.
# ---------------------------------------------------------------------------

_SYN_TS0 = 1_704_067_200 * 10**9  # 2024-01-01T00:00:00Z (a daily close boundary)
_SYN_CLOSES = (128.0, 256.0, 512.0, 1024.0, 256.0, 512.0, 1536.0, 384.0)
# BTC_ROC(period 1) at daily close k; None = NaN (the first close has no previous bar).
_SYN_ROC_1: tuple[float | None, ...] = (None, 1.0, 1.0, 1.0, -0.75, 1.0, 2.0, -0.75)


class _SynBars:
    """Identity token of one synthetic daily series (the derived cache keys on it)."""

    __slots__ = ("close", "ts")

    def __init__(self, ts: np.ndarray, close: np.ndarray) -> None:
        self.ts = ts
        self.close = close


def _syn_ts(n: int) -> np.ndarray:
    return np.asarray([_SYN_TS0 + (i + 1) * DAY for i in range(n)], dtype=np.int64)


def _patched_ref(monkeypatch: pytest.MonkeyPatch, ts: np.ndarray, close: np.ndarray) -> None:
    """Serve ``(ts, close)`` as every symbol's daily reference, with fresh cache identity."""

    def fake(symbol: str, tf: str = "1d", refresh: bool = False) -> tuple[object, Any, Any]:
        return _SynBars(ts, close), ts, close

    monkeypatch.setattr(aux_data, "_ref_bars", fake)
    monkeypatch.setattr(aux_data, "_REF", {})
    monkeypatch.setattr(aux_data, "_REF_DERIVED", {})


def _syn_frame(n_rows: int) -> pd.DataFrame:
    """A frame carrying only what a pointwise as-of spec reads: its row count."""
    return pd.DataFrame({"close": np.full(n_rows, 100.0)})


def test_daily_edge_uses_only_the_bar_closed_at_or_before_the_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1ns before / exactly at / 1ns after each daily close answers from THAT close.

    Literal expectations: before close ``k`` the answer is close ``k-1``'s ROC, at and
    after it close ``k``'s. A next-close lookup answers ``k`` / ``k+1`` / ``k+1`` and
    fails every edge; a ``side="left"`` lookup answers ``k-1`` / ``k-1`` / ``k`` and
    fails the boundary it is supposed to include.
    """
    ts = _syn_ts(len(_SYN_CLOSES))
    _patched_ref(monkeypatch, ts, np.asarray(_SYN_CLOSES, dtype=np.float64))

    closes: list[int] = []
    expected: list[float] = []
    for k in (4, 5, 6, 7):
        for delta in (-1, 0, 1):
            closes.append(int(ts[k]) + delta)
            day = k - 1 if delta < 0 else k
            value = _SYN_ROC_1[day]
            expected.append(float("nan") if value is None else value)

    column, first = _asof_column(
        "BTCUSDT", "BTC_ROC", {"period": 1}, _syn_frame(len(closes)), np.asarray(closes)
    )
    assert first == 0
    assert np.array_equal(_bits(column), _bits(np.asarray(expected))), "daily edge"


def test_past_values_uses_only_daily_bars_at_or_before_the_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rewriting every daily bar AFTER close 4 leaves closes 1..4 bit-identical.

    The probe must bite: rewriting a PAST bar does move the answers at and after it, and
    that moved answer is the literal of the new closes (2x -> 1.0).
    """
    ts = _syn_ts(len(_SYN_CLOSES))
    closes = np.asarray(_SYN_CLOSES, dtype=np.float64)
    close_ns = np.asarray(
        [int(ts[k]) + d for k in (1, 2, 3, 4) for d in (-1, 0, 1)], dtype=np.int64
    )

    _patched_ref(monkeypatch, ts, closes)
    before_roc, _ = _asof_column(
        "BTCUSDT", "BTC_ROC", {"period": 1}, _syn_frame(len(close_ns)), close_ns
    )
    before_trend, _ = _asof_column(
        "BTCUSDT", "BTC_TREND", {"period": 2}, _syn_frame(len(close_ns)), close_ns
    )

    future = closes.copy()
    future[5:] = 1e9
    _patched_ref(monkeypatch, ts, future)
    after_roc, _ = _asof_column(
        "BTCUSDT", "BTC_ROC", {"period": 1}, _syn_frame(len(close_ns)), close_ns
    )
    after_trend, _ = _asof_column(
        "BTCUSDT", "BTC_TREND", {"period": 2}, _syn_frame(len(close_ns)), close_ns
    )

    assert np.array_equal(_bits(after_roc), _bits(before_roc)), "a future daily bar moved BTC_ROC"
    assert np.array_equal(_bits(after_trend), _bits(before_trend)), (
        "a future daily bar moved the trend"
    )

    past = closes.copy()
    past[3] = 128.0
    _patched_ref(monkeypatch, ts, past)
    moved_roc, _ = _asof_column(
        "BTCUSDT", "BTC_ROC", {"period": 1}, _syn_frame(len(close_ns)), close_ns
    )
    moved_trend, _ = _asof_column(
        "BTCUSDT", "BTC_TREND", {"period": 2}, _syn_frame(len(close_ns)), close_ns
    )

    assert float(moved_roc[10]) == 1.0, "stale cache: a past daily bar did not reach the answer"
    assert not np.array_equal(_bits(moved_roc), _bits(before_roc)), "the probe does not bite"
    assert not np.array_equal(_bits(moved_trend), _bits(before_trend)), "the probe does not bite"


def test_stale_daily_bar_is_nan_and_not_held(
    _aux_data: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 3-day reference hole makes a NaN stretch that the fast tier writes, not holds.

    Real 1m bars over 4 days, a synthetic daily series whose closes sit 20 and 10 days
    before the run, then inside it, then after a 3-day hole. Every bar before the run's
    first in-run close sees a 10-day-old bar (stale, NaN), the next two days see that
    close's value, the hole is NaN again, and the far close's value is the last answer.
    The generated feed (rolling buffer, same helper) must agree bit for bit, and no entry
    may fire on a NaN bar.
    """
    _skip_without_data("ZECUSDT")
    bars = _bars("ZECUSDT", "2026-03-02", "2026-03-06")
    close = bar_close_ns(_ts_init(bars), MIN)
    assert len(bars) == 4 * 1440

    first_close = int(close[60])  # a daily boundary inside the run
    second_close = first_close + 3 * DAY
    ts = np.asarray(
        [first_close - 20 * DAY, first_close - 10 * DAY, first_close, second_close], dtype=np.int64
    )
    _patched_ref(monkeypatch, ts, np.asarray([1024.0, 2048.0, 512.0, 256.0], dtype=np.float64))

    column, first = _asof_column("ZECUSDT", "BTC_ROC", {"period": 1}, _frame(bars), close)
    assert first == 0

    nan_rows = np.flatnonzero(np.isnan(column))
    expected_nan = (close < first_close) | (
        (close > first_close + 2 * DAY) & (close < second_close)
    )
    assert nan_rows.tolist() == np.flatnonzero(expected_nan).tolist()
    assert nan_rows.size > 0 and nan_rows.size < len(close), "fixture: no NaN stretch"
    in_run = (close >= first_close) & (close <= first_close + 2 * DAY)
    assert set(np.unique(column[in_run]).tolist()) == {-0.75}, "fixture: literal in-run answer"
    assert float(column[close >= second_close][0]) == -0.5, "fixture: literal far answer"

    reference, fed = _feed_reference(_strategy("ZECUSDT", "BTC_ROC", {"period": 1}, cap=400), bars)
    assert np.array_equal(_bits(fed), _bits(column)), "NT holds a NaN the fast tier does not"
    assert reference.long_entry[nan_rows].sum() == 0, "an entry fired on a NaN regime value"
    fast = compute_signals(
        _strategy("ZECUSDT", "BTC_ROC", {"period": 1}, cap=400), [], bars, {"ind": "BTC_ROC"}
    )
    assert np.array_equal(fast.long_entry, reference.long_entry)
    assert np.array_equal(fast.ready, reference.ready)


E2E = [
    ("ZECUSDT", _genome("BTC_TREND", {"period": 200.0}, -0.24)),
    ("ZECUSDT", _genome("OWN_TREND", {"period": 200.0}, -0.23)),
    ("ZECUSDT", _genome("BTC_ROC", {"period": 20.0}, 0.0)),
]
E2E_IDS = ["ZEC_BTC_TREND", "ZEC_OWN_TREND", "ZEC_BTC_ROC"]

# Two days straddling the 2026-03-04 and 2026-03-05 midnights, with the NT twin. The run
# must contain, per genome, a DAILY edge whose entry condition flips ON with later bars to
# trade on (2026-03-04 for BTC_ROC, 2026-03-05 for BTC_TREND / OWN_TREND); a window whose
# only daily edge is its final bar cannot produce a fill triggered by that edge. MEASURED:
# a single day (2026-03-06..07) has no interior flip for BTC_TREND and only the final bar
# for the other two.
E2E_START, E2E_END = "2026-03-03T12:00:00", "2026-03-05T12:00:00"


def _entry_times(positions: list[Any]) -> list[int]:
    """``ts_opened`` of every NT position, i.e. when each entry filled."""
    return sorted(int(pos.ts_opened) for pos in positions)


@pytest.mark.usefixtures("_aux_data")
@pytest.mark.slow(reason="real NT engine runs per symbol/genome compared against the fast tier")
@pytest.mark.parametrize(("symbol", "genome"), E2E, ids=E2E_IDS)
def test_genome_matches_nt_with_no_fallback(
    symbol: str, genome: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fills, every result value and MTM bytes equal NT's; no NT fallback recorded."""
    _skip_without_data(symbol)
    captured = capture_nt_positions(monkeypatch)
    fallbacks.clear()
    fast_fn = FastBacktestFn([symbol], "1m", E2E_START, E2E_END, collect_daily_returns=True)
    fast = fast_fn._run_single(genome, E2E_START, E2E_END)
    fast_fills = _fills(fast_fn.last_positions)

    nt_fn = fast_fn.nt_twin()
    captured.clear()
    nt = nt_fn._run_single(genome, E2E_START, E2E_END)
    nt_fills = _fills(captured.get("positions", []))

    assert fallbacks.summary() == {"total": 0, "by_reason": {}}
    assert nt["total_trades"] > 0
    assert nt_fills == fast_fills
    assert fast.keys() == nt.keys()
    for key in fast:
        if key == "mtm_daily_returns":
            continue
        assert repr(fast[key]) == repr(nt[key]), key
    a = fast["mtm_daily_returns"]
    b = nt["mtm_daily_returns"]
    assert a.first_day == b.first_day
    assert a.values.tobytes() == b.values.tobytes()

    # The run must EXERCISE the daily edge, not merely end on one. An interior daily
    # close flips this genome's entry condition ON and a later bar fills an entry; without
    # both, ``total_trades > 0`` says nothing about the as-of daily timing and a shorter
    # window could silently drop the only end-to-end proof of it.
    entry = genome.entry_genes[0]
    bars = _bars(symbol, E2E_START, E2E_END)
    close = bar_close_ns(_ts_init(bars), MIN)
    assert len(bars) == 2 * 1440, "fixture: the e2e window moved"
    column, _ = _asof_column(
        symbol,
        entry.indicator_type,
        {k: int(v) for k, v in entry.parameters.items()},
        _frame(bars),
        close,
    )
    active = column > entry.threshold
    flips = np.flatnonzero(active[1:] != active[:-1]) + 1
    interior = [int(i) for i in flips if close[i] % DAY == 0 and i < len(bars) - 1]
    assert interior, "fixture: no interior daily entry-condition flip"
    enabled = [i for i in interior if active[i]]
    assert enabled, "fixture: the entry condition never flips ON at a daily edge"
    entries = _entry_times(captured.get("positions", []))
    assert any(t > int(close[i]) for t in entries for i in enabled), (
        "fixture: no entry fill after the interior daily flip"
    )

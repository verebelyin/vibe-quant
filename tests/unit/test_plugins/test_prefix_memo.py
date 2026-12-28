"""RecurrenceMemo: exact, bounded, read-only, killable; ADX results unchanged.

The real exactness proof is the pandas-reference test (``test_adx_exactness``)
and the full-array comparisons below against ``_adx_pandas``: the memo on/off
switch cannot catch a bug in the rewritten full path.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pta_stream_harness import (  # noqa: E402
    bits,
    compile_indicators,
    memo_env,
    random_walk_bars,
    run_stream,
    schedule,
)

from tests.unit.test_plugins.test_adx_exactness import _walk  # noqa: E402
from vibe_quant.dsl import prefix_memo  # noqa: E402
from vibe_quant.dsl.compute_builtins import (
    _adx_pandas,
    _rma_np,
    _wilder_np,
    _wilder_start,
    compute_adx,
)
from vibe_quant.dsl.prefix_memo import MEMO, RecurrenceMemo


def _ohlc(n: int, seed: int = 3) -> pd.DataFrame:
    return _walk(seed, n)


#: Every frame is computed (the memo must see the whole schedule); the pandas reference,
#: 10x the cost of the port, is compared on every trim, the first and the last frame and
#: every ``COMPARE_STRIDE``-th frame in between.
COMPARE_STRIDE = 4


def _assert_stream_matches_pandas(df: pd.DataFrame, period: int, cap: int, prefill: int = 0) -> int:
    frames = 0
    compared = 0
    last_start = -1
    with memo_env(True):
        for s, e in schedule(len(df), cap, period, prefill):
            win = df.iloc[s:e].reset_index(drop=True)
            got = compute_adx(win, {"period": period}).to_numpy()
            frames += 1
            trimmed = s > last_start + 1  # the window start jumped: a trim re-seeded it
            last_start = s
            if not (frames == 1 or trimmed or frames % COMPARE_STRIDE == 0 or e == len(df)):
                continue
            ref = _adx_pandas(win, period).to_numpy()
            assert got.shape == ref.shape
            assert np.array_equal(bits(got), bits(ref)), f"end={e}"
            compared += 1
        assert MEMO.hits > frames  # the extend path really ran (4 rma calls per frame)
    assert compared >= frames // COMPARE_STRIDE
    return frames


@pytest.mark.parametrize(
    ("period", "cap", "prefill", "trims"),
    [(12, 400, 0, 2), (12, 1330, 1330, 1), (26, 400, 0, 1)],
    ids=["12-400", "12-1330", "26-400"],
)
def test_full_array_bitwise_over_buffer_schedule(
    period: int, cap: int, prefill: int, trims: int
) -> None:
    # Crosses ``trims`` trims (cap//4 slack) and every cut re-seeds the series.
    # [12-1330] starts from the steady state (prefill=cap): it crosses one production-
    # scale trim boundary (window 1663 > 1330 + 1330//4 -> reseed to 1330) in ~340
    # frames instead of ~2000. The empty-start growth (window 12 -> cap) stays covered
    # by the two prefill=0 cases, [12-400] and [26-400]; the second trim from the steady
    # state by [12-400] (the second cap-400 trim reseeds from a trimmed window).
    # Length: from a start buffer of cap rows (prefill=0) or prefill rows, each trim
    # needs cap//4 further bars.
    n = (prefill or cap) + trims * (cap // 4) + 10
    assert _assert_stream_matches_pandas(_ohlc(n), period, cap, prefill) > 0


def test_eps_flip_mid_segment() -> None:
    """A zero-range bar adds eps to the WHOLE window's high-low: earlier values change."""
    df = _ohlc(640)
    for i in (500, 620):
        df.loc[i, ["high", "low"]] = df.loc[i, "close"]
    _assert_stream_matches_pandas(df, 12, 400)


def test_dm_below_eps_is_zeroed_at_tiny_scale() -> None:
    """At a scale where the raw +DM/-DM sit below eps the pandas reference blanks them
    (``utils._math.zero`` == ``abs(x) < float64 eps``) before Wilder smoothing, so the
    port must blank them too. 3e-16 keeps a few DMs above eps (finite ADX values)
    while the rest are below: an unguarded ``pos`` carries those tiny nonzero DMs into
    the Wilder seed and every ADX bit differs from the reference."""
    _assert_stream_matches_pandas(_ohlc(100) * 3e-16, 12, 60, 60)


def test_leading_nan_buffer_stream() -> None:
    """A buffer whose first rows are NaN (chained input): the TR blanking, the
    Wilder seed and the dx-seeded rma all shift with the first valid bar."""
    df = _ohlc(620)  # trims at 501 and 602
    df.loc[:5, ["high", "low", "close"]] = np.nan
    _assert_stream_matches_pandas(df, 12, 400)


def test_nan_gaps() -> None:
    df = _ohlc(640)
    df.loc[450, "high"] = np.nan
    df.loc[520:522, "close"] = np.nan
    df.loc[600, ["high", "low", "close"]] = np.nan
    _assert_stream_matches_pandas(df, 12, 400)


def test_slots_keys_bytes_bounded() -> None:
    memo = RecurrenceMemo(slots=16, max_keys=32, max_bytes=40_000)
    x = np.arange(500, dtype=np.float64)
    for k in range(100):
        for j in range(20):
            memo.store(("k", k), (x + j,), x, None)
        assert len(memo._d.get(("k", k), ())) <= 16
        assert len(memo._d) <= 32
        assert memo.bytes <= 40_000
    assert memo.bytes == sum(
        sum(a.nbytes for a in e[0]) + e[1].nbytes for lst in memo._d.values() for e in lst
    )


def test_stored_input_is_a_copy() -> None:
    """Mutating the caller's array after the call must not corrupt the memo."""
    x = np.random.RandomState(2).randn(40)
    with memo_env(True):
        _rma_np(x, 12)
        x[5] += 1.0  # stale prefix no longer matches -> must miss, not hit
        before = MEMO.hits
        got = _rma_np(np.append(x, 1.0), 12)
        assert MEMO.hits == before
    ref = _rma_np_reference(np.append(x, 1.0), 12)
    assert np.array_equal(bits(got), bits(ref))


def _rma_np_reference(x: np.ndarray, length: int) -> np.ndarray:
    with memo_env(False):
        return np.asarray(_rma_np(x, length))


def test_kill_switch_disables_memo() -> None:
    x = np.random.RandomState(4).randn(50)
    with memo_env(False):
        for n in range(15, 50):
            _rma_np(x[:n], 12)
        assert len(MEMO._d) == 0
        assert MEMO.hits == 0
        assert MEMO.misses == 0


def test_rma_seeds_at_first_valid_value() -> None:
    """Chained input (a NaN prefix): the SMA seed window starts at the first
    non-NaN value, every append is bit-identical to ``ta.rma``, and the memo hits."""
    import pandas_ta_classic as ta

    rng = np.random.RandomState(9)
    x = rng.randn(200)
    x[:7] = np.nan
    x[90] = np.nan
    with memo_env(True):
        for n in range(8, 200):  # incl. n < first_valid + length (undefined, all NaN)
            got = _rma_np(x[:n], 12)
            ref = ta.rma(pd.Series(x[:n]), length=12)
            ref_arr = np.full(n, np.nan) if ref is None else ref.to_numpy()
            assert np.array_equal(bits(got), bits(ref_arr)), n
        assert MEMO.hits > 150


@pytest.mark.parametrize("length", [1, 2, 14])
def test_wilder_matches_library_wilder_smooth(length: int) -> None:
    """``_wilder_np`` (memoized) vs the library's TA-Lib-seeded smoother, bit for
    bit, over growing prefixes with a NaN prefix (index 0 is always skipped), an
    interior NaN (carried forward) and a zero stretch."""
    from pandas_ta_classic.utils._wilder import wilder_smooth

    rng = np.random.RandomState(10)
    for lead in (1, 6):
        x = np.abs(rng.randn(160))
        x[:lead] = np.nan
        x[70] = np.nan
        x[100:110] = 0.0
        with memo_env(True):
            for n in range(1, 160):
                got = _wilder_np(x[:n], length)
                ref = wilder_smooth(pd.Series(x[:n]), length).to_numpy()
                assert np.array_equal(bits(got), bits(ref)), (lead, n)
            assert MEMO.hits > 100


@pytest.mark.parametrize("length", [1, 2, 14])
def test_wilder_seed_skips_index_zero(length: int) -> None:
    """``_wilder_start`` clamps to 1 (the library: ``max(int(finite[0]), 1)``): the seed
    is the sum of the ``length - 1`` values AFTER the first finite bar, even when that
    bar is index 0. Dropping the clamp sums the wrong window (``x[0:length-1]``), places
    the seed one bar early and indexes -1 at length 1, so the memoized stream stops
    matching ``wilder_smooth`` (which also skips index 0) from the first append."""
    from pandas_ta_classic.utils._wilder import wilder_smooth

    assert _wilder_start(np.array([1.0, 2.0, 3.0])) == 1  # finite[0] == 0 -> clamp to 1
    rng = np.random.RandomState(10)
    x = np.abs(rng.randn(160))  # no leading NaN: the first bar is finite
    x[70] = np.nan
    with memo_env(True):
        for n in range(1, 160):
            got = _wilder_np(x[:n], length)
            ref = wilder_smooth(pd.Series(x[:n]), length).to_numpy()
            assert np.array_equal(bits(got), bits(ref)), n
        assert MEMO.hits > 100


def test_two_timeframe_adx_value_stream_identical_memo_on_off() -> None:
    specs = {
        "adx_1h": ("ADX", {"period": 12}, "1h"),
        "adx_4h": ("ADX", {"period": 26}, "4h"),
    }
    _, cls = compile_indicators(
        {
            "adx_1h": {"type": "ADX", "period": 12, "timeframe": "1h"},
            "adx_4h": {"type": "ADX", "period": 26, "timeframe": "4h"},
        },
        additional_timeframes=["4h"],
    )
    base = random_walk_bars(900, seed=11, tf="1h")
    events = []
    for i, ev in enumerate(base):
        events.append(ev)
        if i % 4 == 3:
            events.append(("4h", *ev[1:]))
    on = run_stream(cls, events, True, specs=specs)
    hits = MEMO.hits
    off = run_stream(cls, events, False, specs=specs)
    assert hits > len(events)  # memo really engaged
    assert len(on) == len(off) == len(events)
    assert any("adx_4h" in d for d in on)
    for a, b in zip(on, off, strict=True):
        assert a.keys() == b.keys()
        for k in a:
            assert np.float64(a[k]).view(np.uint64) == np.float64(b[k]).view(np.uint64)


@pytest.mark.timing
def test_thrash_more_series_than_slots_is_exact_and_not_slower() -> None:
    """More interleaved same-length series than slots: exact results, miss path ~ unmemoized."""
    import time

    import pandas_ta_classic as ta

    nser = prefix_memo.SLOTS_PER_KEY + 8
    rng = np.random.RandomState(8)
    series = [100.0 + np.cumsum(rng.randn(1400) * 0.5) for _ in range(nser)]
    with memo_env(True):
        for n in range(1000, 1010):
            for x in series:
                got = _rma_np(x[:n], 14)
                if n in (1000, 1009):
                    ref = ta.rma(pd.Series(x[:n]), length=14).to_numpy()
                    assert np.array_equal(bits(got), bits(ref))
        assert MEMO.hits == 0  # thrashing: every LRU slot is evicted before reuse

    def cost(enabled: bool) -> float:
        with memo_env(enabled):
            t = time.perf_counter()
            for n in range(1200, 1210):
                for x in series:
                    _rma_np(x[:n], 14)
            return time.perf_counter() - t

    cost(True)
    # Alternate the two so a busy spell on the machine hits both sides.
    pairs = [(cost(True), cost(False)) for _ in range(5)]
    best_on = min(on for on, _ in pairs)
    best_off = min(off for _, off in pairs)
    # memo OFF runs the same full path (kill switch), so ON-while-thrashing may
    # only add lookup+store overhead, not another recompute
    assert best_on < best_off * 1.5


@pytest.mark.timing
def test_rma_full_no_nan_uses_inline_fast_path() -> None:
    """The miss path must stay near main's inline loop, not a per-element helper call."""
    import time
    from math import fma

    from vibe_quant.dsl.compute_builtins import _rma_full

    x = 100.0 + np.cumsum(np.random.RandomState(9).randn(1330) * 0.5)
    length = 14
    alpha = 1.0 / length
    factor = 1.0 - alpha

    def inline_main() -> list[float]:  # main's pre-memo no-NaN loop
        w = float(x[:length].sum() / length)
        out = [float("nan")] * (length - 1) + [w]
        denom = factor + alpha
        for c in x.tolist()[length:]:
            if w != c:
                w = fma(factor, w, alpha * c) / denom
            out.append(w)
        return out

    def best(fn: object) -> float:
        times = []
        for _ in range(5):
            t = time.perf_counter()
            for _ in range(20):
                fn()  # type: ignore[operator]
            times.append(time.perf_counter() - t)
        return min(times)

    assert best(lambda: _rma_full((x,), length)) < best(inline_main) * 2.0

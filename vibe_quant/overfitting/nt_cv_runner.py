"""Real NT-backed runner for purged k-fold CV (bd-xrli).

PurgedKFold yields bar *indices* (0..n_samples-1), but NTScreeningRunner
needs *date strings*. This adapter resolves that gap by loading the bar
timestamps for the run's primary timeframe from the parquet catalog at
construction, then mapping each fold's index range back to a date span
the screening runner can consume.

Train indices in PurgedKFold are non-contiguous (everything except the
test fold, with purge/embargo gaps). NT can't run a single backtest over
a non-contiguous range, so we use min(train_idx)→max(train_idx) as the
train span. Train metrics are diagnostic only — ``CVResult.is_robust``
only consults ``test_sharpe``/``test_return`` (see
``PurgedKFoldCV._aggregate_results``), so the train span overlap with
the test fold is acceptable for the robustness check.
"""

from __future__ import annotations

import copy
import glob
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from vibe_quant.overfitting.nt_runner import ParentRunScreener
from vibe_quant.utils import TIMEFRAME_BAR_SPECS, TIMEFRAME_MINUTES

if TYPE_CHECKING:
    import sqlite3

    from vibe_quant.overfitting.purged_kfold import FoldResult

logger = logging.getLogger(__name__)


class NTPurgedKFoldRunner(ParentRunScreener):
    """Purged-k-fold BacktestRunner backed by NTScreeningRunner.

    Conforms to the ``BacktestRunner`` Protocol in
    :mod:`vibe_quant.overfitting.purged_kfold`. Resolves the strategy DSL,
    symbols, and primary timeframe from the overfitting pipeline's
    ``run_id`` once at construction, loads bar timestamps for the first
    symbol from the parquet catalog, and maps fold indices to date spans
    on each ``run`` call.

    Each ``run`` triggers two NT screening backtests (one per fold for
    train + test). With the default ``n_splits=5`` that's 10 backtests
    per candidate — slow but correct.
    """

    def __init__(
        self,
        run_id: int,
        db_path: str | Path,
        catalog_path: str | Path | None = None,
    ) -> None:
        super().__init__(run_id, db_path, catalog_path)
        self._bar_ts_ns: list[int] = []
        # The candidate's stored combination being CV'd, numeric grid point and
        # typed fixed overrides alike (see bind_params)
        self._params: dict[str, object] = {}
        self._load_bar_timestamps()

    def bind_params(self, params: dict[str, object]) -> NTPurgedKFoldRunner:
        """Runner for ONE candidate: every fold backtests with ``params``.

        Shallow copy sharing the (large) bar-timestamp list. The whole stored
        combination is kept: numeric values are the fold's sweep point, typed ones
        (string/boolean fixed overrides, vibe-quant-na00j) ride the screening
        runner's fixed-override channel in ``_backtest`` (vibe-quant-ger69).
        """
        bound = copy.copy(self)
        bound._params = dict(params)
        return bound

    @property
    def n_samples(self) -> int:
        """Number of bars available for splitting."""
        return len(self._bar_ts_ns)

    @property
    def bars_per_day(self) -> float | None:
        """Bars per calendar day of the run's timeframe (None if unknown)."""
        minutes = TIMEFRAME_MINUTES.get(self._timeframe)
        return 1440.0 / minutes if minutes else None

    def _resolve(self) -> sqlite3.Row:
        """The parent run's strategy and settings, plus its primary timeframe."""
        run = super()._resolve()
        # backtest_runs.timeframe is the source of truth for the run's
        # primary timeframe; fall back to the DSL's timeframe field.
        self._timeframe: str = run["timeframe"] or str(self._dsl_dict.get("timeframe", "")).strip()
        if not self._timeframe:
            msg = f"run_id={self._run_id} has no timeframe (DB or DSL)"
            raise ValueError(msg)
        return run

    def _load_bar_timestamps(self) -> None:
        """Load ts_event for the primary timeframe of the first symbol.

        We use the first symbol as representative — multi-symbol runs are
        already approximated elsewhere by intersection of date ranges.
        """
        import pandas as pd

        suffix = TIMEFRAME_BAR_SPECS.get(self._timeframe)
        if suffix is None:
            msg = (
                f"Unsupported timeframe '{self._timeframe}' for catalog lookup. "
                f"Supported: {sorted(TIMEFRAME_BAR_SPECS)}"
            )
            raise ValueError(msg)

        catalog_root = self._catalog_path or Path("data/catalog")
        first_symbol = self._symbols[0]
        bar_dir = (
            catalog_root / "data" / "bar" / f"{first_symbol}-PERP.BINANCE-{suffix}-LAST-EXTERNAL"
        )
        files = sorted(glob.glob(str(bar_dir / "*.parquet")))
        if not files:
            msg = f"No parquet files in {bar_dir}"
            raise ValueError(msg)

        timestamps: list[int] = []
        for f in files:
            df = pd.read_parquet(f, columns=["ts_event"])
            timestamps.extend(int(t) for t in df["ts_event"].tolist())
        timestamps.sort()
        self._bar_ts_ns = timestamps
        logger.info(
            "NTPurgedKFoldRunner: loaded %d bars (%s/%s) for run_id=%d",
            len(timestamps),
            first_symbol,
            self._timeframe,
            self._run_id,
        )

    def _index_range_to_dates(self, indices: list[int]) -> tuple[str, str]:
        """Convert an index list to (start_date, end_date) strings.

        Uses min/max so non-contiguous train spans collapse to a single
        date range NT can backtest. Trims to date-only (NT's screening
        runner accepts ``YYYY-MM-DD``).
        """
        if not indices:
            msg = "Cannot convert empty index list to date range"
            raise ValueError(msg)
        lo, hi = indices[0], indices[-1]
        # PurgedKFold yields lists, not necessarily sorted across train
        # ranges. Recompute defensively.
        for i in indices:
            if i < lo:
                lo = i
            if i > hi:
                hi = i
        start_ns = self._bar_ts_ns[lo]
        end_ns = self._bar_ts_ns[hi]
        start = datetime.fromtimestamp(start_ns / 1e9, tz=UTC).date().isoformat()
        end = datetime.fromtimestamp(end_ns / 1e9, tz=UTC).date().isoformat()
        return start, end

    def _backtest(self, start_date: str, end_date: str) -> tuple[float, float]:
        """Run one NT screening backtest, return (sharpe, total_return)."""
        # The bound candidate's sweep params (empty for discovery champions,
        # whose params are baked into the DSL). Running ``{}`` for everyone
        # gave every sweep candidate the same CV verdict.
        return self._screen(start_date, end_date, self._params)

    def run(self, train_indices: list[int], test_indices: list[int]) -> FoldResult:
        """Execute one purged-k-fold split via two NT screening backtests."""
        from vibe_quant.overfitting.purged_kfold import FoldResult

        train_start, train_end = self._index_range_to_dates(train_indices)
        test_start, test_end = self._index_range_to_dates(test_indices)

        train_sharpe, train_return = self._backtest(train_start, train_end)
        test_sharpe, test_return = self._backtest(test_start, test_end)

        return FoldResult(
            fold_index=0,  # Pipeline overrides via _aggregate_results
            train_size=len(train_indices),
            test_size=len(test_indices),
            train_sharpe=train_sharpe,
            test_sharpe=test_sharpe,
            train_return=train_return,
            test_return=test_return,
        )

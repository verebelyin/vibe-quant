"""Shared utilities for vibe_quant."""

from __future__ import annotations

import os
from datetime import datetime as _datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from datetime import datetime

# The one table of timeframe lengths: every timeframe the catalog can hold
# (data.catalog.INTERVAL_TO_AGGREGATION has the same keys), finest first.
TIMEFRAME_SECONDS: dict[str, int] = {
    "1s": 1,
    "5s": 5,
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3_600,
    "4h": 14_400,
    "1d": 86_400,
}

# Strategy timeframes (1m and up) in minutes.
TIMEFRAME_MINUTES: dict[str, int] = {
    tf: seconds // 60 for tf, seconds in TIMEFRAME_SECONDS.items() if seconds >= 60
}


def compute_bar_count(
    start_date: str | None,
    end_date: str | None,
    timeframe: str,
) -> int | None:
    """Compute number of bars from date range and timeframe.

    Returns None if dates are missing or timeframe is unknown.
    """
    if not start_date or not end_date:
        return None
    tf_minutes = TIMEFRAME_MINUTES.get(timeframe)
    if not tf_minutes:
        return None
    start = _datetime.strptime(start_date, "%Y-%m-%d")
    end = _datetime.strptime(end_date, "%Y-%m-%d")
    total_minutes = (end - start).total_seconds() / 60
    return max(int(total_minutes / tf_minutes), 1)


def compute_day_count(start_date: str | None, end_date: str | None) -> int | None:
    """Number of calendar days in [start_date, end_date).

    Used as the DSR observation count for NT's daily-return-based Sharpe.
    Returns None if either date is missing/unparseable.
    """
    if not start_date or not end_date:
        return None
    try:
        start = _datetime.strptime(start_date, "%Y-%m-%d")
        end = _datetime.strptime(end_date, "%Y-%m-%d")
    except ValueError:
        return None
    return max((end - start).days, 1)


def split_date_range(
    start_date: str,
    end_date: str,
    split_ratio: float,
) -> tuple[str, str, str, str]:
    """Split a date range into train and holdout periods.

    Args:
        start_date: Start date (ISO format YYYY-MM-DD).
        end_date: End date (ISO format YYYY-MM-DD).
        split_ratio: Fraction of total range for training (0-1).
            E.g. 0.5 = first 50% train, last 50% holdout.

    Returns:
        (train_start, train_end, holdout_start, holdout_end) as ISO strings.

    Raises:
        ValueError: If split_ratio not in (0, 1) or dates invalid.
    """
    if not (0.0 < split_ratio < 1.0):
        raise ValueError(f"split_ratio must be in (0, 1), got {split_ratio}")
    start = _datetime.strptime(start_date, "%Y-%m-%d")
    end = _datetime.strptime(end_date, "%Y-%m-%d")
    total_days = (end - start).days
    if total_days < 2:
        raise ValueError(f"Date range too short for split: {total_days} days")
    train_days = max(1, int(total_days * split_ratio))
    split_point = start + __import__("datetime").timedelta(days=train_days)
    return (
        start_date,
        split_point.strftime("%Y-%m-%d"),
        split_point.strftime("%Y-%m-%d"),
        end_date,
    )


def split_into_windows(
    start_date: str,
    end_date: str,
    n: int,
) -> list[tuple[str, str]]:
    """Split a date range into N non-overlapping sub-windows.

    Args:
        start_date: Start date (ISO format YYYY-MM-DD).
        end_date: End date (ISO format YYYY-MM-DD).
        n: Number of windows (must be >= 2).

    Returns:
        List of (start, end) date string pairs.

    Raises:
        ValueError: If n < 2 or date range too short.
    """
    if n < 2:
        raise ValueError(f"Need at least 2 windows, got {n}")
    start = _datetime.strptime(start_date, "%Y-%m-%d")
    end = _datetime.strptime(end_date, "%Y-%m-%d")
    total_days = (end - start).days
    if total_days < n * 7:
        raise ValueError(f"Date range too short ({total_days}d) for {n} windows")
    window_days = total_days // n
    windows: list[tuple[str, str]] = []
    for i in range(n):
        w_start = start + __import__("datetime").timedelta(days=i * window_days)
        w_end = (
            start + __import__("datetime").timedelta(days=(i + 1) * window_days)
            if i < n - 1
            else end
        )
        windows.append((w_start.strftime("%Y-%m-%d"), w_end.strftime("%Y-%m-%d")))
    return windows


def log_dir(*, create: bool = True) -> Path:
    """Directory for job log files.

    Returns ``VIBE_QUANT_LOG_DIR`` when set (tests pin it to a temp dir so
    launched jobs never write into the repo's ``logs/``), else ``Path("logs")``.
    An empty value is treated as unset. The directory is created if missing by
    default (writers need it); pass ``create=False`` to resolve the path
    without touching the filesystem — a reader must not create directories.
    """
    path = Path(os.environ.get("VIBE_QUANT_LOG_DIR") or "logs")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def generate_month_range(start_date: datetime, end_date: datetime) -> Generator[tuple[int, int]]:
    """Generate (year, month) tuples between two dates.

    Args:
        start_date: Start date (inclusive).
        end_date: End date (inclusive).

    Yields:
        (year, month) tuples.
    """
    current = start_date.replace(day=1)
    while current <= end_date:
        yield (current.year, current.month)
        if current.month == 12:
            current = current.replace(year=current.year + 1, month=1)
        else:
            current = current.replace(month=current.month + 1)

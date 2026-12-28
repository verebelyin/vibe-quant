"""SQLite archive for raw Ethereal market data.

The Binance raw archive (``RawDataArchive``: same tables, WAL mode and methods,
with ``interval`` holding the Ethereal timeframe) kept in this archive's own
default database file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from vibe_quant.data.archive import RawDataArchive

if TYPE_CHECKING:
    from datetime import datetime

DEFAULT_ETHEREAL_ARCHIVE_PATH = Path("data/archive/ethereal_raw.db")


def _safe_years_ago(d: datetime, years: int) -> datetime:
    """Subtract years from date, handling leap day.

    Args:
        d: Date to subtract from.
        years: Number of years to subtract.

    Returns:
        Date ``years`` years before ``d``. Feb 29 falls back to Feb 28.
    """
    try:
        return d.replace(year=d.year - years)
    except ValueError:
        # Feb 29 on non-leap target year -> Feb 28
        return d.replace(year=d.year - years, day=28)


class EtherealArchive(RawDataArchive):
    """SQLite archive for raw Ethereal market data."""

    def __init__(self, db_path: Path | None = None) -> None:
        super().__init__(db_path or DEFAULT_ETHEREAL_ARCHIVE_PATH)

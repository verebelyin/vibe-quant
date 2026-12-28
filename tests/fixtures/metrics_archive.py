"""Shared metrics-archive writer for positioning tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vibe_quant.data.archive import MetricsFileMeta

if TYPE_CHECKING:
    from datetime import date

    from vibe_quant.data.archive import MetricsRow, RawDataArchive


def insert_metrics_day(
    archive: RawDataArchive, symbol: str, day: date, rows: list[MetricsRow]
) -> int:
    """Insert one UTC day's ``ok`` metrics file into an open ``archive``."""
    meta = MetricsFileMeta(
        filename=f"{symbol}-metrics-{day}.zip",
        md5=f"md5-{symbol}-{day}",
        sha256="0" * 64,
        size=1,
        vision_last_modified=None,
        csv_rows=len(rows),
        status="ok",
        detail=None,
    )
    return archive.insert_metrics_file(symbol, day, meta, rows)

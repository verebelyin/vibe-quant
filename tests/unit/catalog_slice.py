"""A private copy of a few days of the real catalog, for tests that need their own catalog.

The real 1m files hold years of bars, and the engine and the bar loader decode a file per
catalog path: a test on a whole-file clone pays for the full history on every clone.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pyarrow.compute as pc
import pyarrow.parquet as pq
from nautilus_trader.core.datetime import dt_to_unix_nanos
from nautilus_trader.persistence.catalog.parquet import _timestamps_to_filename

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

#: What NautilusTrader's ``write_data`` uses.
_ROW_GROUP = 5_000


def slice_catalog(
    src: Path, dst: Path, symbols: Sequence[str], series: Sequence[str], start: str, end: str
) -> Path:
    """Copy the instruments and the ``series`` bars of ``[start, end)`` from ``src`` to ``dst``.

    ``series`` names bar directories after the instrument (``"1-MINUTE-LAST"``). The rows are
    the stored ones, bit for bit; a series without a bar in the range raises.
    """
    first, last = dt_to_unix_nanos(start), dt_to_unix_nanos(end) - 1
    for symbol in symbols:
        inst = f"{symbol}-PERP.BINANCE"
        shutil.copytree(
            src / "data" / "crypto_perpetual" / inst, dst / "data" / "crypto_perpetual" / inst
        )
        for name in series:
            bars = f"data/bar/{inst}-{name}-EXTERNAL"
            (dst / bars).mkdir(parents=True)
            written = 0
            for file in sorted((src / bars).glob("*.parquet")):
                table = pq.read_table(
                    file, filters=(pc.field("ts_init") >= first) & (pc.field("ts_init") <= last)
                )
                if table.num_rows == 0:
                    continue
                ts = table.column("ts_init")
                out = _timestamps_to_filename(ts[0].as_py(), ts[-1].as_py())
                pq.write_table(table, dst / bars / out, row_group_size=_ROW_GROUP)
                written += table.num_rows
            assert written, f"no {inst} {name} bar in {start}..{end}"
    return dst

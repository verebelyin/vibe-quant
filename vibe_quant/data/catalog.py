"""NautilusTrader ParquetDataCatalog management."""

from __future__ import annotations

import fcntl
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.persistence.catalog import ParquetDataCatalog

from vibe_quant.data.instrument_read import read_instruments

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator, Sequence

# Default catalog path
DEFAULT_CATALOG_PATH = Path("data/catalog")

# Writer lock file inside the catalog; never unlinked (a rebuild keeps it), so every
# holder locks the same inode.
WRITE_LOCK_NAME = ".write.lock"
_LOCK_POLL_S = 1.0

# Venue identifier
BINANCE_VENUE = Venue("BINANCE")

# Instrument configurations for supported symbols.
# Filters (price_increment=PRICE_FILTER.tickSize, size_increment/min_quantity=LOT_SIZE,
# min_notional=MIN_NOTIONAL.notional) verified against Binance USDT-M
# /fapi/v1/exchangeInfo on 2026-10-17; fixture in tests/fixtures/binance_exchange_info_usdtm.json.
# Static on purpose (no runtime network). Catalog instrument files are refreshed by
# CatalogManager.write_instrument (replaces on change), called by ingest/rebuild and by
# the validation runner. Exceptions: SOL price tick stays 0.001 (history; today's is 0.01)
# and NEARUSDT stays 0.0001 (history; today's is 0.001).
# margin_init/margin_maint feed NT's LeveragedMarginModel, NOT the liquidation brackets: the
# new coins reuse SOL/BNBUSDT's 0.02/0.01 (BNB's tier-1 MMR is 0.005, so the pair is not read
# off the snapshot).
# min_quantity: the sizing clamp (templates.py) may lift a tiny account above risk_per_trade.
INSTRUMENT_CONFIGS = {
    "BTCUSDT": {
        "base": "BTC",
        "quote": "USDT",
        "price_precision": 1,
        "size_precision": 3,
        "price_increment": "0.1",
        "size_increment": "0.001",
        "min_quantity": "0.001",
        "min_notional": 50,
        "max_leverage": Decimal("150"),
        "margin_init": Decimal("0.008"),
        "margin_maint": Decimal("0.004"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
    "ETHUSDT": {
        "base": "ETH",
        "quote": "USDT",
        "price_precision": 2,
        "size_precision": 3,
        "price_increment": "0.01",
        "size_increment": "0.001",
        "min_quantity": "0.001",
        "min_notional": 20,
        "max_leverage": Decimal("150"),
        "margin_init": Decimal("0.01"),
        "margin_maint": Decimal("0.005"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
    "SOLUSDT": {
        "base": "SOL",
        "quote": "USDT",
        "price_precision": 3,
        "size_precision": 2,
        "price_increment": "0.001",  # deliberate: today's tick is 0.01, but history is 0.001 (see tests)
        "size_increment": "0.01",
        "min_quantity": "0.01",
        "min_notional": 5,
        "max_leverage": Decimal("100"),
        "margin_init": Decimal("0.02"),
        "margin_maint": Decimal("0.01"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
    "BNBUSDT": {
        "base": "BNB",
        "quote": "USDT",
        "price_precision": 2,
        "size_precision": 2,
        "price_increment": "0.01",
        "size_increment": "0.01",
        "min_quantity": "0.01",
        "min_notional": 5,
        "max_leverage": Decimal("75"),
        "margin_init": Decimal("0.02"),
        "margin_maint": Decimal("0.01"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
    "SUIUSDT": {
        "base": "SUI",
        "quote": "USDT",
        "price_precision": 4,
        "size_precision": 1,
        "price_increment": "0.0001",
        "size_increment": "0.1",
        "min_quantity": "0.1",
        "min_notional": 5,
        "max_leverage": Decimal("75"),
        "margin_init": Decimal("0.02"),
        "margin_maint": Decimal("0.01"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
    "ZECUSDT": {
        "base": "ZEC",
        "quote": "USDT",
        "price_precision": 2,
        "size_precision": 3,
        "price_increment": "0.01",
        "size_increment": "0.001",
        "min_quantity": "0.001",
        "min_notional": 5,
        "max_leverage": Decimal("75"),
        "margin_init": Decimal("0.02"),
        "margin_maint": Decimal("0.01"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
    "NEARUSDT": {
        "base": "NEAR",
        "quote": "USDT",
        "price_precision": 4,
        "size_precision": 0,
        "price_increment": "0.0001",  # deliberate: today's tick is 0.001, but history is 0.0001 (see tests)
        "size_increment": "1",
        "min_quantity": "1",
        "min_notional": 5,
        "max_leverage": Decimal("75"),
        "margin_init": Decimal("0.02"),
        "margin_maint": Decimal("0.01"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
    "HYPEUSDT": {
        "base": "HYPE",
        "quote": "USDT",
        "price_precision": 3,
        "size_precision": 2,
        "price_increment": "0.001",
        "size_increment": "0.01",
        "min_quantity": "0.01",
        "min_notional": 5,
        "max_leverage": Decimal("75"),
        "margin_init": Decimal("0.02"),
        "margin_maint": Decimal("0.01"),
        "maker_fee": Decimal("0.0002"),
        "taker_fee": Decimal("0.0005"),
    },
}

# Bar aggregation mapping
INTERVAL_TO_AGGREGATION = {
    "1s": (1, BarAggregation.SECOND),
    "5s": (5, BarAggregation.SECOND),
    "1m": (1, BarAggregation.MINUTE),
    "5m": (5, BarAggregation.MINUTE),
    "15m": (15, BarAggregation.MINUTE),
    "1h": (1, BarAggregation.HOUR),
    "4h": (4, BarAggregation.HOUR),
    "1d": (1, BarAggregation.DAY),
}


def create_instrument(symbol: str) -> CryptoPerpetual:
    """Create NautilusTrader instrument for a symbol.

    Args:
        symbol: Trading symbol (e.g., 'BTCUSDT').

    Returns:
        CryptoPerpetual instrument.
    """
    config = INSTRUMENT_CONFIGS[symbol]
    quote = Currency.from_str(config["quote"])

    return CryptoPerpetual(
        instrument_id=InstrumentId(Symbol(f"{symbol}-PERP"), BINANCE_VENUE),
        raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(config["base"]),
        quote_currency=quote,
        settlement_currency=quote,
        is_inverse=False,
        price_precision=config["price_precision"],
        size_precision=config["size_precision"],
        price_increment=Price.from_str(config["price_increment"]),
        size_increment=Quantity.from_str(config["size_increment"]),
        max_quantity=None,
        min_quantity=Quantity.from_str(config["min_quantity"]),
        max_notional=None,
        min_notional=Money(config["min_notional"], quote),
        max_price=None,
        min_price=None,
        margin_init=config["margin_init"],
        margin_maint=config["margin_maint"],
        maker_fee=config["maker_fee"],
        taker_fee=config["taker_fee"],
        ts_event=0,
        ts_init=0,
    )


def klines_to_bars(
    klines: Sequence[sqlite3.Row],
    instrument_id: InstrumentId,
    bar_type: BarType,
    size_precision: int = 8,
    price_precision: int = 2,
) -> list[Bar]:
    """Convert raw klines to NautilusTrader Bar objects.

    Args:
        klines: Sequence of kline rows from archive.
        instrument_id: NautilusTrader instrument ID.
        bar_type: NautilusTrader bar type.
        size_precision: Decimal places for volume (must match instrument).
            Default 8 kept for API compatibility; callers should pass
            instrument.size_precision explicitly for production use.
        price_precision: Decimal places for prices (must match instrument).
            Default 2; callers should pass instrument.price_precision.

    Returns:
        List of Bar objects.
    """
    bars = []
    for k in klines:
        # Convert ms timestamp to ns
        ts_event = int(k["open_time"]) * 1_000_000
        ts_init = int(k["close_time"]) * 1_000_000

        # Round volume to instrument size_precision to avoid NT mismatch
        vol = round(float(k["volume"]), size_precision)
        vol_str = f"{vol:.{size_precision}f}"

        # Format prices to exact instrument precision to avoid NT mismatch
        # (e.g. "3500.1" -> "3500.10" for price_precision=2)
        pp = price_precision

        bar = Bar(
            bar_type=bar_type,
            open=Price.from_str(f"{float(k['open']):.{pp}f}"),
            high=Price.from_str(f"{float(k['high']):.{pp}f}"),
            low=Price.from_str(f"{float(k['low']):.{pp}f}"),
            close=Price.from_str(f"{float(k['close']):.{pp}f}"),
            volume=Quantity.from_str(vol_str),
            ts_event=ts_event,
            ts_init=ts_init,
        )
        bars.append(bar)

    return bars


def aggregate_bars(
    bars_1m: list[Bar],
    target_bar_type: BarType,
    target_minutes: int,
    size_precision: int = 8,
    price_precision: int | None = None,
) -> list[Bar]:
    """Aggregate 1-minute bars to higher timeframe.

    Pre-computes a combined divisor (ns -> target-minute alignment)
    to replace the two-step division per bar with a single integer
    division. Tracks group OHLCV inline to avoid building intermediate
    lists where possible.

    Args:
        bars_1m: List of 1-minute bars (sorted by time).
        target_bar_type: Target bar type for aggregated bars.
        target_minutes: Target bar duration in minutes.
        size_precision: Decimal places for volume (must match instrument).
        price_precision: Decimal places for prices. If None, preserves
            source bar precision (safe when 1m bars already formatted).

    Returns:
        List of aggregated bars.
    """
    if not bars_1m:
        return []

    # Pre-compute combined divisor: ns -> ms -> minutes -> target-aligned
    # bar_ts_ns // 1_000_000 // 60_000 // target_minutes
    # = bar_ts_ns // (1_000_000 * 60_000 * target_minutes)
    ns_per_target_period = 1_000_000 * 60_000 * target_minutes

    aggregated: list[Bar] = []
    current_group: list[Bar] = []
    group_key: int | None = None

    for bar in bars_1m:
        bar_key = bar.ts_event // ns_per_target_period

        if group_key is None:
            group_key = bar_key

        if bar_key != group_key:
            # Aggregate current group
            if current_group:
                aggregated.append(
                    _aggregate_group(
                        current_group, target_bar_type, size_precision, price_precision
                    )
                )

            # Start new group
            current_group = [bar]
            group_key = bar_key
        else:
            current_group.append(bar)

    # Trailing group: emit only if the period is complete. An in-progress
    # period (e.g. today's 1d bar) would carry ts_init = last 1m close, which
    # as-of/rounding logic can misread as a completed close (look-ahead).
    # Complete iff the last 1m close_time == period end (ts_init convention:
    # period start + period length - 1 ms). Interior groups with holes are
    # kept as-is; only the trailing one is judged. A later update, once the
    # period finishes, writes the completed bar (no permanent gap).
    if current_group and group_key is not None:
        period_end_ns = (group_key + 1) * ns_per_target_period - 1_000_000
        if current_group[-1].ts_init >= period_end_ns:
            aggregated.append(
                _aggregate_group(current_group, target_bar_type, size_precision, price_precision)
            )

    return aggregated


def _aggregate_group(
    bars: list[Bar],
    bar_type: BarType,
    size_precision: int = 8,
    price_precision: int | None = None,
) -> Bar:
    """Aggregate a group of bars into a single bar.

    Uses a single loop to track high/low/volume instead of
    separate max/min/sum generator expressions.

    Args:
        bars: List of bars to aggregate.
        bar_type: Target bar type.
        size_precision: Decimal places for volume (must match instrument).
        price_precision: Decimal places for prices. None preserves source precision.

    Returns:
        Aggregated bar.
    """
    first = bars[0]

    def _fmt_price(p: Price) -> Price:
        if price_precision is None:
            return p
        return Price.from_str(f"{float(p):.{price_precision}f}")

    if len(bars) == 1:
        # Fast path: single bar, no aggregation needed
        return Bar(
            bar_type=bar_type,
            open=_fmt_price(first.open),
            high=_fmt_price(first.high),
            low=_fmt_price(first.low),
            close=_fmt_price(first.close),
            volume=first.volume,
            ts_event=first.ts_event,
            ts_init=first.ts_init,
        )

    # Single-pass OHLCV computation
    high_price = first.high
    low_price = first.low
    total_volume = float(first.volume)

    for i in range(1, len(bars)):
        b = bars[i]
        h = b.high
        if h > high_price:
            high_price = h
        lo = b.low
        if lo < low_price:
            low_price = lo
        total_volume += float(b.volume)

    last = bars[-1]
    vol = round(total_volume, size_precision)
    vol_str = f"{vol:.{size_precision}f}"
    return Bar(
        bar_type=bar_type,
        open=_fmt_price(first.open),
        high=_fmt_price(high_price),
        low=_fmt_price(low_price),
        close=_fmt_price(last.close),
        volume=Quantity.from_str(vol_str),
        ts_event=first.ts_event,
        ts_init=last.ts_init,
    )


def get_bar_type(symbol: str, interval: str, price_type: PriceType = PriceType.LAST) -> BarType:
    """Get NautilusTrader BarType for a symbol and interval.

    Args:
        symbol: Trading symbol (e.g., 'BTCUSDT').
        interval: Candle interval (e.g., '1m', '5m', '1h').
        price_type: Price the bars were built from. Defaults to LAST (the
            execution bars); MARK selects the mark-price series
            (``...-1-MINUTE-MARK-EXTERNAL``) used by the liquidation scanner.

    Returns:
        NautilusTrader BarType.
    """
    instrument_id = InstrumentId(Symbol(f"{symbol}-PERP"), BINANCE_VENUE)
    step, aggregation = INTERVAL_TO_AGGREGATION[interval]

    bar_spec = BarSpecification(step, aggregation, price_type)
    return BarType(
        instrument_id=instrument_id,
        bar_spec=bar_spec,
    )


def cleanup_epoch_parquet(catalog_path: Path) -> None:
    """Remove corrupt epoch-timestamp parquet files from a catalog directory.

    NautilusTrader's BacktestEngine can write epoch-timestamp parquet files
    during dispose(). In bar/ subdirectories these are always corrupt and can
    be deleted unconditionally. In crypto_perpetual/ the epoch-timestamp file
    is a legitimate instrument definition (~7KB) — only delete if it's a
    corrupt stub (< 1KB, typically 0 bytes from a failed parallel run).

    See bd-tdu3 for the original bug report.
    """
    epoch_pattern = "1970-01-01T00-00-00-000000000Z_1970-01-01T00-00-00-000000000Z.parquet"

    # 1. Clean bar/ subdirectories unconditionally (always corrupt)
    bar_dir = catalog_path / "data" / "bar"
    if bar_dir.exists():
        for corrupt_file in bar_dir.rglob(epoch_pattern):
            logger.info("Removing corrupt epoch parquet: %s", corrupt_file)
            corrupt_file.unlink(missing_ok=True)

    # 2. Clean crypto_perpetual/ ONLY if the file is a corrupt stub (< 1KB).
    #    Legitimate instrument definitions are ~5-10KB.
    perp_dir = catalog_path / "data" / "crypto_perpetual"
    if perp_dir.exists():
        for epoch_file in perp_dir.rglob(epoch_pattern):
            size = epoch_file.stat().st_size
            if size < 1024:
                logger.info(
                    "Removing corrupt instrument epoch parquet (%d bytes): %s",
                    size,
                    epoch_file,
                )
                epoch_file.unlink(missing_ok=True)


@contextmanager
def catalog_write_lock(catalog_path: Path, timeout_s: float = 600) -> Iterator[None]:
    """Hold the catalog's exclusive writer lock (``flock`` on ``<catalog>/.write.lock``).

    Data writers (ingest, update, rebuild, MARK/detail catalog writes) and the shadow
    tracker's snapshot take it, so a snapshot never sees a half-rebuilt bar directory.
    Polled non-blocking every :data:`_LOCK_POLL_S` s; the kernel releases it if the
    holder dies. Not re-entrant: a second acquire in the same process waits on itself.

    Raises:
        TimeoutError: ``"catalog busy"`` when another holder keeps it past ``timeout_s``.
    """
    catalog_path.mkdir(parents=True, exist_ok=True)
    fd = os.open(catalog_path / WRITE_LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("catalog busy") from None
                time.sleep(_LOCK_POLL_S)
        yield
    finally:
        os.close(fd)


class CatalogManager:
    """Manager for NautilusTrader ParquetDataCatalog."""

    def __init__(self, catalog_path: Path | None = None) -> None:
        """Initialize catalog manager.

        Args:
            catalog_path: Path to catalog directory. Uses default if not specified.
        """
        self._catalog_path = catalog_path or DEFAULT_CATALOG_PATH
        self._catalog: ParquetDataCatalog | None = None
        self._catalog_lock = threading.Lock()

    @property
    def catalog(self) -> ParquetDataCatalog:
        """Get or create catalog, cleaning up corrupt epoch-timestamp files first.

        Lock-guarded so concurrent first use (threadpool GET handlers) builds one catalog.
        """
        cat = self._catalog
        if cat is None:
            with self._catalog_lock:
                cat = self._catalog
                if cat is None:
                    self._catalog_path.mkdir(parents=True, exist_ok=True)
                    self._cleanup_epoch_parquet()
                    cat = ParquetDataCatalog(str(self._catalog_path))
                    self._catalog = cat
        # Return the local ref: a locked reset may null self._catalog after the check.
        return cat

    def _cleanup_epoch_parquet(self) -> None:
        """Remove corrupt epoch-timestamp parquet files from catalog.

        Cleans bar/ subdirectories unconditionally and removes corrupt
        (<1KB) epoch stubs from crypto_perpetual/ (see bd-tdu3).
        """
        cleanup_epoch_parquet(self._catalog_path)

    def write_instrument(self, instrument: CryptoPerpetual) -> None:
        """Write instrument to catalog, replacing a differing existing definition.

        NT's write_data skips an existing instrument ("already exists, skipping
        write"), so a changed spec would never reach disk. An identical existing
        definition is left untouched (validation calls this on every run).

        The new file is written and read back in a staging folder, then renamed over
        the live one, so the catalog holds a readable definition at every moment: a
        failed read (say, too many open files), a failed write, a crash or a second
        writer (validation takes no catalog lock) never costs it an instrument.

        Args:
            instrument: Instrument to write.
        """
        import tempfile

        inst_dir = self._catalog_path / "data" / "crypto_perpetual" / str(instrument.id)
        wanted = type(instrument).to_dict(instrument)
        stored = inst_dir.exists()
        existing = self._existing_instrument(instrument) if stored else None
        if existing is not None and type(existing).to_dict(existing) == wanted:
            return  # unchanged: no churn (validation runner calls this per run)
        root = Path(self.catalog.path)  # first use creates the catalog folder
        with tempfile.TemporaryDirectory(
            prefix=".staged-", dir=root, ignore_cleanup_errors=True
        ) as stage:  # outside data/: never read as catalog content
            ParquetDataCatalog(stage).write_data([instrument])
            staged = read_instruments(stage, str(instrument.id))
            if [type(i).to_dict(i) for i in staged] != [wanted]:
                raise OSError(f"{instrument.id}: the written definition does not read back")
            (new_file,) = Path(stage).glob("data/crypto_perpetual/*/*.parquet")
            inst_dir.mkdir(parents=True, exist_ok=True)
            # Listed BEFORE publishing: two writers can never delete each other's new file.
            replaced = [f for f in inst_dir.glob("*.parquet") if f.name != new_file.name]
            new_file.replace(inst_dir / new_file.name)
        for old in replaced:
            old.unlink(missing_ok=True)
        if stored:
            with self._catalog_lock:
                self._catalog = None  # re-read from disk

    def _existing_instrument(self, instrument: CryptoPerpetual) -> CryptoPerpetual | None:
        """The stored definition of ``instrument.id``; None when its parquet is corrupt."""
        import pyarrow.lib

        try:
            found = read_instruments(self.catalog.path, str(instrument.id))
        except (pyarrow.lib.ArrowInvalid, OSError) as e:
            # Only unreadable CONTENT means "rewrite me": pyarrow raises it without an errno.
            # A missing file or a system error (EMFILE, permission) says nothing about the
            # content (pyarrow's FileNotFoundError has no errno either).
            system = isinstance(e, FileNotFoundError | PermissionError)
            if system or getattr(e, "errno", None) is not None:
                raise
            logger.warning("Unreadable instrument parquet for %s (%s); rewriting", instrument.id, e)
            return None
        return {i.id: i for i in found}.get(instrument.id)

    def clear_bar_data(
        self, symbol: str, interval: str, price_type: PriceType = PriceType.LAST
    ) -> None:
        """Remove existing parquet files for a bar type.

        Used before re-writing bars from archive to avoid disjoint interval errors.

        Args:
            symbol: Trading symbol.
            interval: Candle interval.
            price_type: Price the bars were built from (LAST by default; MARK
                for the mark-price series).
        """
        import shutil

        bar_type = get_bar_type(symbol, interval, price_type)
        # NautilusTrader catalog stores bars under data/bar/<bar_type_str>/
        bar_dir = self._catalog_path / "data" / "bar" / str(bar_type)
        if bar_dir.exists():
            shutil.rmtree(bar_dir)
        # Reset catalog cache so it re-reads from disk
        with self._catalog_lock:
            self._catalog = None

    def write_bars(self, bars: list[Bar]) -> None:
        """Write bars to catalog.

        Validates that bars are non-empty and have valid (non-zero) timestamps
        before writing to avoid corrupt 4-byte parquet files.

        Args:
            bars: List of bars to write.
        """
        if not bars:
            return

        # Filter out bars with epoch-zero timestamps (corrupt data)
        valid_bars = [b for b in bars if b.ts_event > 0 and b.ts_init > 0]
        if not valid_bars:
            return

        self.catalog.write_data(valid_bars)

    def get_instruments(self) -> list[CryptoPerpetual]:
        """Get all perpetuals from catalog (the only class it stores); a failed read raises.

        Returns:
            List of instruments.
        """
        return read_instruments(self.catalog.path)

    def get_bar_count(self, symbol: str, interval: str) -> int:
        """Get count of bars for a symbol and interval.

        Uses parquet metadata to count rows without loading data into RAM.

        Args:
            symbol: Trading symbol.
            interval: Candle interval.

        Returns:
            Number of bars.
        """
        bar_type = get_bar_type(symbol, interval)
        bar_dir = self._catalog_path / "data" / "bar" / str(bar_type)
        if not bar_dir.exists():
            return 0
        try:
            import pyarrow.parquet as pq

            total = 0
            for pq_file in bar_dir.glob("*.parquet"):
                meta = pq.read_metadata(pq_file)  # type: ignore[no-untyped-call]
                total += meta.num_rows
            return total
        except Exception:
            # Fallback to loading bars if parquet metadata read fails
            bars = self.catalog.bars(bar_types=[bar_type])
            return len(bars)

    def get_bars(
        self,
        symbol: str,
        interval: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[Bar]:
        """Get bars for a symbol and interval with optional date filtering.

        Args:
            symbol: Trading symbol.
            interval: Candle interval.
            start: Start datetime (inclusive).
            end: End datetime (inclusive).

        Returns:
            List of Bar objects.
        """
        bar_type = get_bar_type(symbol, interval)
        return self.catalog.bars(
            bar_types=[bar_type],
            start=start,
            end=end,  # type: ignore[arg-type]
        )

    def get_bar_date_range(self, symbol: str, interval: str) -> tuple[datetime, datetime] | None:
        """Get date range of bars for a symbol and interval.

        Uses parquet metadata statistics to avoid loading data into RAM.

        Args:
            symbol: Trading symbol.
            interval: Candle interval.

        Returns:
            (start_datetime, end_datetime) or None if no data.
        """
        bar_type = get_bar_type(symbol, interval)
        bar_dir = self._catalog_path / "data" / "bar" / str(bar_type)
        if not bar_dir.exists():
            return None
        try:
            import pyarrow.parquet as pq

            min_ns: int | None = None
            max_ns: int | None = None
            for pq_file in bar_dir.glob("*.parquet"):
                meta = pq.read_metadata(pq_file)  # type: ignore[no-untyped-call]
                schema = pq.read_schema(pq_file)  # type: ignore[no-untyped-call]
                col_idx = schema.get_field_index("ts_event")
                if col_idx < 0:
                    continue
                for rg in range(meta.num_row_groups):
                    stats = meta.row_group(rg).column(col_idx).statistics
                    if stats is None:
                        continue
                    if min_ns is None or stats.min < min_ns:
                        min_ns = stats.min
                    if max_ns is None or stats.max > max_ns:
                        max_ns = stats.max

            if min_ns is None or max_ns is None:
                return None

            return (
                datetime.fromtimestamp(min_ns / 1e9, tz=UTC),
                datetime.fromtimestamp(max_ns / 1e9, tz=UTC),
            )
        except Exception:
            # Fallback to loading bars if parquet metadata read fails
            bars = self.catalog.bars(bar_types=[bar_type])
            if not bars:
                return None
            start_ns = bars[0].ts_event
            end_ns = bars[-1].ts_event
            return (
                datetime.fromtimestamp(start_ns / 1e9, tz=UTC),
                datetime.fromtimestamp(end_ns / 1e9, tz=UTC),
            )

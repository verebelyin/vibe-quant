"""Shared stubs for the ingest, funding-interval and mark-klines tests."""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any

import httpx

from vibe_quant.data import ingest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    import pytest

CSV_HEADER = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    "taker_buy_volume,taker_buy_quote_volume,ignore"
)


class FakeInstrument:
    """Stand-in so behavioral tests don't need the NT runtime/catalog."""

    id = "BTCUSDT-PERP.BINANCE"
    size_precision = 8
    price_precision = 2


class FakeCatalog:
    """No-op catalog: keeps the ingest tests off the parquet path."""

    _catalog_path: Path  # set per test by private_catalog_lock

    def write_instrument(self, *a: object, **k: object) -> None: ...
    def clear_bar_data(self, *a: object, **k: object) -> None: ...
    def write_bars(self, *a: object, **k: object) -> None: ...


def kline(open_ms: int, price: float = 100.0) -> tuple[object, ...]:
    return (open_ms, price, price + 1, price - 1, price + 0.5, 10.0, open_ms + 59_999)


def day_start_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() * 1000)


def mark_row(open_ms: int) -> tuple[Any, ...]:
    """A mark-price 1m row in Binance order (volume columns 0, count 60)."""
    return (open_ms, 1.0, 2.0, 0.5, 1.5, 0.0, open_ms + 59_999, 0.0, 60, 0.0, 0.0)


def zip_bytes(filename: str, rows: Iterable[tuple[Any, ...]], *, header: bool = False) -> bytes:
    body = (f"{CSV_HEADER}\n" if header else "") + "".join(
        ",".join(str(v) for v in row) + "\n" for row in rows
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(filename, body)
    return buf.getvalue()


def patch_httpx_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler))
    )


def patch_http(monkeypatch: pytest.MonkeyPatch, served: dict[str, bytes | Exception]) -> list[str]:
    """Serve Vision zips by filename; any other URL is a 404.

    Returns the requested URL paths so a test can assert which zips were hit.
    """
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        item = served.get(request.url.path.rsplit("/", 1)[-1])
        if item is None:
            return httpx.Response(404)
        if isinstance(item, Exception):
            raise item
        return httpx.Response(200, content=item)

    patch_httpx_client(monkeypatch, handler)
    return seen


def daily_urls(seen: list[str]) -> list[str]:
    return [p.rsplit("/", 1)[-1] for p in seen if "/daily/" in p]


def monthly_urls(seen: list[str]) -> list[str]:
    return [p.rsplit("/", 1)[-1] for p in seen if "/monthly/" in p]


def stub_catalog_ingest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "create_instrument", lambda _symbol: FakeInstrument())
    monkeypatch.setattr(ingest, "klines_to_bars", lambda *a, **k: [])
    monkeypatch.setattr(ingest, "aggregate_bars", lambda *a, **k: [])
    monkeypatch.setattr(ingest, "get_bar_type", lambda *a, **k: None)

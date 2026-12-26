"""Data-layer hardening.

- ``ingest_all`` / ``update_all`` record a ``partial`` download session (with the
  failed months/ranges) instead of silently reporting ``completed``.
- ``write_instrument`` only treats genuinely unreadable/corrupt parquet as
  "replace me"; any other error propagates and nothing is deleted, and the
  old definition stays readable until the new one is complete.
- ``RestDownloadError`` survives a pickle round-trip.
- Mutant-killing tests for the retry tuple, the CLI exit codes and the REST
  failed-range recording.

regression: vibe-quant-yul7u.26
"""

from __future__ import annotations

import errno
import json
import os
import pickle
from pathlib import Path
from typing import Any

import pytest
from nautilus_trader.model.instruments import CryptoPerpetual

from vibe_quant.data import downloader, ingest
from vibe_quant.data.archive import RawDataArchive
from vibe_quant.data.catalog import CatalogManager, create_instrument


class _NoopCatalog:
    """Catalog stand-in for session tests: ingest_symbol is monkeypatched."""

    _catalog_path: Path  # set per test by private_catalog_lock

    def write_instrument(self, *a: object, **k: object) -> None: ...
    def clear_bar_data(self, *a: object, **k: object) -> None: ...
    def write_bars(self, *a: object, **k: object) -> None: ...


@pytest.fixture(autouse=True)
def private_catalog_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Writers lock <catalog>/.write.lock: a per-test dir, never the real data/catalog."""
    monkeypatch.setattr(_NoopCatalog, "_catalog_path", tmp_path / "catalog", raising=False)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "raw.db"


@pytest.fixture
def sessions_env(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ingest's module-level archive/catalog at a tmp db."""
    monkeypatch.setattr(ingest, "RawDataArchive", lambda *a, **k: RawDataArchive(db_path))
    monkeypatch.setattr(ingest, "CatalogManager", lambda *a, **k: _NoopCatalog())
    return db_path


def _last_session(db_path: Path) -> Any:
    archive = RawDataArchive(db_path)
    try:
        return archive.get_download_sessions(1)[0]
    finally:
        archive.close()


class TestPartialSessionStatus:
    def test_ingest_all_marks_partial_and_lists_failures(
        self, sessions_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_symbol(symbol: str, **kw: Any) -> dict[str, Any]:
            return {
                "klines_fetched": 0,
                "klines_inserted": 0,
                "failed_months": ["2024-01"],
                "failed_ranges": ["2024-03-05T00:01:00+00:00..2024-03-20T00:00:00+00:00"],
                "unavailable_months": [],
            }

        monkeypatch.setattr(ingest, "ingest_symbol", fake_symbol)
        monkeypatch.setattr(ingest, "ingest_funding_rates", lambda symbol, **kw: 0)

        ingest.ingest_all(symbols=["BTCUSDT"], verbose=False)

        row = _last_session(sessions_env)
        assert row["status"] == "partial"
        payload = json.loads(row["error_message"])
        assert payload["BTCUSDT"]["failed_months"] == ["2024-01"]
        assert payload["BTCUSDT"]["failed_ranges"] == [
            "2024-03-05T00:01:00+00:00..2024-03-20T00:00:00+00:00"
        ]

    def test_ingest_all_completed_when_clean(
        self, sessions_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            ingest,
            "ingest_symbol",
            lambda symbol, **kw: {
                "klines_fetched": 3,
                "klines_inserted": 3,
                "failed_months": [],
                "failed_ranges": [],
                "unavailable_months": [],
            },
        )
        monkeypatch.setattr(ingest, "ingest_funding_rates", lambda symbol, **kw: 0)

        ingest.ingest_all(symbols=["BTCUSDT"], verbose=False)

        row = _last_session(sessions_env)
        assert row["status"] == "completed"
        assert row["error_message"] is None

    def test_update_all_marks_partial_and_lists_failures(
        self, sessions_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_update(
            symbol: str, archive: Any = None, catalog: Any = None, verbose: bool = True
        ) -> dict[str, Any]:
            return {
                "new_klines": 0,
                "new_funding_rates": 0,
                "failed_ranges": ["2024-03-05T00:01:00+00:00..2024-03-20T00:00:00+00:00"],
            }

        monkeypatch.setattr(ingest, "update_symbol", fake_update)

        ingest.update_all(symbols=["BTCUSDT"], verbose=False)

        row = _last_session(sessions_env)
        assert row["status"] == "partial"
        payload = json.loads(row["error_message"])
        assert payload["BTCUSDT"]["failed_ranges"] == [
            "2024-03-05T00:01:00+00:00..2024-03-20T00:00:00+00:00"
        ]


class TestWriteInstrumentHardening:
    @staticmethod
    def _stored(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    @pytest.mark.parametrize("code", [errno.EMFILE, errno.EACCES])
    def test_failed_read_raises_and_deletes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
    ) -> None:
        """Too many open files (or no permission) is not a corrupt file: the healthy
        definition stays byte-identical, for a write and for a plain read."""
        mgr = CatalogManager(tmp_path)
        inst = create_instrument("ETHUSDT")
        mgr.write_instrument(inst)
        before = self._stored(tmp_path)
        _ = mgr.catalog  # open: the failure hits the instrument read, as in the incident

        def refuse(path: object) -> list[str]:
            raise OSError(code, os.strerror(code), str(path))

        with monkeypatch.context() as broken:
            broken.setattr("time.sleep", lambda *_: None)
            broken.setattr(os, "listdir", refuse)
            broken.setattr("fsspec.implementations.local.os.scandir", refuse)
            for call in (lambda: mgr.write_instrument(inst), mgr.get_instruments):
                with pytest.raises(OSError) as err:
                    call()
                assert err.value.errno == code

        assert self._stored(tmp_path) == before

    @staticmethod
    def _with_fee(fee: str, ts: int = 0) -> CryptoPerpetual:
        base = CryptoPerpetual.to_dict(create_instrument("ETHUSDT"))
        return CryptoPerpetual.from_dict({**base, "taker_fee": fee, "ts_init": ts})

    def _fees(self, root: Path) -> list[str]:
        return [str(i.taker_fee) for i in CatalogManager(root).get_instruments()]

    def test_old_definition_stays_readable_until_the_new_one_is_complete(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The state a crash would leave: at the parquet write the live definition is still
        there; when the write fails, the catalog is byte-identical."""
        mgr = CatalogManager(tmp_path)
        mgr.write_instrument(self._with_fee("0.009"))
        before = self._stored(tmp_path)
        seen: list[list[str]] = []

        def no_space(*_: object, **__: object) -> None:
            seen.append(self._fees(tmp_path))
            raise OSError(errno.ENOSPC, "No space left on device")

        with monkeypatch.context() as broken:
            broken.setattr("pyarrow.parquet.write_table", no_space)
            with pytest.raises(OSError, match="No space left"):
                mgr.write_instrument(self._with_fee("0.007"))
        assert seen == [["0.009"]]
        assert self._stored(tmp_path) == before

        mgr.write_instrument(self._with_fee("0.007"))
        assert self._fees(tmp_path) == ["0.007"]
        assert [p.name for p in tmp_path.iterdir()] == ["data"]  # no staging folder left

    @pytest.mark.parametrize(("peer_ts", "stored"), [(0, ["0.007"]), (5, ["0.003", "0.007"])])
    def test_a_second_writer_never_costs_the_definition_or_fakes_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peer_ts: int, stored: list[str]
    ) -> None:
        """A peer publishes while this writer's file is staged. NT would skip an existing file
        name and report success; here the requested definition is stored, and a peer's file of
        another name survives."""
        mgr = CatalogManager(tmp_path)
        mgr.write_instrument(self._with_fee("0.009", ts=1))
        real, peer = Path.replace, CatalogManager(tmp_path)

        def peer_first(source: Path, target: Path) -> Path:
            monkeypatch.setattr(Path, "replace", real)
            peer.write_instrument(self._with_fee("0.003", ts=peer_ts))
            return real(source, target)

        monkeypatch.setattr(Path, "replace", peer_first)
        mgr.write_instrument(self._with_fee("0.007"))
        assert sorted(self._fees(tmp_path)) == stored

    def test_a_file_missing_for_a_moment_is_not_a_corrupt_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """pyarrow's FileNotFoundError carries no errno, like its error for corrupt content."""
        import pyarrow.dataset

        mgr = CatalogManager(tmp_path)
        mgr.write_instrument(self._with_fee("0.009"))
        before, real = self._stored(tmp_path), pyarrow.dataset.dataset

        def vanish_once(files: list[str], *args: Any, **kwargs: Any) -> Any:
            path = Path(files[0])
            hidden = path.rename(path.with_suffix(".away"))
            try:
                return real(files, *args, **kwargs)
            finally:
                hidden.rename(path)

        monkeypatch.setattr("pyarrow.dataset.dataset", vanish_once)
        with pytest.raises(FileNotFoundError):
            mgr.write_instrument(self._with_fee("0.007"))
        assert self._stored(tmp_path) == before

    def test_corrupt_parquet_is_replaced_once(self, tmp_path: Path) -> None:
        mgr = CatalogManager(tmp_path)
        inst = create_instrument("BTCUSDT")
        mgr.write_instrument(inst)
        pdir = tmp_path / "data" / "crypto_perpetual" / str(inst.id)

        # Replace with a corrupt, non-epoch parquet name: epoch stubs get removed
        # by cleanup_epoch_parquet before instruments() ever reads them, so this
        # is the path that actually reaches the unreadable-parquet handler.
        for f in pdir.glob("*.parquet"):
            f.unlink()
        bad = pdir / "2024-01-01T00-00-00-000000000Z_2024-01-01T01-00-00-000000000Z.parquet"
        bad.write_bytes(b"not a parquet" * 300)

        mgr.write_instrument(inst)  # corrupt -> rmtree + rewrite

        got = CatalogManager(tmp_path).get_instruments()
        assert [i.id for i in got] == [inst.id]

        files = list(pdir.glob("*.parquet"))
        assert len(files) == 1
        mtime = files[0].stat().st_mtime_ns

        mgr.write_instrument(inst)  # now readable and identical -> no churn
        assert files[0].stat().st_mtime_ns == mtime


class TestRestDownloadErrorPickle:
    def test_pickle_round_trip_keeps_fields(self) -> None:
        err = downloader.RestDownloadError("page failed", [(1_000, 1.0, 2.0)], 5_000)
        restored = pickle.loads(pickle.dumps(err))

        assert isinstance(restored, downloader.RestDownloadError)
        assert str(restored) == "page failed"
        assert restored.partial == [(1_000, 1.0, 2.0)]
        assert restored.failed_from == 5_000


class TestD2Mutants:
    def test_eof_error_is_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("time.sleep", lambda *_: None)
        calls: list[int] = []

        def fn() -> str:
            calls.append(1)
            if len(calls) == 1:
                raise EOFError("truncated zip stream")
            return "ok"

        assert downloader._call_with_retry(fn, "eof") == "ok"
        assert len(calls) == 2

    def test_cli_update_exits_1_on_failed_range(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(
            ingest,
            "update_all",
            lambda **k: {"BTCUSDT": {"failed_ranges": ["x..y"]}},
        )
        assert ingest.main(["update", "--symbols", "BTCUSDT"]) == 1
        assert "x..y" in capsys.readouterr().err

    def test_cli_detail_exits_1_on_failed_range(
        self,
        db_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(ingest, "RawDataArchive", lambda *a, **k: RawDataArchive(db_path))
        monkeypatch.setattr(ingest, "CatalogManager", lambda *a, **k: _NoopCatalog())
        monkeypatch.setattr(ingest, "ingest_detail_data", lambda **k: {"failed_ranges": ["x..y"]})
        code = ingest.main(["detail", "--symbols", "BTCUSDT", "--start", "2024-01-01"])
        assert code == 1
        assert "x..y" in capsys.readouterr().err

    def test_fetch_rest_klines_records_range_and_returns_partial(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        partial: list[tuple[Any, ...]] = [(1_000, 1.0, 2.0)]

        def boom(*a: Any, **k: Any) -> list[Any]:
            raise downloader.RestDownloadError("500", partial, 2_000)

        monkeypatch.setattr(ingest, "download_recent_klines", boom)
        failed: list[str] = []
        out = ingest._fetch_rest_klines("BTCUSDT", "1m", 0, 10_000, failed)
        assert out == partial
        assert len(failed) == 1

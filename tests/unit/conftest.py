"""Pytest fixtures for the vibe_quant unit suite."""

from __future__ import annotations

import atexit
import contextlib
import functools
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from scripts.agents.gate_slots import pid_alive

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from vibe_quant.data.archive import RawDataArchive
    from vibe_quant.db.state_manager import StateManager


_GIT_ENV_OVERRIDES = {
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "gate",
    "GIT_AUTHOR_EMAIL": "gate@test",
    "GIT_COMMITTER_NAME": "gate",
    "GIT_COMMITTER_EMAIL": "gate@test",
}


def git_env() -> dict[str, str]:
    """The caller's env minus GIT_* pointers and with a hermetic git identity."""
    drop = {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(_GIT_ENV_OVERRIDES)
    return env


def git(repo: Path, *args: str) -> str:
    """Run one hermetic git command in ``repo`` and return its stdout."""
    out = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=git_env(),
    )
    return out.stdout


def load_script(name: str, path: Path) -> Any:
    """Load a script by path under ``name`` in ``sys.modules``, reusing it across test modules."""
    if name in sys.modules:
        return sys.modules[name]
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def archive(tmp_path: Path) -> Iterator[RawDataArchive]:
    """A RawDataArchive on a per-test temp DB, closed at teardown."""
    from vibe_quant.data.archive import RawDataArchive

    arc = RawDataArchive(tmp_path / "test_archive.db")
    yield arc
    arc.close()


# ------------------------------------------------------- inherited swarm env guard
#
# The gate runs ``pytest tests/unit`` as a child of the worker's shell and ``real_run``
# merges ``os.environ`` into every tool subprocess (swarm_check.py:218), so the unit suite
# inherits the SWARM_* vars that scripts/agents/cmd-task.sh exports. ``swarm_check.main``
# resolves ``cfg.bus`` from ``$SWARM_BUS`` (swarm_check.py:1072) and the gate then
# posted ``<worktree>: GATE PASS`` into that directory (it no longer posts), so every gate test calling
# ``main()`` without ``--bus`` posted DMs into the LIVE job bus: one worker's gate run
# collected ~30 of them. An inherited ``SWARM_AGENT`` alone is a bus-inbox FAIL, which
# made TestIntegration::test_script_gate_pass/_fail red too. A unit test must never read
# or write a real swarm bus, board or telemetry ledger.
#
# Tests that need one of these variables set it themselves *after* this fixture (a
# function-scoped autouse fixture runs before the test body): test_swarm_bus.py's
# _fast_poll (SWARM_BOARD) and test_telemetry.py's _isolated_ledger (SWARM_TELEMETRY)
# both re-point theirs at tmp dirs anyway, and the SWARM_CHECK_* stub tests in
# test_swarm_check.py set theirs in the test body. monkeypatch restores the caller's env
# at teardown.
#
# Read somewhere under scripts/agents: SWARM_BUS, SWARM_AGENT, SWARM_BOARD, SWARM_JOBS
# (bus.py); SWARM_CHECK_RUFF / SWARM_CHECK_MYPY / SWARM_CHECK_PYTEST /
# SWARM_CHECK_ALLOW_STUBS (swarm_check.py); SWARM_TELEMETRY, SWARM_BUS_ANNOUNCE,
# SWARM_HOOKS. The prefix sweep is deliberate -- a new SWARM_* var must not need this
# fixture edited before the suite stays hermetic.
#
# It holds its OWN MonkeyPatch instance rather than the shared ``monkeypatch`` fixture:
# TestPassCache::test_stamp_write_is_atomic calls ``monkeypatch.undo()`` mid-test, which
# undoes everything that instance recorded -- the strip included -- and the gate runs after
# the undo then posted to the caller's bus again (measured with a timestamped -v run:
# the last live-bus DM of a worker's gate run came from exactly that test).


@pytest.fixture(autouse=True)
def _forbid_inherited_swarm_env() -> Iterator[None]:
    """Strip the caller's SWARM_* vars so no test can reach a real swarm bus/board/ledger."""
    guard = pytest.MonkeyPatch()
    for name in [key for key in os.environ if key.startswith("SWARM_")]:
        guard.delenv(name, raising=False)
    # bus.py's product default is the board (DEFAULT_STORE): the suite stays on JSONL unless a
    # board test sets SWARM_STORE=board itself (test_board_store.py's ``board`` fixture)
    guard.setenv("SWARM_STORE", "jsonl")
    yield
    guard.undo()


# ------------------------------------------------------------------ board isolation
#
# The swarm's Vercel Board (`vb`, scripts/agents/boardctl.py) is found through BOARD_URL
# and posts as BOARD_PROFILE; BOARD_TOKEN / BOARD_NAME pick a token or a team board. A
# worker shell exports them, so a test (or a child it spawns) would read or post to the
# real board. BOARD_URL is pinned to an unroutable port (a `vb` call fails instead of
# falling back to a Vercel team board); the rest are removed. Own MonkeyPatch instance,
# for the reason given above. A test that needs a board uses ``board_server``.

#: Where a unit test's BOARD_URL points: discard port, nothing listens there.
UNROUTABLE_BOARD_URL = "http://127.0.0.1:9/api/board"
_BOARD_ENV_REMOVED = ("BOARD_PROFILE", "BOARD_TOKEN", "BOARD_NAME")


@pytest.fixture(autouse=True)
def _forbid_inherited_board_env() -> Iterator[None]:
    """Pin BOARD_URL to an unroutable URL and drop BOARD_PROFILE/TOKEN/NAME."""
    guard = pytest.MonkeyPatch()
    guard.setenv("BOARD_URL", UNROUTABLE_BOARD_URL)
    # `vb read kb/` appends to a retro log in the main checkout: never from a test
    guard.setenv(
        "VQ_KB_READS_LOG", str(Path(tempfile.gettempdir()) / f"vq-kb-reads-{os.getpid()}.jsonl")
    )
    for name in _BOARD_ENV_REMOVED:
        guard.delenv(name, raising=False)
    yield
    guard.undo()


_AGENTS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "agents"


@dataclass(frozen=True)
class BoardServer:
    """A throwaway `vb serve` for tests: pass ``env`` to every subprocess that talks to it."""

    url: str
    dir: Path
    port: int
    env: dict[str, str]

    def vb(
        self, *args: str, profile: str | None = None, stdin: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run ``scripts/agents/bin/vb`` (the launcher, secret scan included) against this board."""
        env = dict(self.env)
        if profile is not None:
            env["BOARD_PROFILE"] = profile
        return subprocess.run(
            [str(_AGENTS_DIR / "bin" / "vb"), *args],
            input=stdin,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )


def free_port() -> int:
    """A loopback port nothing listens on right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def board_env(xdg: Path, url: str) -> dict[str, str]:
    """The caller's env minus every BOARD_* var, pointed at ``url`` with its own token dir.

    Built from scratch rather than from the guarded env: a session fixture is set up
    before the function-scoped guard runs, so os.environ may still hold the caller's board."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("BOARD_")}
    env["BOARD_URL"] = url
    env["XDG_CONFIG_HOME"] = str(xdg)
    env["VQ_KB_READS_LOG"] = str(xdg / "kb-reads.jsonl")
    return env


#: One file per running fixture server, ``<server pid>.json`` = {server, owner, dir}: what the
#: next session reaps when the pytest that owned it was SIGKILLed (no cleanup could run).
BOARD_REGISTRY = Path(tempfile.gettempdir()) / "vq-board-fixture"


def reap_leaked_boards() -> None:
    """Kill each registered `vb serve` whose owning pytest is gone (only a `vb serve` that still
    runs on its recorded dir: a recycled pid is left alone); drop the stale entries."""
    for entry in BOARD_REGISTRY.glob("*.json"):
        try:
            rec = json.loads(entry.read_text())
            server, owner, data = int(rec["server"]), int(rec["owner"]), str(rec["dir"])
        except (OSError, ValueError, KeyError, TypeError):
            entry.unlink(missing_ok=True)
            continue
        if pid_alive(owner):
            continue  # another session's live board
        cmd = subprocess.run(
            ["ps", "-p", str(server), "-o", "command="], capture_output=True, text=True, check=False
        ).stdout
        if " serve " in f" {cmd} " and data in cmd:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(server, signal.SIGKILL)  # its own session (boardctl starts it so)
        entry.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def board_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[BoardServer]:
    """One `vb serve` per xdist worker on a tmp dir + free port; stopped at teardown.

    The server runs in its own process group (boardctl). It is stopped in a ``finally`` and,
    should teardown never run, by an ``atexit`` hook; its pid is registered in
    ``BOARD_REGISTRY``, so a session whose pytest was SIGKILLed leaks it only until the next
    session's fixture reaps it. A missing Node or a failed install fails the test with the
    reason (never a skip)."""
    reap_leaked_boards()
    root = tmp_path_factory.mktemp("board")
    port = free_port()
    url = f"http://127.0.0.1:{port}/api/board"
    env = board_env(root / "xdg", url)
    ctl = [sys.executable, str(_AGENTS_DIR / "boardctl.py")]
    data = root / "data"
    up = subprocess.run(
        [*ctl, "up", "--dir", str(data), "--port", str(port), "--no-inspect"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if up.returncode != 0:
        pytest.fail(f"board_server: boardctl up failed ({up.returncode}): {up.stdout}{up.stderr}")
    pid = int((data / "serve.pid").read_text().strip())
    BOARD_REGISTRY.mkdir(exist_ok=True)
    entry = BOARD_REGISTRY / f"{pid}.json"
    entry.write_text(json.dumps({"server": pid, "owner": os.getpid(), "dir": str(data)}))

    def stop() -> None:
        subprocess.run(
            [*ctl, "down", "--dir", str(data)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        entry.unlink(missing_ok=True)

    atexit.register(stop)
    try:
        yield BoardServer(url=url, dir=data, port=port, env=env)
    finally:
        stop()
        atexit.unregister(stop)


@pytest.fixture(autouse=True)
def _no_telegram_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Delete ``TELEGRAM_BOT_TOKEN``/``TELEGRAM_CHAT_ID`` so the start gate is inert.

    A dev or backend shell with Telegram configured would otherwise make every
    node test reach the probe (and the network guard) and refuse to start with
    ``TelegramUnavailableError``. Tests that want Telegram set
    it in the test body, after this fixture has run.

    regression: vibe-quant-u2r9r
    """
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)


@pytest.fixture(autouse=True)
def _isolate_paper_account_locks(tmp_path: Any) -> Iterator[None]:
    """Point the per-account paper lock dir at this test's tmp_path (never the real ``~``).

    Every CLI/API test reuses the same fake api key, so one real lock file would
    couple parallel xdist workers. ``acquire_account_lock`` and
    ``account_lock_holder`` resolve ``PAPER_LOCK_DIR`` at call time, so patching the
    module attribute reaches ``paper/cli.py`` and the API router alike.

    Own ``MonkeyPatch`` instance, like ``_forbid_inherited_swarm_env``: a test that
    calls ``monkeypatch.undo()`` must not restore the repo path mid-test.

    regression: vibe-quant-rw1g8
    """
    from vibe_quant.paper import account_lock

    guard = pytest.MonkeyPatch()
    guard.setattr(account_lock, "PAPER_LOCK_DIR", tmp_path / "paper_locks")
    yield
    guard.undo()


@pytest.fixture(autouse=True)
def _short_paper_seed(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Seed a paper start with 1,000 bars, not 8,000: every node test replays the whole seed.

    ``test_paper_warmup_*`` checks the seed itself and keeps the real length.
    """
    warmup = sys.modules.get("vibe_quant.paper.warmup")
    if warmup is not None and not request.path.name.startswith("test_paper_warmup_"):
        monkeypatch.setattr(warmup, "SEED_BARS", 1_000)


@pytest.fixture(autouse=True)
def _restore_aux_data_paths() -> Iterator[None]:
    """Undo ``aux_data.configure`` leaks: its archive/catalog paths are module globals.

    ``NTScreeningRunner`` re-configures them on every run -- with the run's tmp
    catalog in tests -- and never resets, so the last test's tmp path leaks into
    the next test on the same xdist worker. Reset to the import-time defaults
    (None, None), never to a snapshot: a module-scoped fixture that runs a
    runner configures BEFORE this function fixture starts, so a snapshot holds
    its tmp catalog and "restores" the leak.

    regression: vibe-quant-ca3v8
    """
    yield

    aux = sys.modules.get("vibe_quant.dsl.aux_data")
    if aux is not None:
        aux.configure(None, None)


@pytest.fixture(autouse=True)
def _restore_ga_indicator_pool() -> Iterator[None]:
    """Undo ``_apply_indicator_pool_filter`` leaks: it deletes module-global keys.

    ``DiscoveryPipeline._apply_indicator_pool_filter`` filters
    ``operators.INDICATOR_POOL`` (and the derived ``_INDICATOR_NAMES`` list) IN
    PLACE -- correct in production, where discovery runs as a subprocess, but an
    in-process test that runs the pipeline leaves every later test on the same
    xdist worker with a filtered pool. The default pool drops the needs_context
    specs (BTC_TREND, BTC_ROC, OWN_TREND, FUNDING, FUNDING_Z), so a later launch
    test validating a context pool dies with "indicator_pool contains names not
    available for GA discovery: ['BTC_TREND']" instead of its own assertion.
    ``_ensure_pool`` only rebuilds an EMPTY dict, so a filtered pool persists
    (the ordered pair
    ``test_discovery_pipeline.py test_launch_data_precheck.py`` fails 1/87;
    the parallel gate missed it because xdist split the two files apart).

    Snapshot-and-restore rather than rebuild from the registry: the first test of
    a worker starts from the real pool, so restoring the pre-test value is what
    makes a single-file run and a full-suite run see identical state. The import
    is deferred to fixture time and skipped entirely when the discovery package
    is not loaded yet -- importing it at conftest module scope would pull
    ``vibe_quant.discovery`` into every unit collection (see
    ``_NT_EAGER_IMPORT_TEST_MODULES`` in tests/conftest.py for why that matters).

    ``_apply_indicator_pool_filter`` also filters ``genome.MA_POOL`` and the
    derived ``operators._MA_NAMES`` draw list in place, so
    both are snapshot-and-restored here too.

    ``THRESHOLD_RANGES`` / ``_INT_PARAMS`` / ``_PARAM_DEFAULTS`` are built from
    the genome, not from the pools, so they need no restore here.

    The body is ``restore_ga_indicator_pool`` so one test can drive the exact restore
    without relying on test order (an ordered pair broke under xdist worksteal).

    regression: vibe-quant-1xhri
    """
    with restore_ga_indicator_pool():
        yield


@pytest.fixture
def pristine_ga_pool() -> Iterator[None]:
    """Rebuild the lazily-cached GA pool from the registry for each test.

    Any test in the same worker that runs ``DiscoveryPipeline.run()`` filters the
    module-global ``operators.INDICATOR_POOL`` IN PLACE (the default pool drops the
    context specs), and ``_ensure_pool`` never re-populates a non-empty pool. Rebuild
    it so a test sees the real GA pool, then restore the previous state.
    """
    from vibe_quant.discovery import operators as ops

    caches = [
        ops.INDICATOR_POOL,
        ops._INDICATOR_NAMES,
        ops.THRESHOLD_RANGES,
        ops._INT_PARAMS,
        ops._PARAM_DEFAULTS,
    ]
    saved = [(c, c.copy()) for c in caches]
    for c in caches:
        c.clear()
    ops._ensure_pool()
    yield
    for c, snap in saved:
        c.clear()
        if isinstance(c, dict):
            c.update(snap)  # type: ignore[arg-type]
        else:
            c.extend(snap)  # type: ignore[arg-type]


@contextlib.contextmanager
def restore_ga_indicator_pool() -> Iterator[None]:
    """Snapshot the GA pools on entry, restore them on exit (see the fixture above)."""
    ops = sys.modules.get("vibe_quant.discovery.operators")
    if ops is None:
        yield
        return

    genome = sys.modules.get("vibe_quant.discovery.genome")
    saved_pool = dict(ops.INDICATOR_POOL)
    saved_names = list(ops._INDICATOR_NAMES)
    saved_ma_pool = dict(genome.MA_POOL) if genome is not None else None
    saved_ma_names = list(ops._MA_NAMES)

    try:
        yield
    finally:  # a context manager sees the test's exception at `yield`; restore anyway
        ops.INDICATOR_POOL.clear()
        ops.INDICATOR_POOL.update(saved_pool)
        ops._INDICATOR_NAMES.clear()
        ops._INDICATOR_NAMES.extend(saved_names)
        ops._MA_NAMES.clear()
        ops._MA_NAMES.extend(saved_ma_names)
        genome = genome if genome is not None else sys.modules.get("vibe_quant.discovery.genome")
        if genome is not None:
            genome.MA_POOL.clear()
            if saved_ma_pool is not None:
                genome.MA_POOL.update(saved_ma_pool)
            else:
                # First import happened inside the test: nothing had filtered it yet.
                genome.MA_POOL.update(genome.build_ma_pool())


#: Job modules that run an engine on the real catalog.
_ENGINE_JOBS = frozenset({"vibe_quant", "vibe_quant.discovery", "vibe_quant.bankroll"})
_REAL_POPEN = subprocess.Popen


class _JobSubprocess:
    """``subprocess`` as the job manager sees it: an engine job becomes ``sleep 5``.

    A test that mocks ``subprocess.Popen`` still receives the real command.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(subprocess, name)

    def Popen(self, command: list[str], **kwargs: Any) -> Any:  # noqa: N802
        engine = command[1:2] == ["-m"] and command[2] in _ENGINE_JOBS
        if engine and subprocess.Popen is _REAL_POPEN:
            command = ["sleep", "5"]
        return subprocess.Popen(command, **kwargs)


@pytest.fixture(autouse=True)
def _launches_start_no_engine_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """A launch endpoint under test starts a sleeping process, never a real backtest.

    The endpoint returns as soon as the job is spawned, so the test ended while the run went
    on over the real catalog: up to 30 CPU seconds per launch that no test looked at.
    """
    jobs = sys.modules.get("vibe_quant.jobs.manager")
    if jobs is not None:
        monkeypatch.setattr(jobs, "subprocess", _JobSubprocess())


def _noop_data_precheck(*args: object, **kwargs: object) -> None:
    """Stand-in for a launch data precheck (see ``_stub_launch_data_precheck``)."""


@pytest.fixture
def _isolate_research_registry() -> Iterator[None]:
    """Clear the research source registry before and after a test that registers sources."""
    from vibe_quant.research.sources import _reset_for_tests

    _reset_for_tests()
    yield
    _reset_for_tests()


@pytest.fixture
def _clear_rate_cache() -> None:
    """Clear the module-level funding rate cache before a funding-sensitive test module runs."""
    from vibe_quant.validation.funding import clear_rate_cache

    clear_rate_cache()


@pytest.fixture(autouse=True)
def _stub_launch_data_precheck(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neutralise the launch data prechecks (fill ticks, context-indicator aux data).

    ``vibe_quant.api.data_precheck`` reads the catalog (and the funding archive /
    BTC daily bars for context indicators), so a launch test with fake
    symbols/dates would 422 on machine data -- and worktrees symlink the real
    2 GB ``data/archive``. The tests that pin its behaviour opt out with
    ``@pytest.mark.real_data_precheck`` and point it at a tmp catalog.

    regression: vibe-quant-b5xfj
    """
    if request.node.get_closest_marker("real_data_precheck") is not None:
        return
    from vibe_quant.api import data_precheck

    monkeypatch.setattr(data_precheck, "precheck_discovery_data", _noop_data_precheck)
    monkeypatch.setattr(data_precheck, "precheck_screening_data", _noop_data_precheck)


@functools.cache
def _shared_app() -> Any:
    from vibe_quant.api.app import create_app

    return create_app()


def api_app() -> Any:
    """The real API app, wired by the caller through ``app.state``.

    One app per worker, handed out with empty state: FastAPI resolves every route again for
    each new app (~0.1 s), and the routes do not differ between tests. One test holds it at a
    time; a test that needs two apps, or the app's own start-up, calls ``create_app``.
    """
    app = _shared_app()
    app.state._state.clear()
    app.dependency_overrides.clear()
    return app


@pytest.fixture()
async def counting_client(tmp_path: Path) -> AsyncIterator[tuple[Any, ...]]:
    """A temp-DB app whose job manager's ``start_job`` is a counting fake."""
    from unittest.mock import MagicMock

    from httpx import ASGITransport, AsyncClient

    from vibe_quant.api.ws.manager import ConnectionManager
    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.jobs.manager import BacktestJobManager

    db = tmp_path / "test.db"
    app = api_app()
    state = StateManager(db_path=db)
    _ = state.conn
    jobs = BacktestJobManager(db_path=db)
    ws = ConnectionManager()
    await ws.start()
    start_job = MagicMock(return_value=4242)
    jobs.start_job = start_job  # type: ignore[method-assign]
    app.state.state_manager = state
    app.state.job_manager = jobs
    app.state.ws_manager = ws
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, state, start_job
    await ws.stop()
    jobs.close()
    state.close()


@pytest.fixture
def engines() -> Iterator[list[Any]]:
    """Real NT backtest engines shared by the maker-entry harness tests, disposed on exit."""
    created: list[Any] = []
    yield created
    for engine in created:
        engine.dispose()


class PaperApi:
    """An ASGI test client with its app, StateManager and BacktestJobManager."""

    def __init__(self, ac: Any, app: Any, state: Any, jobs: Any) -> None:
        self.ac = ac
        self.app = app
        self.state = state
        self.jobs = jobs


@contextlib.asynccontextmanager
async def open_api(db_path: Path, *, start_job: Any = None) -> AsyncIterator[PaperApi]:
    """The API app on ``db_path``; ``start_job`` replaces the job launch."""
    from httpx import ASGITransport, AsyncClient

    from vibe_quant.api.ws.manager import ConnectionManager
    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.jobs.manager import BacktestJobManager

    app = api_app()
    state = StateManager(db_path=db_path)
    _ = state.conn
    jobs = BacktestJobManager(db_path=db_path)
    ws = ConnectionManager()
    await ws.start()
    app.state.state_manager = state
    app.state.job_manager = jobs
    app.state.ws_manager = ws
    if start_job is not None:
        jobs.start_job = start_job  # type: ignore[method-assign]
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield PaperApi(ac, app, state, jobs)
    await ws.stop()
    jobs.close()
    state.close()


class PaperApiRig:
    """A paper API app on a tmp DB whose ``start_job`` only records the command."""

    def __init__(self, client: PaperApi, tmp: Path) -> None:
        self.ac = client.ac
        self.state = client.state
        self.jobs = client.jobs
        self.tmp = tmp
        self.launched: list[list[str]] = []


#: The days the context-indicator tests read, each with the taker preflight's one-day margin.
_AUX_KLINE_DAYS = (("2025-08-28", "2025-08-31"), ("2026-02-28", "2026-03-08"))
_AUX_KLINE_SYMBOLS = ("BTCUSDT", "ZECUSDT")


@pytest.fixture(scope="session")
def _aux_archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Stored rows of the real archive: every funding row, and the 1m klines of a few days.

    The kline lookup loads a symbol's whole history (millions of rows) and reloads it
    whenever the archive file changes, which the live one does all the time.
    """
    import sqlite3
    from datetime import UTC, datetime

    from vibe_quant.data.archive import RawDataArchive

    source = Path(__file__).resolve().parents[2] / "data" / "archive" / "raw_data.db"
    if not source.exists():
        return source  # the tests that need it skip
    target = tmp_path_factory.mktemp("aux_archive") / "raw_data.db"
    archive = RawDataArchive(target)
    _ = archive.conn  # creates the schema
    archive.close()
    with contextlib.closing(sqlite3.connect(f"file:{target}", uri=True)) as con:
        con.execute("ATTACH DATABASE ? AS src", (f"file:{source.resolve()}?mode=ro",))

        def copy(table: str, where: str = "1", params: tuple[object, ...] = ()) -> None:
            columns = [r[1] for r in con.execute(f"PRAGMA main.table_info({table})")]
            names = ", ".join(columns)
            con.execute(
                f"INSERT INTO main.{table} ({names}) SELECT {names} FROM src.{table} WHERE {where}",
                params,
            )

        copy("raw_funding_rates")
        copy("raw_funding_intervals")
        for symbol in _AUX_KLINE_SYMBOLS:
            for days in _AUX_KLINE_DAYS:
                lo, hi = (
                    int(datetime.fromisoformat(d).replace(tzinfo=UTC).timestamp()) * 1000
                    for d in days
                )
                copy(
                    "raw_klines",
                    "symbol = ? AND interval = '1m' AND open_time >= ? AND open_time < ?",
                    (symbol, lo, hi),
                )
        con.commit()
    return target


@pytest.fixture
def _aux_data(_aux_archive: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point aux lookups at the repo catalog and a slice of its archive; restore after."""
    from vibe_quant.dsl import aux_data

    repo = Path(__file__).resolve().parents[2]
    # an engine run configures the lookups itself, from the default archive path
    monkeypatch.setattr("vibe_quant.data.archive.DEFAULT_ARCHIVE_PATH", _aux_archive)
    aux_data.configure(_aux_archive, repo / "data" / "catalog")
    try:
        yield
    finally:
        aux_data.configure(None, None)


@pytest.fixture
def sm(tmp_state_manager: StateManager) -> StateManager:
    """StateManager on a fresh per-test DB (alias of ``tmp_state_manager``)."""
    return tmp_state_manager


@pytest.fixture
def clear_fallbacks() -> Iterator[None]:
    """Clear the fast-tier fallback store before and after a test."""
    from vibe_quant.fast_tier import fallbacks

    fallbacks.clear()
    yield
    fallbacks.clear()


@pytest.fixture
def no_catalog_clamp(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fakes run no engine, so skip the catalog coverage clamp (data-window clamping/
    failure is covered by tests/unit/test_audit_metrics_window.py)."""
    from vibe_quant.validation.runner import ValidationRunner

    monkeypatch.setattr(
        ValidationRunner, "_clamp_run_window", lambda self, run_config, tf: (run_config, None)
    )


@pytest.fixture
def temp_db() -> Path:
    """Create temporary database file."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        return Path(f.name)


@pytest.fixture
def temp_logs() -> Iterator[Path]:
    """Create temporary logs directory."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def open_at_end_engine() -> Iterator[Any]:
    """A real engine whose long position is left open at the end (flatten stuck in latency)."""
    from nautilus_trader.backtest.engine import BacktestEngine
    from nautilus_trader.backtest.models import FillModel, LatencyModel, MakerTakerFeeModel
    from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
    from nautilus_trader.model.enums import AccountType, OmsType
    from nautilus_trader.model.identifiers import Venue
    from nautilus_trader.model.objects import Currency, Money

    from tests.unit.test_audit_metrics_costs import _Cfg, _EnterAndFlattenOnStop
    from tests.unit.test_fee_schedule import BT, _bar
    from vibe_quant.data.catalog import create_instrument

    engine = BacktestEngine(config=BacktestEngineConfig(logging=LoggingConfig(log_level="ERROR")))
    engine.add_venue(
        venue=Venue("BINANCE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(1_000, Currency.from_str("USDT"))],
        default_leverage=Decimal("10"),
        fill_model=FillModel(prob_fill_on_limit=1.0, prob_slippage=0.0, random_seed=42),
        latency_model=LatencyModel(base_latency_nanos=60_000_000),
        fee_model=MakerTakerFeeModel(),
        bar_execution=True,
        use_position_ids=True,
        use_reduce_only=True,
    )
    engine.add_instrument(create_instrument("BTCUSDT"))
    engine.add_data([_bar(p, i) for i, p in enumerate([10000, 10100, 10200, 10300, 10400])])
    engine.add_strategy(_EnterAndFlattenOnStop(_Cfg(bar_type=BT)))
    engine.run()
    yield engine
    engine.reset()
    engine.dispose()


@pytest.fixture(scope="module")
def btc_hype_catalog(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """BTC 1m from 2024-01-01 (7 days), HYPE 1m from 2024-01-04 (4 days) via NT."""
    from nautilus_trader.persistence.catalog import ParquetDataCatalog

    from tests.unit.test_catalog_origin_runners import DAY, DAY0, _bars
    from vibe_quant.data.catalog import create_instrument

    root = tmp_path_factory.mktemp("origin") / "catalog"
    cat = ParquetDataCatalog(str(root))
    cat.write_data([create_instrument("BTCUSDT"), create_instrument("HYPEUSDT")])
    cat.write_data(_bars("BTCUSDT", DAY0, 7 * 1440, 42_000.0, 20.0, 7))
    cat.write_data(_bars("HYPEUSDT", DAY0 + 3 * DAY, 4 * 1440, 20.0, 0.01, 11))
    return root


@pytest.fixture
async def paper_api_rig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[PaperApiRig]:
    db = tmp_path / "api.db"
    monkeypatch.setattr("vibe_quant.db.connection.DEFAULT_DB_PATH", db)
    monkeypatch.setattr(
        "vibe_quant.api.routers.paper_trading.PAPER_CONFIG_DIR", tmp_path / "paper_configs"
    )
    monkeypatch.setenv("BINANCE_TESTNET_API_KEY", "tk")
    monkeypatch.setenv("BINANCE_TESTNET_API_SECRET", "ts")
    monkeypatch.delenv("BINANCE_API_KEY", raising=False)
    monkeypatch.delenv("BINANCE_API_SECRET", raising=False)

    rig = PaperApiRig(PaperApi(None, None, None, None), tmp_path)

    def fake_start_job(
        run_id: int, job_type: str, command: list[str], log_file: str | None = None
    ) -> int:
        rig.launched.append(command)
        return 4242

    async with open_api(db, start_job=fake_start_job) as client:
        rig.ac = client.ac
        rig.state = client.state
        rig.jobs = client.jobs
        yield rig


@pytest.fixture
def state(tmp_path: Path) -> Iterator[StateManager]:
    """A fresh StateManager on this test's tmp DB, closed at teardown."""
    from vibe_quant.db.state_manager import StateManager

    s = StateManager(db_path=tmp_path / "t.db")
    yield s
    s.close()


@pytest.fixture()
async def app_api_client(tmp_path: Path) -> AsyncIterator[tuple[Any, Any, Any]]:
    """``(client, StateManager, BacktestJobManager)`` of an app that also has a catalog manager."""
    from vibe_quant.data.catalog import CatalogManager

    async with open_api(tmp_path / "test.db") as api:
        api.app.state.catalog_manager = CatalogManager()
        yield api.ac, api.state, api.jobs


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    delays: list[float] = []
    monkeypatch.setattr("time.sleep", delays.append)
    return delays


@pytest.fixture
def capture_runner(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """``NTScreeningRunner``/``ParentFillTicks`` stand-ins capturing each launch."""
    import vibe_quant.screening.nt_runner as ntr
    import vibe_quant.screening.pipeline as sp
    from tests.unit.overfitting_harness import NoTicks

    captured: list[dict[str, object]] = []

    class _CaptureRunner:
        def __init__(self, **kwargs: object) -> None:
            captured.append(kwargs)

        def __call__(self, _params: dict[str, object]) -> object:
            return type("M", (), {"sharpe_ratio": 1.0, "total_return": 0.1})()

    monkeypatch.setattr(ntr, "NTScreeningRunner", _CaptureRunner)
    monkeypatch.setattr(sp, "ParentFillTicks", lambda *a, **k: NoTicks())
    return captured


@pytest.fixture
def fee_runner_kwargs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Capture the kwargs every NTScreeningRunner is built with (E2)."""
    import vibe_quant.screening.nt_runner as ntr
    import vibe_quant.screening.pipeline as sp
    from tests.unit.overfitting_harness import NoTicks

    captured: list[dict[str, object]] = []

    def _build(**kwargs: object) -> object:
        captured.append(kwargs)

        def _run(_params: dict[str, object]) -> object:
            return type("M", (), {"sharpe_ratio": 1.0, "total_return": 0.1})()

        return _run

    monkeypatch.setattr(ntr, "NTScreeningRunner", _build)
    monkeypatch.setattr(sp, "ParentFillTicks", lambda *a, **k: NoTicks())
    return captured

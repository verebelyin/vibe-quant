"""Regime-cross discovery campaign orchestrator.

Motivation (from the 2026-04-17 handover): before promoting a 1m short
champion we need proof that it survives an opposing-regime window. A
strategy that only worked in the 2025 Q4 bear is not tradeable. This
module drives a multi-discovery campaign:

1. **Train**: run GA discovery on each training window (e.g. pure bear,
   pure bull, mixed) using the existing ``vibe_quant.discovery`` CLI
   as a subprocess.
2. **Promote**: extract top-K chromosomes per training window from
   ``backtest_results.notes.top_strategies``.
3. **OOS**: validate each chromosome against each OOS window via the
   existing ``vibe_quant.validation`` CLI.
4. **Matrix**: aggregate results into a per-(champion, window) grid.

Campaign metadata lives in ``backtest_runs.parameters`` under the key
``campaign_id`` (a random hex string) so all related rows can be
recovered without a new table. Discovery rows use
``run_mode='regime_cross_discovery'`` and OOS validations use
``run_mode='regime_cross_oos'``.

Typical usage::

    from vibe_quant.discovery.campaign import (
        RegimeCrossConfig, plan_campaign, run_campaign, build_matrix_report,
    )
    cfg = RegimeCrossConfig.from_yaml("campaign.yaml")
    plan = plan_campaign(cfg, state)
    run_campaign(plan, state)
    print(build_matrix_report(plan.campaign_id, state).as_text())
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from vibe_quant.db.result_notes import parse_notes
from vibe_quant.jobs.manager import BacktestJobManager, JobStatus
from vibe_quant.metrics import fmt_sharpe

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vibe_quant.db.state_manager import StateManager

logger = logging.getLogger(__name__)


RUN_MODE_DISCOVERY = "regime_cross_discovery"
RUN_MODE_OOS = "regime_cross_oos"


@dataclass(frozen=True, slots=True)
class TrainWindow:
    """One training window for GA discovery.

    Attributes:
        label: Short human label (e.g. ``"bear_2025_q4"``).
        start: ISO date (``YYYY-MM-DD``).
        end: ISO date.
        direction: ``"long"``, ``"short"``, or ``"both"``.
    """

    label: str
    start: str
    end: str
    direction: str


@dataclass(frozen=True, slots=True)
class OOSWindow:
    """One out-of-sample window used to cross-validate survivors."""

    label: str
    start: str
    end: str


@dataclass(frozen=True, slots=True)
class RegimeCrossConfig:
    """Parsed campaign configuration.

    Loaded via ``RegimeCrossConfig.from_yaml``. Arbitrary extras (GA
    knobs) flow through into discovery CLI args.
    """

    name: str
    symbol: str
    timeframe: str
    train_windows: list[TrainWindow]
    oos_windows: list[OOSWindow]
    population_size: int = 100
    max_generations: int = 20
    top_k: int = 3
    extra_discovery_args: list[str] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: Path | str) -> RegimeCrossConfig:
        """Parse a YAML campaign config. Raises ValueError on missing fields."""
        import yaml  # deferred: pyyaml is already a dep but keep import local

        raw = yaml.safe_load(Path(path).read_text())
        if not isinstance(raw, dict):
            msg = f"Campaign config must be a YAML mapping, got {type(raw).__name__}"
            raise ValueError(msg)

        required = ("name", "symbol", "timeframe", "train_windows", "oos_windows")
        missing = [k for k in required if k not in raw]
        if missing:
            msg = f"Campaign config missing required fields: {missing}"
            raise ValueError(msg)

        train = [
            TrainWindow(
                label=str(w["label"]),
                start=str(w["start"]),
                end=str(w["end"]),
                direction=str(w.get("direction", "both")),
            )
            for w in raw["train_windows"]
        ]
        oos = [
            OOSWindow(label=str(w["label"]), start=str(w["start"]), end=str(w["end"]))
            for w in raw["oos_windows"]
        ]
        return cls(
            name=str(raw["name"]),
            symbol=str(raw["symbol"]),
            timeframe=str(raw["timeframe"]),
            train_windows=train,
            oos_windows=oos,
            population_size=int(raw.get("population_size", 100)),
            max_generations=int(raw.get("max_generations", 20)),
            top_k=int(raw.get("top_k", 3)),
            extra_discovery_args=list(raw.get("extra_discovery_args", [])),
        )


@dataclass(slots=True)
class CampaignPlan:
    """Materialized campaign state: which runs to execute, keyed by window."""

    campaign_id: str
    config: RegimeCrossConfig
    # window label -> discovery run_id
    discovery_runs: dict[str, int] = field(default_factory=dict)
    # (train_label, champion_idx, oos_label) -> oos run_id
    oos_runs: dict[tuple[str, int, str], int] = field(default_factory=dict)


def _training_fee_params(config: RegimeCrossConfig) -> dict[str, object]:
    """The training discovery's fee opt-out, read from ``extra_discovery_args``.

    A campaign opts out with ``--no-bnb-discount`` in ``extra_discovery_args``; that
    opt-out must reach the persisted training row so its OOS children inherit it,
    instead of the discovered champions silently judged at the new default.
    """
    if "--no-bnb-discount" in config.extra_discovery_args:
        return {"bnb_discount": False}
    return {}


def plan_campaign(config: RegimeCrossConfig, state: StateManager) -> CampaignPlan:
    """Create ``backtest_runs`` rows for every training discovery.

    Only training discoveries are planned upfront. OOS rows are planned
    after discovery finishes — they need the surviving chromosomes as
    strategies.
    """
    campaign_id = uuid.uuid4().hex[:12]
    plan = CampaignPlan(campaign_id=campaign_id, config=config)

    for tw in config.train_windows:
        params = {
            "campaign_id": campaign_id,
            "campaign_name": config.name,
            "window_label": tw.label,
            "direction": tw.direction,
            "population_size": config.population_size,
            "max_generations": config.max_generations,
            **_training_fee_params(config),
        }
        run_id = state.create_backtest_run(
            strategy_id=None,
            run_mode=RUN_MODE_DISCOVERY,
            symbols=[config.symbol],
            timeframe=config.timeframe,
            start_date=tw.start,
            end_date=tw.end,
            parameters=params,
        )
        plan.discovery_runs[tw.label] = run_id
        logger.info(
            "planned regime-cross discovery: window=%s direction=%s run_id=%d",
            tw.label,
            tw.direction,
            run_id,
        )

    return plan


def _run_job_via_manager(
    run_id: int,
    job_type: str,
    cmd: list[str],
    job_manager: BacktestJobManager,
    log_path: Path | None,
    poll_interval: float = 1.0,
) -> int:
    """Launch ``cmd`` through ``job_manager`` and block until it exits.

    Registers the run in ``background_jobs`` so it's visible in the UI
    active-jobs panel and reachable by the per-run kill endpoints. Polls
    ``is_process_alive`` on the returned PID and returns 0 on
    ``COMPLETED`` status, 1 otherwise — preserving the ``subprocess.run``
    contract the campaign runner was written against.
    """
    logger.info("launching: %s", " ".join(cmd))
    log_file: str | None = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = str(log_path)

    pid = job_manager.start_job(run_id, job_type, cmd, log_file=log_file)
    logger.info("campaign job registered: run_id=%d pid=%d type=%s", run_id, pid, job_type)

    while job_manager.is_process_alive(pid):
        time.sleep(poll_interval)

    # Flip status from RUNNING → FAILED if subprocess died without
    # calling mark_completed. No-op if subprocess already recorded final
    # status.
    status = job_manager.sync_job_status(run_id)
    return 0 if status == JobStatus.COMPLETED else 1


def run_discovery_subprocess(
    run_id: int,
    config: RegimeCrossConfig,
    window: TrainWindow,
    job_manager: BacktestJobManager,
    python_bin: str = sys.executable,
    log_dir: Path | str | None = None,
    *,
    stored_parameters: Mapping[str, object] | None = None,
) -> int:
    """Launch a single discovery as a tracked subprocess. Returns exit code.

    ``stored_parameters`` are the run row's persisted parameters. A resumed training run
    whose stored ``bnb_discount: false`` is re-applied so the rebuilt command runs on the
    basis the row recorded, even when the caller's ``extra_discovery_args`` omit the flag.
    """
    cmd = [
        python_bin,
        "-m",
        "vibe_quant.discovery",
        "--run-id",
        str(run_id),
        "--symbols",
        config.symbol,
        "--timeframe",
        config.timeframe,
        "--start-date",
        window.start,
        "--end-date",
        window.end,
        "--direction",
        window.direction,
        "--population-size",
        str(config.population_size),
        "--max-generations",
        str(config.max_generations),
        *(
            arg
            for arg in config.extra_discovery_args
            if arg not in ("--bnb-discount", "--no-bnb-discount")
        ),
        *_fee_args(config, stored_parameters or {}),
    ]
    log_path = Path(log_dir) / f"regime_cross_{run_id}.log" if log_dir else None
    rc = _run_job_via_manager(run_id, "discovery", cmd, job_manager, log_path)
    logger.info("discovery run_id=%d exit=%d", run_id, rc)
    return rc


def _fee_args(config: RegimeCrossConfig, stored_parameters: Mapping[str, object]) -> list[str]:
    """The fee flag a training command must carry.

    A campaign opts out through ``extra_discovery_args`` and stores it on the row; either
    source means the opt-out, so a resumed row written before the key existed still runs
    the basis its campaign configured. ``--no-bnb-discount`` is the CLI's only spelling.
    """
    opted_out = (
        stored_parameters.get("bnb_discount") is False
        or "--no-bnb-discount" in config.extra_discovery_args
    )
    return ["--no-bnb-discount"] if opted_out else []


def _child_fee_params(state: StateManager, discovery_run_id: int) -> dict[str, object]:
    """The fee run parameters an OOS child inherits from its training discovery.

    The training run's ``notes.fee_schedule`` is authoritative (a run that predates the
    schedule was found at VIP0 without BNB, per :meth:`DiscoveryRecord.fee_params`), so
    the child is judged at the same fee basis rather than the current default (B5).
    """
    from vibe_quant.discovery.record import DiscoveryRecord

    fee, _source = DiscoveryRecord.load(state, discovery_run_id).fee_params()
    return fee


def extract_top_chromosomes(
    run_id: int, state: StateManager, top_k: int = 3
) -> list[dict[str, object]]:
    """Pull top-K chromosomes from a finished discovery's result notes.

    Discovery writes ``top_strategies`` into ``backtest_results.notes``
    (JSON). Each entry has ``dsl``, ``chromosome``, and fitness fields.
    Returns the first ``top_k`` entries as-is.
    """
    raw_notes = state.get_result_notes_raw(run_id)
    if not raw_notes:
        return []
    try:
        notes = parse_notes(raw_notes)
    except json.JSONDecodeError:
        logger.warning("malformed notes JSON for run_id=%d", run_id)
        return []
    if not isinstance(notes, dict):
        logger.warning("malformed notes JSON for run_id=%d", run_id)
        return []
    tops = notes.get("top_strategies") or []
    if not isinstance(tops, list):
        return []
    if not all(isinstance(t, dict) for t in tops):
        logger.warning("malformed notes JSON for run_id=%d", run_id)
        return []
    return list(tops[:top_k])


def plan_oos_validations(plan: CampaignPlan, state: StateManager) -> CampaignPlan:
    """For each discovery's survivors, create a strategy + OOS run per OOS window.

    Mutates ``plan.oos_runs`` in place. Safe to re-call — existing OOS
    rows matching ``(train_label, champion_idx, oos_label)`` are kept.
    """
    for tw in plan.config.train_windows:
        disc_run_id = plan.discovery_runs.get(tw.label)
        if disc_run_id is None:
            continue
        champions = extract_top_chromosomes(disc_run_id, state, plan.config.top_k)
        if not champions:
            logger.warning("no champions extracted for window=%s run_id=%d", tw.label, disc_run_id)
            continue

        for idx, champ in enumerate(champions):
            dsl = champ.get("dsl")
            if not isinstance(dsl, dict):
                continue
            # Name strategy uniquely so reruns don't collide
            strategy_name = f"rcc_{plan.campaign_id}_{tw.label}_top{idx}"
            try:
                strategy_id = state.create_strategy(
                    name=strategy_name,
                    dsl_config=dsl,
                    description=(
                        f"Regime-cross campaign {plan.config.name}: top-{idx} "
                        f"from window {tw.label}"
                    ),
                    strategy_type="regime_cross",
                )
            except Exception as exc:  # noqa: BLE001 — UNIQUE violation on rerun
                logger.info("strategy %s already exists, reusing (%s)", strategy_name, exc)
                existing_id = state.get_strategy_id_by_name(strategy_name)
                if existing_id is None:
                    continue
                strategy_id = existing_id

            for oos in plan.config.oos_windows:
                key = (tw.label, idx, oos.label)
                if key in plan.oos_runs:
                    continue
                params = {
                    "campaign_id": plan.campaign_id,
                    "campaign_name": plan.config.name,
                    "source_window": tw.label,
                    "champion_idx": idx,
                    "oos_window": oos.label,
                    "discovery_run_id": disc_run_id,
                    # The OOS child is judged at the schedule its training run
                    # discovered the champion under (B5).
                    **_child_fee_params(state, disc_run_id),
                }
                run_id = state.create_backtest_run(
                    strategy_id=strategy_id,
                    run_mode=RUN_MODE_OOS,
                    symbols=[plan.config.symbol],
                    timeframe=plan.config.timeframe,
                    start_date=oos.start,
                    end_date=oos.end,
                    parameters=params,
                )
                plan.oos_runs[key] = run_id
                logger.info(
                    "planned OOS: source=%s champ=%d oos=%s run_id=%d",
                    tw.label,
                    idx,
                    oos.label,
                    run_id,
                )

    return plan


def run_oos_subprocess(
    run_id: int,
    job_manager: BacktestJobManager,
    python_bin: str = sys.executable,
    log_dir: Path | str | None = None,
) -> int:
    """Launch a single validation (OOS) tracked subprocess. Returns exit code."""
    cmd = [python_bin, "-m", "vibe_quant.validation", "--run-id", str(run_id)]
    log_path = Path(log_dir) / f"regime_cross_oos_{run_id}.log" if log_dir else None
    rc = _run_job_via_manager(run_id, "validation", cmd, job_manager, log_path)
    logger.info("oos run_id=%d exit=%d", run_id, rc)
    return rc


def run_campaign(
    plan: CampaignPlan,
    state: StateManager,
    log_dir: Path | str | None = None,
    skip_existing: bool = True,
    job_manager: BacktestJobManager | None = None,
) -> CampaignPlan:
    """Execute discoveries then OOS validations sequentially.

    When ``skip_existing`` is true, any run already marked ``completed``
    is skipped — this makes the runner resumable after crashes.

    All subprocesses are registered with ``job_manager`` so they appear
    in ``background_jobs`` and are reachable by the per-run kill endpoints.
    When ``job_manager`` is omitted a default one is constructed; callers
    sharing a manager (e.g. FastAPI deps) should pass their own.
    """
    owns_manager = job_manager is None
    manager = job_manager or BacktestJobManager()
    try:
        # Phase 2: discoveries
        for tw in plan.config.train_windows:
            run_id = plan.discovery_runs[tw.label]
            if skip_existing and _run_completed(run_id, state):
                logger.info("skipping completed discovery run_id=%d", run_id)
                continue
            row = state.get_backtest_run(run_id) or {}
            stored = row.get("parameters")
            rc = run_discovery_subprocess(
                run_id,
                plan.config,
                tw,
                manager,
                log_dir=log_dir,
                stored_parameters=stored if isinstance(stored, dict) else None,
            )
            if rc != 0:
                logger.warning("discovery run_id=%d returned non-zero (%d); continuing", run_id, rc)

        # Phase 3: plan OOS once discoveries are done, then run them
        plan_oos_validations(plan, state)
        for key, run_id in plan.oos_runs.items():
            if skip_existing and _run_completed(run_id, state):
                logger.info("skipping completed oos run_id=%d (%s)", run_id, key)
                continue
            rc = run_oos_subprocess(run_id, manager, log_dir=log_dir)
            if rc != 0:
                logger.warning("oos run_id=%d returned non-zero (%d); continuing", run_id, rc)
    finally:
        if owns_manager:
            manager.close()

    return plan


def _run_completed(run_id: int, state: StateManager) -> bool:
    return state.get_backtest_run_status(run_id) == "completed"


@dataclass(slots=True)
class MatrixCell:
    """One (champion, oos_window) result cell."""

    source_window: str
    champion_idx: int
    oos_window: str
    sharpe: float | None = None
    total_return: float | None = None
    max_drawdown: float | None = None
    total_trades: int | None = None
    oos_run_id: int | None = None


@dataclass(slots=True)
class MatrixReport:
    """Aggregated campaign report."""

    campaign_id: str
    campaign_name: str
    cells: list[MatrixCell] = field(default_factory=list)

    def as_text(self) -> str:
        """Render as an ASCII table for terminal viewing."""
        if not self.cells:
            return f"Campaign {self.campaign_name} ({self.campaign_id}): no results yet\n"
        header = (
            f"{'source':<18}{'#':>3}  {'oos':<18}"
            f"  {'sharpe365':>9}  {'return%':>8}  {'mdd%':>7}  {'trades':>7}"
        )
        rows = [
            f"Campaign {self.campaign_name} ({self.campaign_id})",
            "",
            header,
            "-" * len(header),
        ]
        for c in self.cells:
            sharpe = f"{fmt_sharpe(c.sharpe):>9}"
            ret = f"{c.total_return * 100:8.2f}" if c.total_return is not None else "   n/a  "
            mdd = f"{c.max_drawdown * 100:7.2f}" if c.max_drawdown is not None else "  n/a  "
            trades = f"{c.total_trades:7d}" if c.total_trades is not None else "   n/a "
            rows.append(
                f"{c.source_window:<18}{c.champion_idx:>3}  {c.oos_window:<18}"
                f"  {sharpe}  {ret}  {mdd}  {trades}"
            )
        return "\n".join(rows) + "\n"


def build_matrix_report(campaign_id: str, state: StateManager) -> MatrixReport:
    """Query all OOS rows for a campaign and assemble the matrix."""
    rows = state.list_campaign_oos_rows(RUN_MODE_OOS, campaign_id)

    cells: list[MatrixCell] = []
    campaign_name = ""
    for row in rows:
        try:
            params = json.loads(row[1]) if row[1] else {}
        except json.JSONDecodeError:
            continue
        if not campaign_name:
            campaign_name = str(params.get("campaign_name", ""))
        cells.append(
            MatrixCell(
                source_window=str(params.get("source_window", "")),
                champion_idx=int(params.get("champion_idx", 0)),
                oos_window=str(params.get("oos_window", "")),
                sharpe=float(row[2]) if row[2] is not None else None,
                total_return=float(row[3]) if row[3] is not None else None,
                max_drawdown=float(row[4]) if row[4] is not None else None,
                total_trades=int(row[5]) if row[5] is not None else None,
                oos_run_id=int(row[0]),
            )
        )
    return MatrixReport(campaign_id=campaign_id, campaign_name=campaign_name, cells=cells)


__all__ = [
    "CampaignPlan",
    "MatrixCell",
    "MatrixReport",
    "OOSWindow",
    "RUN_MODE_DISCOVERY",
    "RUN_MODE_OOS",
    "RegimeCrossConfig",
    "TrainWindow",
    "build_matrix_report",
    "extract_top_chromosomes",
    "plan_campaign",
    "plan_oos_validations",
    "run_campaign",
    "run_discovery_subprocess",
    "run_oos_subprocess",
]

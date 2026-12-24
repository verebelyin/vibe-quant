"""Discovery run-spec: the CLI parser and its launch helpers (bead vibe-quant-rabmo.5).

The parser, the window plan it derives and the launch-time bankroll/leverage
checks live here so adapters (the CLI entrypoint and the API launch precheck)
share one definition of a discovery run.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal, cast

from vibe_quant.bankroll_grid import (
    BankrollCell,
    BankrollGridError,
    bankroll_grid_note,
    build_cells,
    reject_run_level_with_grid,
)
from vibe_quant.discovery.config_check import (
    WindowPlan,
    parse_cross_window_months,
    plan_windows,
)
from vibe_quant.fees import DEFAULT_BNB_DISCOUNT, DEFAULT_TIER, FeeSchedule
from vibe_quant.launch_settings import LaunchSettings
from vibe_quant.liquidation_settings import (
    DEFAULT_LEVERAGE,
    LIQUIDATION_MODES,
    MISSING,
    LiquidationConfigError,
    LiquidationSettings,
    resolve_leverage,
)
from vibe_quant.metrics import sharpe_from_display
from vibe_quant.sizing_settings import SizingSettings
from vibe_quant.symbol_leverage import SymbolLeverageError, check_leverage

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from vibe_quant.api.schemas.discovery import DiscoveryLaunchRequest
    from vibe_quant.discovery.pipeline import DiscoveryConfig, DiscoveryResult
    from vibe_quant.discovery.port import Port
    from vibe_quant.discovery.stop_cap import StopCap
    from vibe_quant.liquidation_settings import LiquidationMode

logger = logging.getLogger(__name__)

# Timeframe-aware bootstrap-CI floor defaults (vibe-quant-gds1c):
# - 1m: high-frequency noise widens Sharpe CIs; 1.0 rejects nearly everything.
# - 4h/1d: ~50-180 trades/yr makes the CI lower bound structurally < 1.0 for
#   ANY strategy (Batch 41: lower bounds -0.77..-1.39 with DSR p=0.0000), so
#   the gate degrades to "must exclude negative Sharpe" instead of blocking
#   the entire timeframe. Explicit --bootstrap-min-sharpe always wins.
_BOOTSTRAP_FLOOR_BY_TIMEFRAME: dict[str, float] = {"1m": 0.5, "4h": 0.0, "1d": 0.0}
_BOOTSTRAP_FLOOR_DEFAULT = 1.0


def _default_bootstrap_min_sharpe(timeframe: str) -> float:
    return _BOOTSTRAP_FLOOR_BY_TIMEFRAME.get(timeframe, _BOOTSTRAP_FLOOR_DEFAULT)


# Default TRAIN fraction: every discovery gets a 20% holdout that is used once,
# as the final pass/fail gate (vibe-quant-e70tl.5). Pass --train-test-split 0
# to opt out explicitly.
DEFAULT_TRAIN_TEST_SPLIT = 0.8


# Stored (252-day) meaning of an untyped Sharpe limit. A typed limit is in 365-day units
# (the units on screen) and converted once by ``resolved_*_min_sharpe`` (vibe-quant-clmmc.15).
_DEFAULT_CROSS_WINDOW_MIN_SHARPE = 0.5
_DEFAULT_HOLDOUT_MIN_SHARPE = 0.0


def _finite_float(text: str) -> float:
    """argparse type for a typed Sharpe limit: NaN and +-inf (``1e400``) are exit 2 at parse."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return value


class _RemovedSharpeFlag(argparse.Action):
    """A 252-day Sharpe flag that no longer exists: exit 2 pointing at its 365-day successor.

    Registered (not dropped) so argparse cannot abbreviate the old name to the new one and
    silently run a 365-day limit from a 252-day habit.
    """

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[str] | None,
        option_string: str | None = None,
    ) -> None:
        parser.error(
            f"{option_string} was removed: limits are typed in 365-day units now; "
            f"use {option_string}-365 (old value x 1.2035)"
        )


@dataclass(frozen=True)
class RunOption:
    """Everything the launch paths need to know about one ``DiscoveryRunSpec`` field.

    Attributes:
        flag: The CLI flag ``to_argv`` writes.
        parser: The ``add_argument`` settings (type, default, choices, help, ...).
        api: The API request field, also the key in the stored run parameters. ``None``: the
            API has no field for it.
        sent: When an API launch passes the option on: ``changed`` = only when it differs from
            the CLI default, ``always``, or ``custom`` = ``from_request`` decides by hand.
        stored: When ``to_params`` stores it: ``given`` = when passed on, ``always``, or
            ``custom`` = by hand (or never).
        replaces: A removed 252-day Sharpe flag that must exit 2 pointing at this one.
        positive_flag: A second flag that sets the option back to its default ``True``.
    """

    flag: str
    parser: Mapping[str, Any]
    api: str | None = None
    sent: Literal["always", "changed", "custom"] = "changed"
    stored: Literal["always", "given", "custom"] = "given"
    replaces: str | None = None
    positive_flag: tuple[str, str] | None = None  # (flag, help)

    @property
    def bare(self) -> bool:
        """A store_true/store_false flag: its presence carries the value."""
        return "action" in self.parser


def _option(
    flag: str,
    *,
    api: str | None = None,
    sent: Literal["always", "changed", "custom"] = "changed",
    stored: Literal["always", "given", "custom"] = "given",
    replaces: str | None = None,
    positive_flag: tuple[str, str] | None = None,
    **parser: Any,
) -> dict[str, RunOption]:
    """``field(metadata=...)`` for one option; ``parser`` goes to ``add_argument``."""
    return {"option": RunOption(flag, parser, api, sent, stored, replaces, positive_flag)}


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for discovery jobs."""
    parser = argparse.ArgumentParser(
        prog="vibe-quant discovery",
        description="Run genetic strategy discovery",
    )
    parser.add_argument("--run-id", type=int, required=True, help="Backtest run ID")
    for dest, option in OPTIONS.items():
        if option.replaces is not None:
            parser.add_argument(
                option.replaces, nargs="?", action=_RemovedSharpeFlag, default=argparse.SUPPRESS,
                help=argparse.SUPPRESS,
            )  # fmt: skip
        if option.positive_flag is not None:
            flag, text = option.positive_flag
            parser.add_argument(flag, dest=dest, action="store_true", default=True, help=text)
        parser.add_argument(option.flag, dest=dest, **option.parser)
    parser.add_argument("--db", type=str, default=None, help="Database path")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Synthetic mock backtests (no NT). Results are flagged mock=true. "
        "Without --mock, missing catalog data is an error (never a silent mock).",
    )
    return parser


_UNSET = object()

# The sizing options: passed on and stored by ``SizingSettings``' own rule.
_SIZING_DESTS = (
    "max_position_pct",
    "risk_per_trade",
    "max_margin_pct",
    "sizing_mode",
    "sizing_atr_period",
    "sizing_atr_multiplier",
)


def _csv_items(text: str) -> list[str]:
    """A comma-separated option split into its non-empty, stripped items."""
    return [item.strip() for item in text.split(",") if item.strip()]


@dataclass(frozen=True)
class DiscoveryRunSpec:
    """One discovery run as parsed from CLI argv, and the one place its options are declared.

    Every field but ``given`` is one CLI option, typed as argparse produces it, with its
    ``RunOption`` as metadata: the parser, the argv, the API request adapter, the stored
    parameters and ``to_config`` all read it from there. Fields are in ``--help`` and argv
    order. To add an option: declare it here, add the same-named ``DiscoveryConfig`` field
    if the pipeline reads it (``to_config`` passes it on) and the ``DiscoveryLaunchRequest``
    field if the API takes it. ``run_id``, ``db`` and ``mock`` are process settings the CLI
    keeps. ``given`` records which options appeared on the argv, so ``to_argv`` re-emits
    exactly those.
    """

    # 50 x 20 = the launch form's initial (4h) budget: P-2 needed it to recover
    # planted Sharpe 4-5 edges on 4h (journal 2026-10-19, bead vibe-quant-clmmc.1).
    population_size: int = field(
        metadata=_option("--population-size", api="population", sent="always", type=int, default=50)
    )
    max_generations: int = field(
        metadata=_option(
            "--max-generations", api="generations", sent="always", type=int, default=20
        )
    )
    mutation_rate: float = field(
        metadata=_option(
            "--mutation-rate", api="mutation_rate", sent="always", type=float, default=0.1
        )
    )
    crossover_rate: float = field(
        metadata=_option(
            "--crossover-rate", api="crossover_rate", sent="always", type=float, default=0.8
        )
    )
    elite_count: int = field(
        metadata=_option("--elite-count", api="elite_count", sent="always", type=int, default=2)
    )
    tournament_size: int = field(
        metadata=_option(
            "--tournament-size", api="tournament_size", sent="always", type=int, default=3
        )
    )
    convergence_generations: int = field(
        metadata=_option(
            "--convergence-generations",
            api="convergence_generations",
            sent="always",
            type=int,
            default=10,
        )
    )
    max_workers: int = field(
        metadata=_option(
            "--max-workers",
            api="max_workers",
            sent="always",
            type=int,
            default=0,
            help="Parallel workers (0=auto, -1=sequential)",
        )
    )
    symbols: str = field(
        metadata=_option(
            "--symbols", api="symbols", sent="custom", stored="custom", type=str, default="BTCUSDT"
        )
    )
    timeframe: str = field(
        metadata=_option(
            "--timeframe", api="timeframes", sent="custom", stored="custom", type=str, default="4h"
        )
    )
    start_date: str = field(
        metadata=_option(
            "--start-date",
            api="start_date",
            sent="custom",
            stored="custom",
            type=str,
            default="2024-01-01",
        )
    )
    end_date: str = field(
        metadata=_option(
            "--end-date",
            api="end_date",
            sent="custom",
            stored="custom",
            type=str,
            default="2026-02-24",
        )
    )
    indicator_pool: str | None = field(
        metadata=_option(
            "--indicator-pool",
            api="indicator_pool",
            sent="custom",
            stored="custom",
            type=str,
            default=None,
            help="Comma-separated indicator names to use (default: all). An MA name "
            "(KAMA/VIDYA/FRAMA) enables that MA's price-vs-MA genes; an explicit "
            "pool without MA names draws none.",
        )
    )
    direction: str | None = field(
        metadata=_option(
            "--direction",
            api="direction",
            type=str,
            default=None,
            help="Direction constraint: long, short, both, or omit for random",
        )
    )
    port: str | None = field(
        metadata=_option(
            "--port",
            type=str,
            default=None,
            help="Evolve a TradingView port's own parameters instead of a random chromosome: "
            "a port folder or its port.yaml. Excludes --indicator-pool, --direction, --mock, "
            "--evaluator fast, --num-seeds > 1 and the --bankroll-* grid.",
        )
    )
    eval_windows: int = field(
        metadata=_option(
            "--eval-windows",
            api="eval_windows",
            sent="custom",
            type=int,
            default=3,
            help="Split the train range into N sub-windows; fitness is the WORST "
            "window (min Sharpe, min return, max drawdown, min PF; trades summed for "
            "the min-trades gate) and every window needs >= max(1, min_trades // (2N)) "
            "trades. Forces regime-robust strategies (default: 3; pass 1 for a "
            "single window).",
        )
    )
    evaluator: str = field(
        metadata=_option(
            "--evaluator",
            api="evaluator",
            choices=["nt", "fast"],
            default="nt",
            help="GA fitness evaluator: 'nt' = NautilusTrader screening (default); 'fast' = "
            "the fast tier (1m single-symbol replay, exact vs NT screening; other genomes "
            "run on NT), with the top-K re-run on NT before every gate.",
        )
    )
    # Always stored: a row without the key ran before the default flipped, as top_k.
    gate_pool: str = field(
        metadata=_option(
            "--gate-pool",
            api="gate_pool",
            stored="always",
            choices=["top_k", "all"],
            default="all",
            help="Which genomes the champion gates see: 'all' = every genome that passes the "
            "train gate, the gate survivors then capped at top-K by DSR statistic (each "
            "left-out survivor and every rejection counted in notes.rejection_counts) "
            "(default); 'top_k' = only the top-K best-by-fitness diverse genomes.",
        )
    )
    fitness: str = field(
        metadata=_option(
            "--fitness",
            api="fitness",
            choices=["v1", "v2"],
            default="v1",
            help="GA fitness mode: 'v1' = the weighted Sharpe/drawdown/PF/return score (default); "
            "'v2' = the shrunk mark-to-market t-stat plus a parameter-plateau step (notes.fitness "
            "and notes.plateau; neighbours count as DSR trials). Needs --evaluator nt; excludes "
            "--null-gate, --port and --mock.",
        )
    )
    exit_gene_space: str = field(
        metadata=_option(
            "--exit-genes",
            api="exit_gene_space",
            choices=["fixed", "extended"],
            default="fixed",
            help="Exit gene space: 'fixed' = a fixed-%% stop and target per genome (default); "
            "'extended' = the GA also draws ATR/trailing/safety stops, ATR/risk-reward targets "
            "and a time exit (notes.exit_gene_space). Needs --sizing-mode atr, and --leverage 1 "
            "(or a --liquidation-mode / bankroll grid); excludes --port.",
        )
    )
    null_gate: bool = field(
        metadata=_option(
            "--null-gate",
            api="null_gate",
            action="store_true",
            default=False,
            help="Opt-in timing-null gate: a champion's as-traded return must beat 95%% of random "
            "re-timings of its own trades (notes.timing_null_gate). Needs real NT backtests, one "
            "symbol or --symbol-agg worst, --liquidation-mode off and no --bankroll-* grid.",
        )
    )
    symbol_agg: str = field(
        metadata=_option(
            "--symbol-agg",
            api="symbol_agg",
            stored="always",
            choices=["portfolio", "worst", "pooled"],
            default="portfolio",
            help="Multi-symbol scoring: 'portfolio' = one shared-account backtest "
            "over all symbols (default); 'worst' = each symbol backtested alone and "
            "the genome scored by its worst symbol (min Sharpe/return/PF, max DD, "
            "MIN trades per symbol) so no single symbol can carry the rest; 'pooled' = "
            "each symbol on its own account, scored as ONE hypothesis on the equal-weight "
            "pool of their daily mark-to-market returns (needs 2+ symbols and --evaluator nt; "
            "champions need (3N+4)//5 profitable coins).",
        )
    )
    # Always sent: an explicit 0 must reach the CLI to turn its default holdout off.
    train_test_split: float = field(
        metadata=_option(
            "--train-test-split",
            api="train_test_split",
            sent="always",
            type=float,
            default=DEFAULT_TRAIN_TEST_SPLIT,
            help="TRAIN fraction of the date range (default: 0.8 = last 20%% is a "
            "holdout used once as the final pass/fail gate; 0 disables the holdout).",
        )
    )
    cross_window_months: str | None = field(
        metadata=_option(
            "--cross-window-months",
            api="cross_window_months",
            sent="custom",
            stored="custom",
            type=str,
            default=None,
            help="Comma-separated month offsets for cross-window validation (e.g. '1,2'). "
            "Re-runs top strategies on sub-windows of the TRAIN range starting N months "
            "later; every shifted window must pass (the in-sample window never counts).",
        )
    )
    holdout_min_sharpe_365: float | None = field(
        metadata=_option(
            "--holdout-min-sharpe-365",
            replaces="--holdout-min-sharpe",
            type=_finite_float,
            default=None,
            help="Holdout gate: holdout Sharpe (annualised with 365 days, as shown on screen) "
            "must exceed this (default: 0.0).",
        )
    )
    holdout_min_trades: int | None = field(
        metadata=_option(
            "--holdout-min-trades",
            type=int,
            default=None,
            help="Holdout gate trade floor (default: half the train-gate trade rate, "
            "max(1, min_trades * holdout_days / (2 * train_days))).",
        )
    )
    cross_window_min_sharpe_365: float | None = field(
        metadata=_option(
            "--cross-window-min-sharpe-365",
            api="cross_window_min_sharpe_365",
            sent="custom",
            stored="custom",
            replaces="--cross-window-min-sharpe",
            type=_finite_float,
            default=None,
            help="Min Sharpe (annualised with 365 days, as shown on screen) on each shifted "
            "window to count as a pass (default: 0.60 on screen = 0.5 stored).",
        )
    )
    seed_from_run: int | None = field(
        metadata=_option(
            "--seed-from-run",
            api="seed_run_id",
            type=int,
            default=None,
            help="Seed initial population with top chromosomes from a prior discovery run ID",
        )
    )
    wfa_oos_step_days: int = field(
        metadata=_option(
            "--wfa-oos-step-days",
            api="wfa_oos_step_days",
            sent="custom",
            type=int,
            default=0,
            help="Rolling-window stability check step in days (0=disabled). Tiles the "
            "TRAIN range (never the holdout) with N-day windows.",
        )
    )
    wfa_min_consistency: float = field(
        metadata=_option(
            "--wfa-min-consistency",
            api="wfa_min_consistency",
            sent="custom",
            type=float,
            default=0.75,
            help="Min fraction of profitable rolling windows (default: 0.75 = 3/4)",
        )
    )
    num_seeds: int = field(
        metadata=_option(
            "--num-seeds",
            api="num_seeds",
            type=int,
            default=1,
            help="Number of random seeds to run. >1 enables multi-seed ensemble: "
            "runs GA N times, ranks by median Sharpe (default: 1)",
        )
    )
    seed: int | None = field(
        metadata=_option(
            "--seed",
            api="seed",
            stored="custom",
            type=int,
            default=None,
            help="RNG seed for reproducible GA runs. Default: random (recorded in "
            "notes). With --num-seeds >1 it is the base: seed i = base + i*7919.",
        )
    )
    bootstrap_min_sharpe: float | None = field(
        metadata=_option(
            "--bootstrap-min-sharpe",
            api="bootstrap_min_sharpe",
            type=float,
            default=None,
            help="Bootstrap CI lower bound threshold. Candidates whose bootstrap "
            "CI lower bound falls below this t-stat (mean/std*sqrt(n), not an "
            "annualized Sharpe) are rejected. Timeframe-aware "
            "default: 0.5 for 1m (wider CIs on high-freq noise), 0.0 for 4h/1d "
            "(low trade counts make the lower bound structurally < 1.0), "
            "1.0 otherwise.",
        )
    )
    bootstrap_ci_level: float = field(
        metadata=_option(
            "--bootstrap-ci-level",
            type=float,
            default=0.95,
            help="Confidence level for bootstrap t-stat CI (default: 0.95).",
        )
    )
    require_bootstrap_ci: bool = field(
        metadata=_option(
            "--no-bootstrap-ci",
            api="no_bootstrap_ci",
            sent="custom",
            stored="custom",
            action="store_false",
            default=True,
            help="Disable the bootstrap t-stat CI hard guardrail.",
        )
    )
    require_dsr: bool = field(
        metadata=_option(
            "--no-dsr",
            action="store_false",
            default=True,
            help="Disable the Deflated Sharpe Ratio soft guardrail.",
        )
    )
    dsr_rule: str = field(
        metadata=_option(
            "--dsr-rule",
            choices=["emax", "q95"],
            default="q95",
            help="DSR critical value: q95 (default, quantile-matched Monte-Carlo "
            "spread; design-dsr-q95) or emax (legacy E[maxZ] + 1.6449, reproduces "
            "earlier runs).",
        )
    )
    require_buy_hold: bool = field(
        metadata=_option(
            "--no-buy-hold-gate",
            action="store_false",
            default=True,
            help="Disable the fail-closed buy-and-hold champion gate.",
        )
    )
    fee_tier: str = field(
        metadata=_option(
            "--fee-tier",
            api="fee_tier",
            type=str,
            default=DEFAULT_TIER,
            help="Binance USDT-M VIP fee tier for every screening backtest of this "
            "run (default: VIP0).",
        )
    )
    bnb_discount: bool = field(
        metadata=_option(
            "--no-bnb-discount",
            api="bnb_discount",
            positive_flag=(
                "--bnb-discount",
                "Charge the BNB-discounted fee rate (the default). Accepted as the "
                "historic positive spelling; an enabled discount is not stored.",
            ),
            action="store_false",
            default=DEFAULT_BNB_DISCOUNT,
            help="Charge the full tier rate instead of the default BNB-discounted "
            "rate (x0.9: VIP0 maker 0.00018 / taker 0.00045).",
        )
    )
    liquidation_mode: str = field(
        metadata=_option(
            "--liquidation-mode",
            api="liquidation_mode",
            sent="custom",
            stored="custom",
            choices=list(LIQUIDATION_MODES),
            default="off",
            help="Liquidation mode for every screening backtest of this run "
            "(off, isolated or cross; default: off). On, the venue runs at "
            "--leverage and the liquidation counts are reported "
            "(report-only: no score term, no gate).",
        )
    )
    leverage: float | None = field(
        metadata=_option(
            "--leverage",
            api="leverage",
            sent="custom",
            stored="custom",
            type=float,
            default=None,
            help=f"Venue leverage for every screening backtest of this run, in every "
            f"mode (a whole number in [1, 125]; default: {DEFAULT_LEVERAGE}). It "
            f"changes results only while liquidation is on.",
        )
    )
    liquidation_leverage: float | None = field(
        metadata=_option(
            "--liquidation-leverage",
            api="liquidation_leverage",
            sent="custom",
            stored="custom",
            type=float,
            default=None,
            help="Deprecated alias for --leverage (given both, they must agree).",
        )
    )
    max_position_pct: float | None = field(
        metadata=_option(
            "--max-position-pct",
            api="max_position_pct",
            sent="custom",
            stored="custom",
            type=float,
            default=None,
            help="Exposure cap for every screening backtest of this run, in equity "
            "fractions (a number in (0, 125]; default: 0.5). Only a non-default "
            "value is recorded in notes.sizing (the API launch also stores it in the "
            "run parameters).",
        )
    )
    risk_per_trade: float | None = field(
        metadata=_option(
            "--risk-per-trade",
            api="risk_per_trade",
            sent="custom",
            stored="custom",
            type=float,
            default=None,
            help="Risk budget per trade for every screening backtest of this run, in "
            "equity fractions (more than 0 and at most 0.5; default: 0.02). Only a "
            "non-default value is recorded in notes.sizing (the API launch also stores "
            "it in the run parameters).",
        )
    )
    max_margin_pct: float | None = field(
        metadata=_option(
            "--max-margin-pct",
            api="max_margin_pct",
            sent="custom",
            stored="custom",
            type=float,
            default=None,
            help="Margin limit for every screening backtest of this run: the margin in "
            "use across open positions plus pending entries may not exceed this "
            "fraction of equity (a number in (0, 1]; absent = OFF). Only a set value "
            "is recorded in notes.sizing (the API launch also stores it in the run "
            "parameters).",
        )
    )
    sizing_mode: str | None = field(
        metadata=_option(
            "--sizing-mode",
            api="sizing_mode",
            sent="custom",
            stored="custom",
            choices=("risk", "atr"),
            default=None,
            help="Stop distance the risk budget divides by: risk (default) = the strategy's "
            "stop-loss distance; atr = ATR(--sizing-atr-period) x --sizing-atr-multiplier on "
            "the strategy timeframe, so positions shrink when volatility rises (the "
            "--max-position-pct cap still applies). atr is recorded in notes.sizing.",
        )
    )
    sizing_atr_period: int | None = field(
        metadata=_option(
            "--sizing-atr-period",
            api="sizing_atr_period",
            sent="custom",
            stored="custom",
            type=int,
            default=None,
            help="ATR period for --sizing-mode atr (a whole number in [2, 10000]; default 14).",
        )
    )
    sizing_atr_multiplier: float | None = field(
        metadata=_option(
            "--sizing-atr-multiplier",
            api="sizing_atr_multiplier",
            sent="custom",
            stored="custom",
            type=float,
            default=None,
            help="ATR multiple used as the sizing stop distance for --sizing-mode atr "
            "(a number in (0, 20]; default 2).",
        )
    )
    bankroll_modes: str | None = field(
        metadata=_option(
            "--bankroll-modes",
            type=str,
            default=None,
            help="Bankroll grid (give all three --bankroll-* flags): comma-separated margin modes, "
            "isolated and/or cross. Discovery then searches every mode x leverage x cushion cell "
            "(at most 12) and each champion records its cell. Excludes --liquidation-mode, "
            "--leverage and --max-margin-pct.",
        )
    )
    bankroll_leverages: str | None = field(
        metadata=_option(
            "--bankroll-leverages",
            type=str,
            default=None,
            help="Bankroll grid: comma-separated leverages, whole numbers from 1 to 125.",
        )
    )
    bankroll_max_margin_pcts: str | None = field(
        metadata=_option(
            "--bankroll-max-margin-pcts",
            type=str,
            default=None,
            help="Bankroll grid: comma-separated margin limits (numbers in (0, 1]).",
        )
    )
    immigrant_fraction: float = field(
        metadata=_option(
            "--immigrant-fraction",
            api="immigrant_fraction",
            type=float,
            default=0.15,
            help="Fraction of population replaced when Shannon entropy drops below "
            "--entropy-threshold. 0 disables random-immigrant injection.",
        )
    )
    entropy_threshold: float = field(
        metadata=_option(
            "--entropy-threshold",
            api="entropy_threshold",
            type=float,
            default=0.4,
            help="Population entropy below this triggers random-immigrant injection.",
        )
    )
    use_crowding: bool = field(
        metadata=_option(
            "--no-crowding",
            api="crowding_enabled",
            action="store_false",
            default=True,
            help="Disable deterministic crowding selection (falls back to classic tournament).",
        )
    )
    given: frozenset[str]

    @classmethod
    def from_args(
        cls, args: argparse.Namespace, given: frozenset[str] = frozenset()
    ) -> DiscoveryRunSpec:
        """Read every spec dest from a parsed namespace."""
        values: dict[str, Any] = {dest: getattr(args, dest) for dest in OPTIONS}
        return cls(**values, given=given)

    @classmethod
    def from_argv(cls, argv: Sequence[str]) -> DiscoveryRunSpec:
        """Parse argv (without ``--run-id``) into a spec.

        The namespace is pre-filled with ``_UNSET`` for every spec dest, so a
        dest is ``given`` exactly when the argv set it; every other dest takes
        the parser default. Bad argv keeps argparse's own SystemExit(2).
        """
        parser = build_parser()
        namespace = argparse.Namespace(**dict.fromkeys(OPTIONS, _UNSET))
        parsed = parser.parse_args(["--run-id", "0", *argv], namespace=namespace)
        given = frozenset(dest for dest in OPTIONS if getattr(parsed, dest) is not _UNSET)
        for dest in OPTIONS:
            if getattr(parsed, dest) is _UNSET:
                setattr(parsed, dest, parser.get_default(dest))
        return cls.from_args(parsed, given)

    @classmethod
    def from_request(
        cls, body: DiscoveryLaunchRequest, *, start_date: str, end_date: str
    ) -> DiscoveryRunSpec:
        """The spec an API launch request runs (the router's adapter).

        Each option's ``sent`` rule decides whether it is ``given``; the ``custom`` ones
        are handled below, and every other dest keeps the parser default.
        ``start_date`` / ``end_date`` are the dates the router resolved (it owns
        the "today" fallback). An empty indicator pool is forwarded as ``""``
        rather than refused here: the router owns that 422.
        """
        parser = build_parser()
        values: dict[str, Any] = {dest: parser.get_default(dest) for dest in OPTIONS}
        given: set[str] = set()

        def _give(dest: str, value: object) -> None:
            values[dest] = value
            given.add(dest)

        for dest, option in OPTIONS.items():
            if option.api is None or option.sent == "custom":
                continue
            value = getattr(body, option.api)
            if option.sent == "always" or value != values[dest]:
                _give(dest, value)
        _give("symbols", ",".join(body.symbols))
        _give("timeframe", body.timeframes[0] if body.timeframes else "4h")
        _give("start_date", start_date)
        _give("end_date", end_date)
        if body.indicator_pool is not None:
            _give("indicator_pool", ",".join(body.indicator_pool))
        if body.eval_windows >= 1:
            _give("eval_windows", body.eval_windows)
        if body.cross_window_months:
            _give("cross_window_months", ",".join(str(m) for m in body.cross_window_months))
            if body.cross_window_min_sharpe_365 is not None:
                _give("cross_window_min_sharpe_365", body.cross_window_min_sharpe_365)
        if body.wfa_oos_step_days > 0:
            _give("wfa_oos_step_days", body.wfa_oos_step_days)
            _give("wfa_min_consistency", body.wfa_min_consistency)
        if body.no_bootstrap_ci:
            _give("require_bootstrap_ci", False)
        settings = body.liquidation_settings()
        # Run-level leverage settings are forwarded only as needed (vibe-quant-6wq6w):
        # the mode when on, and --leverage only when it is not the default, so a
        # default launch keeps its argv identical to today (C6).
        if settings.on:
            _give("liquidation_mode", settings.mode)
        if "leverage" in settings.to_params():
            _give("leverage", settings.leverage)
        # Run-level sizing is forwarded only when it is not the default, so a default
        # launch keeps its argv byte-identical to today (bead vibe-quant-2gyk1.2, S27).
        sizing_params = body.sizing_settings().to_params()
        for dest in _SIZING_DESTS:
            if dest in sizing_params:
                _give(dest, sizing_params[dest])
        # A bankroll grid is forwarded as the three flags, exactly as the request gave it
        # (the CLI re-validates through the same rule).
        if body.bankroll_grid is not None:
            grid = body.bankroll_grid
            _give("bankroll_modes", ",".join(grid.modes))
            _give("bankroll_leverages", ",".join(str(x) for x in grid.leverages))
            _give("bankroll_max_margin_pcts", ",".join(str(x) for x in grid.max_margin_pcts))
        return cls(**values, given=frozenset(given))

    def _carried(self, dest: str, option: RunOption) -> bool:
        """Whether this launch passes the option on: given, and for a bare flag also not the
        default (the historic ``--bnb-discount`` spelling means the default: noise, S2)."""
        if dest not in self.given:
            return False
        return not (option.bare and getattr(self, dest) == option.parser["default"])

    def to_argv(self) -> list[str]:
        """The CLI argv for the ``given`` dests, in canonical order."""
        argv: list[str] = []
        for dest, option in OPTIONS.items():
            if not self._carried(dest, option):
                continue
            flag = option.flag
            if option.bare:
                argv.append(flag)
                continue
            value = str(getattr(self, dest))
            # argparse reads a separate value with a leading "-" ("-1,2", "-1e-05") as an option.
            if dest == "cross_window_months" or value.startswith("-"):
                argv.append(f"{flag}={value}")
            else:
                argv.extend([flag, value])
        return argv

    def to_params(self) -> dict[str, object]:
        """The API launch's stored parameters: each option's ``stored`` rule, then the rest.

        The run-level liquidation and sizing settings store only what is not the default;
        ``seed`` is never stored.
        """
        params: dict[str, object] = {
            option.api: getattr(self, dest)
            for dest, option in OPTIONS.items()
            if option.api is not None
            and option.stored != "custom"
            and (self._carried(dest, option) or "always" in (option.sent, option.stored))
        }
        if "indicator_pool" in self.given:
            params["indicator_pool"] = self.indicator_pool_list() or []
        if "cross_window_months" in self.given:
            params["cross_window_months"] = self.cross_window_month_list()
            params["cross_window_min_sharpe"] = self.resolved_cross_window_min_sharpe()
        if "require_bootstrap_ci" in self.given:
            params["no_bootstrap_ci"] = True
        # The leverage settings the CLI will actually run with (vibe-quant-6wq6w):
        # nothing for a default launch, {"leverage": L} when off at a non-default L,
        # {"liquidation_mode", "leverage"} when on (C6/C8/C9). Promote/replay inherit them.
        params.update(self.liquidation_settings().to_params())
        # Run-level sizing (bead vibe-quant-2gyk1.2): only the keys moved off the default.
        params.update(self.sizing_settings().to_params())
        if "bankroll_modes" in self.given:
            params["bankroll_grid"] = {
                "modes": _csv_items(cast("str", self.bankroll_modes)),
                "leverages": [
                    float(item) for item in _csv_items(cast("str", self.bankroll_leverages))
                ],
                "max_margin_pcts": [
                    float(item) for item in _csv_items(cast("str", self.bankroll_max_margin_pcts))
                ],
            }
        return params

    def plan(self) -> WindowPlan:
        """The windows this run will use.

        Raises:
            DiscoveryConfigError: The window config cannot produce valid windows.
        """
        return plan_windows(
            self.start_date,
            self.end_date,
            train_test_split=self.train_test_split,
            eval_windows=self.eval_windows,
            cross_window_months=parse_cross_window_months(self.cross_window_months or ""),
            wfa_oos_step_days=self.wfa_oos_step_days,
        )

    def to_notes(
        self,
        result: DiscoveryResult,
        *,
        symbols: list[str],
        use_mock: bool,
        seed: int,
        prior_run_ids: list[int],
        prior_legacy: dict[str, int],
        cells: list[BankrollCell] | None,
        power_preflight: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """The persisted run notes for this spec (the CLI's one notes writer).

        Every spec-ownable field is re-derived from this spec, exactly as
        ``to_params`` stores it; the caller passes only what the run produced
        (``result``, the resolved ``symbols``, the effective ``seed``, the prior
        DSR trials tallied by the run and the grid ``cells``). ``symbols`` is the
        RESOLVED list the backtests ran on (``--symbols ""`` falls back to the
        run row), never re-derived from ``self.symbols``.
        """
        from vibe_quant.discovery import record

        notes = record.provenance_notes(
            result,
            use_mock=use_mock,
            eval_windows_count=self.eval_window_count(),
            eval_windows=self.plan().eval_windows,
            symbol_agg=self.symbol_agg,
            split_ratio=self.train_test_split,
            direction=self.direction,
            cross_window_months=self.cross_window_month_list(),
            cross_window_min_sharpe=self.resolved_cross_window_min_sharpe(),
            wfa_oos_step_days=self.wfa_oos_step_days,
            wfa_min_consistency=self.wfa_min_consistency,
            num_seeds=max(1, self.num_seeds),
            seed=seed,
            bootstrap_min_sharpe=self.resolved_bootstrap_min_sharpe(),
            holdout_min_sharpe=self.resolved_holdout_min_sharpe(),
            symbols=symbols,
            fee_schedule=self.fee_schedule(),
            prior_run_ids=prior_run_ids,
            prior_legacy=prior_legacy,
            liquidation=self.liquidation_settings(),
            sizing=self.sizing_settings(),
            indicator_pool=self.indicator_pool_list(),
        )
        if cells is not None:
            # A grid run has no run-level bankroll: every cell is a setup (R51).
            notes["bankroll_grid"] = bankroll_grid_note(cells)
        if power_preflight is not None:
            # Reporting only: no verdict, fitness or gate reads it (vibe-quant-clmmc.1).
            notes["power_preflight"] = power_preflight
        # Always written (R-gpf-1): a reader never needs the launch default; a row without
        # the key ran before the default flipped to ``all`` and read as ``top_k``.
        notes["gate_pool"] = self.gate_pool
        cap = self.stop_cap(symbols)
        if cap is not None:  # only a capped run: an uncapped run's notes stay byte-identical
            notes["stop_loss_cap"] = cap.to_note()
        if self.exit_gene_space == "extended":  # opt-in: a fixed run's notes stay byte-identical
            notes["exit_gene_space"] = self.exit_gene_space
        return notes

    def power_preflight(
        self,
        plan: WindowPlan,
        prior_trials_fn: Callable[[str, str], int | None] | None,
    ) -> dict[str, object]:
        """The launch power preflight (``discovery.power``) for this spec and plan.

        ``prior_trials_fn`` is the one the DSR gate gets, called on the same train
        window; None (a mock run) is the gate's run-only N (prior 0), and a raise
        or a None result is prior_n "unknown". Reporting only, so it never raises: a
        preflight that cannot be computed (a train window under 2 days, an unbounded
        bar) is ``{"status": "unavailable", "reason": ...}``, logged as a warning.
        """
        from vibe_quant.discovery import power

        prior_n: int | None = 0
        if prior_trials_fn is not None:
            try:
                prior_n = prior_trials_fn(plan.train_start, plan.train_end)
            except Exception:
                logger.warning("power preflight: prior trials lookup failed", exc_info=True)
                prior_n = None
        try:
            return power.power_preflight(
                train_start=plan.train_start,
                train_end=plan.train_end,
                holdout_start=plan.holdout_start,
                holdout_end=plan.holdout_end,
                population=self.population_size,
                generations=self.max_generations,
                prior_n=prior_n,
                require_dsr=self.require_dsr,
            )
        except Exception as exc:
            logger.warning("Power preflight unavailable: %s", exc)
            return {"status": power.UNAVAILABLE, "reason": str(exc)}

    def to_config(
        self,
        plan: WindowPlan,
        *,
        symbols: list[str],
        prior_trials_fn: Callable[[str, str], int | None] | None,
    ) -> DiscoveryConfig:
        """The ``DiscoveryConfig`` this run executes with.

        ``symbols`` is the RESOLVED list the caller runs the backtests on (the
        CLI falls back to the run row's symbols when ``--symbols ""``). Every option with
        a same-named config field is passed on as it is, unless it is resolved below.
        """
        from vibe_quant.discovery.pipeline import DiscoveryConfig

        cap = self.stop_cap(symbols)
        config_fields = {f.name for f in fields(DiscoveryConfig)}
        same_named: dict[str, Any] = {
            dest: getattr(self, dest) for dest in OPTIONS if dest in config_fields
        }
        resolved: dict[str, Any] = {
            "prior_trials_fn": prior_trials_fn,
            "max_workers": self.worker_count(),
            "symbols": symbols,
            "start_date": plan.train_start,
            "end_date": plan.train_end,
            "indicator_pool": self.indicator_pool_list(),
            "eval_windows": self.eval_window_count(),
            "holdout_start_date": plan.holdout_start or "",
            "holdout_end_date": plan.holdout_end or "",
            "cross_window_months": self.cross_window_month_list(),
            "cross_window_min_sharpe": self.resolved_cross_window_min_sharpe(),
            "holdout_min_sharpe": self.resolved_holdout_min_sharpe(),
            "bootstrap_min_sharpe": self.resolved_bootstrap_min_sharpe(),
            "null_gate": False,  # the CLI run turns it on together with its seed
            "stop_loss_max": None if cap is None else cap.max_pct,
        }
        return DiscoveryConfig(**(same_named | resolved))

    def stop_cap(self, symbols: Sequence[str]) -> StopCap | None:
        """The run's stop cap on the RESOLVED ``symbols`` (None = the range is unchanged).

        Raises:
            StopCapLaunchError: A leverage whose cap is at or below the smallest stop, or a
                symbol without a tier table.
            BankrollGridError: A partial grid (see :meth:`is_grid`).
        """
        from vibe_quant.discovery.stop_cap import run_stop_cap

        return run_stop_cap(
            symbols,
            self.liquidation_settings(),
            grid=self.is_grid(),
            port=self.port is not None,
        )

    def symbol_list(self) -> list[str]:
        """``--symbols`` split and stripped (empty when the flag is empty)."""
        return [item.strip() for item in self.symbols.split(",") if item.strip()]

    def indicator_pool_list(self) -> list[str] | None:
        """``--indicator-pool`` split and stripped; ``None`` when not given."""
        if not self.indicator_pool:
            return None
        return [item.strip() for item in self.indicator_pool.split(",") if item.strip()]

    def worker_count(self) -> int | None:
        """``--max-workers``: a negative value means sequential (``None``)."""
        return self.max_workers if self.max_workers >= 0 else None

    def eval_window_count(self) -> int:
        """The effective multi-window count (at least 1)."""
        return max(1, self.eval_windows)

    def cross_window_month_list(self) -> list[int]:
        """``--cross-window-months`` parsed into month offsets."""
        return parse_cross_window_months(self.cross_window_months or "")

    def resolved_bootstrap_min_sharpe(self) -> float:
        """``--bootstrap-min-sharpe``, or the timeframe-aware floor when not given."""
        if self.bootstrap_min_sharpe is None:
            return _default_bootstrap_min_sharpe(self.timeframe)
        return self.bootstrap_min_sharpe

    def resolved_cross_window_min_sharpe(self) -> float:
        """The stored (252-day) cross-window limit: 0.5 when not typed, else the typed 365-day value converted."""
        if self.cross_window_min_sharpe_365 is None:
            return _DEFAULT_CROSS_WINDOW_MIN_SHARPE
        return sharpe_from_display(self.cross_window_min_sharpe_365)

    def resolved_holdout_min_sharpe(self) -> float:
        """The stored (252-day) holdout limit: 0.0 when not typed, else the typed 365-day value converted."""
        if self.holdout_min_sharpe_365 is None:
            return _DEFAULT_HOLDOUT_MIN_SHARPE
        return sharpe_from_display(self.holdout_min_sharpe_365)

    def fee_schedule(self) -> FeeSchedule:
        """The venue fee schedule every screening backtest of this run uses."""
        return FeeSchedule(tier=self.fee_tier, bnb_discount=self.bnb_discount)

    def liquidation_settings(self) -> LiquidationSettings:
        """The run-level liquidation settings (``--leverage`` vs its deprecated alias).

        Raises:
            LiquidationConfigError: The mode/leverage pair is invalid.
        """
        resolved = resolve_leverage(
            MISSING if self.leverage is None else self.leverage,
            MISSING if self.liquidation_leverage is None else self.liquidation_leverage,
        )
        if resolved is MISSING:
            resolved = DEFAULT_LEVERAGE
        return LiquidationSettings(
            mode=cast("LiquidationMode", self.liquidation_mode),
            leverage=cast("float", resolved),
        )

    def sizing_settings(self) -> SizingSettings:
        """The run-level exposure cap / risk / margin limit / sizing mode (only given keys)."""
        return SizingSettings.from_params(
            {
                key: value
                for key, value in ((dest, getattr(self, dest)) for dest in _SIZING_DESTS)
                if value is not None
            }
        )

    def launch_settings(self, entry_order: str) -> LaunchSettings:
        """The one :class:`LaunchSettings` a non-grid run's engines are built from.

        The run's fee schedule, liquidation and sizing plus the caller's entry
        order (the run row's parameter); ``starting_balance`` stays the default
        because discovery always runs at 1000. A grid run must never call this:
        it has no run-level leverage, so ``__post_init__`` would check the cap
        against the default 10x that the grid path skips (R15b).
        """
        return LaunchSettings(
            fee_schedule=self.fee_schedule(),
            liquidation=self.liquidation_settings(),
            sizing=self.sizing_settings(),
            entry_order=entry_order,
        )

    def is_grid(self) -> bool:
        """Whether any ``--bankroll-*`` flag was passed (all three are then required).

        Raises:
            BankrollGridError: A partial grid, or a grid mixed with the run-level
                liquidation/leverage/margin flags.
        """
        flags = (self.bankroll_modes, self.bankroll_leverages, self.bankroll_max_margin_pcts)
        if all(f is None for f in flags):
            return False
        if any(f is None for f in flags):
            msg = (
                "give all three of --bankroll-modes, --bankroll-leverages and "
                "--bankroll-max-margin-pcts together"
            )
            raise BankrollGridError(msg)
        reject_run_level_with_grid(
            liquidation_mode=self.liquidation_mode,
            leverage=self.leverage,
            liquidation_leverage=self.liquidation_leverage,
            max_margin_pct=self.max_margin_pct,
        )
        return True

    def bankroll_cells(self, sizing: SizingSettings) -> list[BankrollCell]:
        """The cells of ``--bankroll-*`` (validated against the run's exposure cap)."""

        def _items(text: str) -> list[str]:
            return [item.strip() for item in text.split(",") if item.strip()]

        def _numbers(name: str, text: str) -> list[object]:
            out: list[object] = []
            for item in _items(text):
                try:
                    out.append(float(item))
                except ValueError as exc:
                    msg = f"{name} must be comma-separated numbers, got {item!r}"
                    raise BankrollGridError(msg) from exc
            return out

        return build_cells(
            _items(cast("str", self.bankroll_modes)),
            _numbers("--bankroll-leverages", cast("str", self.bankroll_leverages)),
            _numbers("--bankroll-max-margin-pcts", cast("str", self.bankroll_max_margin_pcts)),
            sizing,
        )


#: Every option by its spec field name, in declaration (``--help`` and argv) order.
OPTIONS: dict[str, RunOption] = {
    f.name: f.metadata["option"] for f in fields(DiscoveryRunSpec) if "option" in f.metadata
}


class SymbolAggLaunchError(ValueError):
    """A ``--symbol-agg`` launch the run cannot score (CLI exit 2, API 422)."""


def symbol_agg_launch_problems(
    symbols: Sequence[str], symbol_agg: str, evaluator: str, *, mock: bool = False
) -> list[str]:
    """Why a ``--symbol-agg pooled`` launch is refused (empty = it may run).

    Shared by the CLI run (``run.py``, exit 2) and the launch API + preflight (422), checked
    before any pipeline or run row exists. ``mock``: CLI ``--mock`` only (the API never mocks).
    """
    if symbol_agg != "pooled":
        return []
    problems: list[str] = []
    if len(symbols) < 2:
        problems.append("symbol_agg=pooled needs at least 2 symbols")
    if evaluator != "nt":
        problems.append("symbol_agg=pooled needs --evaluator nt")
    if mock:
        problems.append(
            "symbol_agg=pooled cannot run with --mock (the mock has no per-coin accounts)"
        )
    return problems


class ExitGeneLaunchError(ValueError):
    """An ``--exit-genes extended`` launch the run cannot score honestly (CLI exit 2, API 422)."""


def exit_gene_launch_problems(
    exit_gene_space: str, *, sizing_mode: str, leverage: float, liquidation_on: bool, grid: bool
) -> list[str]:
    """Why an ``--exit-genes extended`` launch is refused (empty = it may run).

    Shared by the CLI run (``run.py``, exit 2) and the launch API + preflight (422), checked
    before any pipeline or run row exists. User rulings 2026-11-23: the stop must not pick
    the position size, so only ATR sizing (its size reads its own ATR, never the exit
    genes); and with liquidation off only 1x, because above it a position is liquidated
    before a 50% safety stop (isolated 2x: -49.8% long) and the backtest would book a stop
    that was a liquidation. A grid runs a liquidation mode in every cell. Texts in a fixed
    order, sizing first.
    """
    if exit_gene_space != "extended":
        return []
    problems: list[str] = []
    if sizing_mode != "atr":
        problems.append(
            "--exit-genes extended lets the stop pick the position size (risk sizing divides "
            "the risk budget by the stop distance: a 50% safety stop sizes below the BTC "
            "minimum and trades nothing). Use --sizing-mode atr"
        )
    if not grid and not liquidation_on and leverage > 1:
        problems.append(
            "--exit-genes extended draws a 50% safety stop and ATR stops of any width; at "
            f"leverage {leverage:g} with liquidation off a position is liquidated before such "
            "a stop (isolated 2x: about 49.8%). Turn liquidation on (--liquidation-mode "
            "isolated or cross) or use --leverage 1."
        )
    return problems


class FitnessLaunchError(ValueError):
    """A ``--fitness v2`` launch the run cannot score honestly (CLI exit 2, API 422)."""


def fitness_launch_problems(
    fitness: str, *, evaluator: str, null_gate: bool, port: str | None, mock: bool
) -> list[str]:
    """Why a ``--fitness v2`` launch is refused (empty = it may run).

    Shared by the CLI run (``run.py``, exit 2) and the launch API + preflight (422), checked
    before any pipeline or run row exists. Two of the run's later stages compare EVERY fitness
    field of a genome under two evaluators and refuse to run under v2: the fast-tier NT confirm
    (``gate_chain`` ``_confirm_key``) and the timing-null re-run. ``--port`` is refused because
    the plateau step steps chromosome genes and ParamOps raises a bare ValueError in the
    pipeline (never a launch outcome). ``--mock`` has no MTM series to score. Texts in a fixed
    order: evaluator, null-gate, port, mock.
    """
    if fitness != "v2":
        return []
    problems: list[str] = []
    if evaluator != "nt":
        problems.append(
            "--fitness v2 needs --evaluator nt (the fast-tier confirm compares every fitness field)"
        )
    if null_gate:
        problems.append(
            "--fitness v2 cannot run with --null-gate (the timing-null re-run compares every "
            "fitness field)"
        )
    if port is not None:
        problems.append(
            "--fitness v2 does not support --port yet (plateau steps are defined for chromosome "
            "genes only)"
        )
    if mock:
        problems.append("--fitness v2 cannot run with --mock (the mock has no MTM series)")
    return problems


def check_launch_leverage(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse a launch at a leverage above a symbol's Binance maximum (L5/L6).

    Runs right after parsing: ``--symbols`` against the resolved ``--leverage``
    (10 by default) and against every ``--bankroll-leverages`` value. The first
    refusal ends the launch through ``parser.error`` (usage + exit code 2) before
    any run row is read.

    A leverage the run-level settings already refuse - disagreeing aliases, or a
    value outside [1, 125] - is left to them (a failed run, exit 1), so this check
    only adds the venue cap.
    """
    symbols = [item.strip() for item in args.symbols.split(",") if item.strip()]
    try:
        resolved = resolve_leverage(
            MISSING if args.leverage is None else args.leverage,
            MISSING if args.liquidation_leverage is None else args.liquidation_leverage,
        )
    except LiquidationConfigError:
        return
    if resolved is MISSING:
        resolved = DEFAULT_LEVERAGE
    leverages: list[object] = [resolved]
    for token in (args.bankroll_leverages or "").split(","):
        try:
            leverages.append(float(token))
        except ValueError:
            # A malformed token is the grid's own parse error (BankrollGridError -> exit 2).
            continue
    try:
        for leverage in leverages:
            try:
                checked = LiquidationSettings(leverage=cast("float", leverage)).leverage
            except LiquidationConfigError:
                continue
            check_leverage(symbols, checked)
    except SymbolLeverageError as exc:
        parser.error(str(exc))


def check_launch_port(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse an unusable ``--port`` launch through ``parser.error`` (usage + exit code 2).

    Runs right after parsing, before any state is opened, so a refused launch writes
    nothing. Refused: a flag that shapes the legacy chromosome or the engine tier a port
    run does not use, a port that fails to load, no free param, and a run timeframe the
    port does not allow (``backtest_fn`` overwrites the rendered timeframe, so this check
    is the only guard).
    """
    path = getattr(args, "port", None)
    if path is None:
        return
    excluded = (
        ("--indicator-pool", args.indicator_pool is not None),
        ("--direction", args.direction is not None),
        ("--mock", bool(getattr(args, "mock", False))),
        ("--evaluator fast", args.evaluator == "fast"),
        ("--exit-genes extended", args.exit_gene_space == "extended"),
        ("--num-seeds > 1", args.num_seeds > 1),
        (
            "the --bankroll-* grid",
            any(
                flag is not None
                for flag in (
                    args.bankroll_modes,
                    args.bankroll_leverages,
                    args.bankroll_max_margin_pcts,
                )
            ),
        ),
    )
    for flag, given in excluded:
        if given:
            parser.error(f"--port excludes {flag}")
    from vibe_quant.discovery.param_genome import ParamOps
    from vibe_quant.discovery.port import PortError, load_port

    try:
        port = load_port(path)
        ParamOps(port)  # no free param: nothing to evolve
        check_port_timeframes_fixed(port)
        port.render(port.defaults(), timeframe=args.timeframe)
    except PortError as exc:
        parser.error(str(exc))


def check_port_timeframes_fixed(port: Port) -> None:
    """Raise ``PortError`` when a placeholder sits in a timeframe-valued field of the port's DSL.

    The set of timeframes a run loads sizes the bar-window checks and the fill-tick set the
    parent resolves ONCE for every genome, so it must not vary with the params. Timeframe-valued
    fields: the DSL ``timeframe``, ``additional_timeframes`` and each indicator's ``timeframe``.
    """
    from vibe_quant.discovery.port import PortError

    tree = port.dsl_tree
    fields: list[object] = [tree.get("timeframe"), tree.get("additional_timeframes")]
    indicators = tree.get("indicators")
    if isinstance(indicators, Mapping):
        fields.extend(
            spec.get("timeframe") for spec in indicators.values() if isinstance(spec, Mapping)
        )
    if any(_has_placeholder(value) for value in fields):
        raise PortError("port parameters may not change timeframes")


def _has_placeholder(node: object) -> bool:
    if isinstance(node, str):
        return "{{" in node
    if isinstance(node, (list, tuple)):
        return any(_has_placeholder(item) for item in node)
    if isinstance(node, Mapping):
        return any(_has_placeholder(item) for item in node.values())
    return False

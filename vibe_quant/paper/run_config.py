"""What a paper run trades: the strategy, its parameters and the validated run behind them.

Reads the strategy and its validation run from the state DB, refuses whatever paper has not
been approved for, and compares the resolved settings with the validated ones. Nothing here
touches the venue, the guard or an order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from vibe_quant.dsl.parser import validate_strategy_dict
from vibe_quant.fees import FeeSchedule
from vibe_quant.liquidation_settings import LiquidationConfigError, LiquidationSettings
from vibe_quant.margin_limit import DEFAULT_PAPER_MAX_MARGIN_PCT
from vibe_quant.paper.config import (
    DEFAULT_MARGIN_TYPE,
    DEFAULT_VALIDATION_LEVERAGE,
    ConfigurationError,
    PaperTradingConfig,
    check_paper_exposure,
    effective_max_margin_pct,
    effective_max_position_pct,
)
from vibe_quant.sizing_settings import DEFAULT_MAX_POSITION_PCT

if TYPE_CHECKING:
    from decimal import Decimal
    from types import ModuleType

    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.dsl.schema import StrategyDSL

#: Moved out of the node: keep its logger name, so an operator's log filter stays valid.
logger = logging.getLogger("vibe_quant.paper.node")

# Backtest-only simulation knobs that must never reach a live strategy.
_BACKTEST_ONLY_PARAMS = frozenset(
    {
        "execution_delay_probability",
        "execution_delay_seed",
        "command_release",
        "command_release_bar_type",
        # Paper enforces the margin limit in the guard, on the venue-VERIFIED leverage; a
        # strategy config must not carry the backtest's rule (the template would default
        # margin_leverage to 10).
        "max_margin_pct",
        "margin_leverage",
    }
)

#: Paper refuses a validation run sized with ``sizing_mode="atr"`` until the user approves
#: it after the risk review (vibe-quant-hrhok). Flip it only on that approval.
ATR_SIZING_APPROVED: Final = False

#: Paper refuses ``position_mode: reverse`` until the user approves it after a risk
#: review. Flip only on the user's approval after a risk review.
REVERSE_APPROVED: Final = False

#: Paper refuses ``signal_level`` stops/targets until the user approves them after a
#: risk review. Flip only on the user's approval after a risk review.
SIGNAL_LEVEL_APPROVED: Final = False


@dataclass
class ResolvedRunConfig:
    """What the node actually trades, plus the validated reference it came from."""

    symbols: list[str]
    strategy_params: dict[str, object]
    leverage: int
    margin_type: str
    validated: dict[str, object] | None = None
    diff: list[dict[str, object]] = field(default_factory=list)
    #: The guard's margin cushion (fraction of equity) and the per-symbol cap it is judged by.
    max_margin_pct: Decimal = DEFAULT_PAPER_MAX_MARGIN_PCT
    max_position_pct: float = DEFAULT_MAX_POSITION_PCT


def reject_context_indicators(dsl: StrategyDSL) -> None:
    """Refuse strategies using ``needs_context`` indicators (FUNDING, ...).

    Their aux data comes from the historical archive; there is no live feed.
    """
    from vibe_quant.dsl.indicators import indicator_registry

    bad = sorted(
        {
            cfg.type
            for cfg in dsl.indicators.values()
            if (spec := indicator_registry.get(cfg.type)) is not None and spec.needs_context
        }
    )
    if bad:
        raise ConfigurationError(
            f"Paper trading does not support context indicators ({', '.join(bad)}): "
            "they read archived data with no live feed"
        )


def validated_run_strategy_params(
    run: dict[str, Any], config_fields: tuple[str, ...] | None = None
) -> dict[str, object]:
    """Strategy overrides exactly as ``ValidationRunner`` builds them for this run.

    With ``config_fields`` (the compiled config's ``__struct_fields__``) the stored keys are
    resolved onto those fields by validation's own resolver, so ``stop_loss.percent`` reaches
    ``stop_loss_percent`` here exactly as it did in the validation run, and a key validation
    would refuse raises ``ValidationRunnerError`` instead of being dropped. The run's sizing
    keys are kept under their stored names (paper inherits them, validation merges them from
    the parsed launch) and so do the backtest-only keys (paper's own filter drops them); the
    other run-level keys are validation's own and are left out.
    Without ``config_fields`` the raw stored keys are returned.
    """
    from vibe_quant.sizing_settings import SIZING_FIELDS
    from vibe_quant.validation.runner import ValidationRunner, _resolve_config_params

    # _build_strategy_params only reads run_config; reuse it so paper can never
    # drift from what validation applied. (No ValidationRunner state needed.)
    runner = ValidationRunner.__new__(ValidationRunner)
    raw = runner._build_strategy_params(run)
    if config_fields is None:
        return raw
    # The runner-owned and backtest-only keys are not strategy overrides: they never reach
    # the resolver (it refuses the runner-owned fields) and paper filters them out below,
    # but they stay in the result so the "not applied" log names them.
    kept = {k: v for k, v in raw.items() if k in SIZING_FIELDS or k in _BACKTEST_ONLY_PARAMS}
    resolved = _resolve_config_params(
        {k: v for k, v in raw.items() if k not in _BACKTEST_ONLY_PARAMS}, config_fields
    )
    resolved.update(kept)
    return resolved


def validated_run_liquidation(run: dict[str, Any]) -> LiquidationSettings:
    """The stored ``liquidation_mode`` + ``leverage`` of a validation run.

    One shared rule for reading a run's settings
    (:meth:`LiquidationSettings.from_params`): a missing key is the default, and
    an explicit ``None`` / garbage value is rejected instead of silently
    defaulted. ``ValidationRunner._create_venue_config`` uses ``leverage``.

    Raises:
        ConfigurationError: If the run's stored liquidation settings are invalid.
    """
    params = run.get("parameters")
    try:
        return LiquidationSettings.from_params(params if isinstance(params, dict) else {})
    except LiquidationConfigError as exc:
        raise ConfigurationError(
            f"Validation run {run.get('id')} has invalid liquidation settings: {exc}"
        ) from exc


def validated_leverage_override(value: object) -> int:
    """An explicit ``leverage`` override (config-file / :class:`PaperTradingConfig`).

    The same shared whole-number-in-``[1, 125]`` rule as the stored settings, so
    ``int()`` truncation (``2.5`` -> ``2``) and ``bool`` (``True`` -> ``1``) can
    never reach the venue.

    Raises:
        ConfigurationError: If ``value`` is not a whole number in ``[1, 125]``.
    """
    try:
        settings = LiquidationSettings.from_params({"leverage": value})
    except LiquidationConfigError as exc:
        raise ConfigurationError(str(exc)) from exc
    return int(settings.leverage)


def load_strategy(config: PaperTradingConfig, state_manager: StateManager) -> StrategyDSL:
    """Load and validate strategy from database.

    Raises:
        ConfigurationError: If strategy not found or invalid.
    """
    strategy_id = config.strategy_id
    if strategy_id is None:
        raise ConfigurationError("strategy_id is required")

    strategy_data = state_manager.get_strategy(strategy_id)
    if strategy_data is None:
        raise ConfigurationError(f"Strategy {strategy_id} not found")

    dsl_config = strategy_data["dsl_config"]

    try:
        dsl = validate_strategy_dict(dsl_config)
    except Exception as e:
        raise ConfigurationError(f"Invalid strategy DSL: {e}") from e

    reject_context_indicators(dsl)
    if dsl.max_bars_in_trade is not None:
        raise ConfigurationError(
            "Paper trading does not support max_bars_in_trade: "
            "the bar count is not restored after a restart"
        )
    if dsl.position_mode == "reverse" and not REVERSE_APPROVED:
        raise ConfigurationError(
            "Paper trading does not support position_mode='reverse' until its risk review"
        )
    if not SIGNAL_LEVEL_APPROVED:
        for field in (
            "stop_loss_long",
            "stop_loss_short",
            "take_profit_long",
            "take_profit_short",
        ):
            cfg = getattr(dsl, field)
            if cfg is not None and cfg.type == "signal_level":
                raise ConfigurationError(
                    "Paper trading does not support signal_level stops/targets "
                    "until their risk review"
                )
    return dsl


def class_names(dsl: StrategyDSL) -> tuple[str, str]:
    class_name = "".join(word.capitalize() for word in dsl.name.split("_"))
    return f"{class_name}Strategy", f"{class_name}Config"


def resolve_run_config(
    config: PaperTradingConfig, state_manager: StateManager, module: ModuleType, dsl: StrategyDSL
) -> ResolvedRunConfig:
    """Derive symbols/params/leverage; compare against the validated run.

    Raises:
        ConfigurationError: If the validation run is missing/incompatible.
    """
    from nautilus_trader.trading.config import StrategyConfig

    cfg = config
    _, config_cls_name = class_names(dsl)
    config_cls = getattr(module, config_cls_name, None)
    # Only fields the generated config declares itself; NT base fields
    # (strategy_id, order_id_tag, manage_stop, ...) are node-controlled.
    base_fields = set(StrategyConfig.__struct_fields__)
    fields: tuple[str, ...] = tuple(
        f for f in getattr(config_cls, "__struct_fields__", ()) if f not in base_fields
    )

    validated: dict[str, object] | None = None
    run_parameters: object = None
    base_params: dict[str, object] = {}
    symbols = list(cfg.symbols)
    leverage_f = float(DEFAULT_VALIDATION_LEVERAGE)
    # The margin type is derived from the validated run's liquidation mode
    # (R39) and only falls back to CROSSED when there is nothing to derive it
    # from (no validation run at all).
    derived_margin_type = DEFAULT_MARGIN_TYPE

    if cfg.validation_run_id is not None:
        run = state_manager.get_backtest_run(cfg.validation_run_id)
        if run is None:
            raise ConfigurationError(f"Validation run {cfg.validation_run_id} not found")
        if run.get("run_mode") != "validation":
            raise ConfigurationError(
                f"Run {cfg.validation_run_id} is a {run.get('run_mode')!r} run, "
                "not a validation run"
            )
        if run.get("status") != "completed":
            raise ConfigurationError(
                f"Validation run {cfg.validation_run_id} is {run.get('status')!r}, not completed"
            )
        if run.get("strategy_id") != cfg.strategy_id:
            raise ConfigurationError(
                f"Validation run {cfg.validation_run_id} is for strategy "
                f"{run.get('strategy_id')}, not {cfg.strategy_id}"
            )
        run_symbols = [str(s) for s in run.get("symbols") or []]
        if not symbols:
            symbols = run_symbols
        from vibe_quant.validation.runner import ValidationRunnerError

        try:
            raw = validated_run_strategy_params(
                run, tuple(getattr(config_cls, "__struct_fields__", ()))
            )
        except ValidationRunnerError as exc:
            raise ConfigurationError(
                f"Validation run {cfg.validation_run_id} has parameters the strategy "
                f"config cannot take: {exc}"
            ) from exc
        # Post-only maker entries are validation-only for now: paper has had
        # no risk review for them, so never drop the param silently below.
        entry_order = raw.get("entry_order", "market")
        if entry_order != "market":
            raise ConfigurationError(
                f"Validation run {cfg.validation_run_id} used "
                f"entry_order={entry_order!r}; paper trading supports only "
                "'market' entries (post-only maker entries need a risk review)"
            )
        # ATR sizing (vibe-quant-9sost) is backtest-only until a risk-officer review
        # and the user's approval: paper must never size differently than reviewed.
        sizing_mode = raw.get("sizing_mode", "risk")
        if sizing_mode != "risk" and not ATR_SIZING_APPROVED:
            raise ConfigurationError(
                f"Validation run {cfg.validation_run_id} used "
                f"sizing_mode={sizing_mode!r}; paper trading supports only 'risk' "
                "sizing (ATR sizing needs a risk review and approval first)"
            )
        # The fee schedule is venue-level: paper trades a real Binance
        # account whose commission comes from the exchange, so the
        # validated schedule is reported (never applied to the node or
        # forwarded to the strategy). An invalid schedule fails closed,
        # exactly like validation does.
        raw_params = run.get("parameters")
        run_parameters = raw_params
        run_params: dict[str, object] = raw_params if isinstance(raw_params, dict) else {}
        try:
            fee_schedule = FeeSchedule.from_params(run_params)
        except ValueError as exc:
            raise ConfigurationError(
                f"Validation run {cfg.validation_run_id} has invalid fee schedule parameters: {exc}"
            ) from exc
        base_params = {
            k: v for k, v in raw.items() if k in fields and k not in _BACKTEST_ONLY_PARAMS
        }
        # Fee keys never reach the strategy config; name them explicitly so a
        # non-default schedule is not silently dropped from the log either.
        venue_fields = [k for k in ("fee_tier", "bnb_discount") if k in run_params]
        dropped = sorted((set(raw) - set(base_params)) | set(venue_fields))
        if dropped:
            logger.info(
                "validation run %d params not applied to the live strategy "
                "(venue-level or backtest-only): %s",
                cfg.validation_run_id,
                dropped,
            )
        liquidation = validated_run_liquidation(run)
        leverage_f = liquidation.leverage
        # R39: an isolated validation is the one mode that maps to ISOLATED;
        # cross and off both trade NT's backtest MARGIN account (cross).
        derived_margin_type = "ISOLATED" if liquidation.mode == "isolated" else DEFAULT_MARGIN_TYPE
        validated = {
            "validation_run_id": cfg.validation_run_id,
            "symbols": run_symbols,
            "strategy_params": dict(base_params),
            "leverage": leverage_f,
            "margin_type": derived_margin_type,
            # R43: whether validation simulated liquidation at all decides
            # whether paper's exchange liquidation is comparable to it.
            "liquidation": liquidation.mode,
            "fee_schedule": fee_schedule.to_notes(),
        }

    if not symbols:
        raise ConfigurationError("No symbols to trade")

    params = dict(base_params)
    if cfg.sizing.risk_per_trade is not None:
        params["risk_per_trade"] = float(cfg.sizing.risk_per_trade)
    if cfg.sizing.max_position_pct is not None:
        params["max_position_pct"] = float(cfg.sizing.max_position_pct)
    unknown = sorted(k for k in params if fields and k not in fields)
    if unknown:
        raise ConfigurationError(f"Strategy config has no fields {unknown}")

    if cfg.leverage is not None:
        leverage_f = float(validated_leverage_override(cfg.leverage))
    leverage = int(leverage_f)
    if leverage > cfg.sizing.max_leverage:
        raise ConfigurationError(
            f"leverage {leverage} exceeds max_leverage {cfg.sizing.max_leverage}"
        )

    # D-S5: the same shared rule the API runs before it writes any run row.
    # Right after the max_leverage check so that error keeps precedence, and
    # before ResolvedRunConfig, so no strategy / checkpoint / TradingNode is
    # built for a run whose cap its leverage cannot cover.
    check_paper_exposure(
        validation_run_id=cfg.validation_run_id,
        run_parameters=run_parameters,
        max_position_pct_override=cfg.sizing.max_position_pct,
        leverage_override=cfg.leverage,
    )

    max_margin_pct = effective_max_margin_pct(
        run_parameters, cfg.sizing.max_margin_pct, validation_run_id=cfg.validation_run_id
    )
    resolved = ResolvedRunConfig(
        max_margin_pct=max_margin_pct,
        max_position_pct=effective_max_position_pct(run_parameters, cfg.sizing.max_position_pct),
        symbols=symbols,
        strategy_params=params,
        leverage=leverage,
        # An explicit config-file margin type overrides the derived one (R40);
        # None means "use the validated run's, or CROSSED without one" (R39).
        margin_type=cfg.margin_type if cfg.margin_type is not None else derived_margin_type,
        validated=validated,
    )
    if validated is not None:
        resolved.diff = _config_diff(validated, resolved)
    return resolved


def _config_diff(
    validated: dict[str, object], resolved: ResolvedRunConfig
) -> list[dict[str, object]]:
    diff: list[dict[str, object]] = []
    v_params = validated.get("strategy_params")
    v_params = v_params if isinstance(v_params, dict) else {}
    for key in sorted(set(v_params) | set(resolved.strategy_params)):
        v, p = v_params.get(key), resolved.strategy_params.get(key)
        if v != p:
            diff.append({"field": f"strategy_params.{key}", "validated": v, "paper": p})
    v_lev = validated.get("leverage")
    if v_lev != float(resolved.leverage):
        diff.append({"field": "leverage", "validated": v_lev, "paper": resolved.leverage})
    if validated.get("margin_type") != resolved.margin_type:
        diff.append(
            {
                "field": "margin_type",
                "validated": validated.get("margin_type"),
                "paper": resolved.margin_type,
            }
        )
    if validated.get("symbols") != resolved.symbols:
        diff.append(
            {
                "field": "symbols",
                "validated": validated.get("symbols"),
                "paper": resolved.symbols,
            }
        )
    # R43: validation that ran with liquidation off never exercised the
    # liquidation the venue will apply, so paper cannot claim parity - name it
    # (after symbols, before fee_schedule) instead of a silent exact match.
    if validated.get("liquidation") == "off":
        diff.append(
            {
                "field": "liquidation",
                "validated": "off",
                "paper": f"exchange liquidation ({resolved.margin_type})",
                "note": (
                    "validation did not simulate liquidation; paper liquidation "
                    "parity is unverified"
                ),
            }
        )
    # Paper's Binance account charges the exchange's own commission, which is
    # the default schedule (VIP0, fees paid in BNB: the user's account setting,
    # bd vibe-quant-ugazp). Any other validated schedule cannot be reproduced:
    # surface it so such a run never claims an exact match without fee evidence.
    fee = validated.get("fee_schedule")
    if isinstance(fee, dict) and FeeSchedule.from_params(fee) != FeeSchedule():
        diff.append(
            {
                "field": "fee_schedule",
                "validated": fee,
                "paper": "exchange commission (Binance live fee model)",
                "note": (
                    "live fees come from the exchange; the BNB/fee-tier assumption is unverified"
                ),
            }
        )
    return diff


__all__ = [
    "ATR_SIZING_APPROVED",
    "REVERSE_APPROVED",
    "SIGNAL_LEVEL_APPROVED",
    "ResolvedRunConfig",
    "class_names",
    "load_strategy",
    "reject_context_indicators",
    "resolve_run_config",
    "validated_leverage_override",
    "validated_run_liquidation",
    "validated_run_strategy_params",
]

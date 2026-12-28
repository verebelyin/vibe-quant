"""Default-value parity across the three discovery launch paths.

A discovery run can be launched from the dataclass (research scripts), the CLI
(a job subprocess) or the API (the dashboard). A knob whose default differs
between the paths silently changes what a "default" run does depending on how
it was started, so every shared knob is pinned here: equal by default, or an
explicit, reasoned entry in ``INTENTIONAL``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import MISSING

from tests.unit.test_discovery_run_spec import spec_from_argv
from vibe_quant.api.schemas.discovery import DiscoveryLaunchRequest
from vibe_quant.discovery.pipeline import DiscoveryConfig
from vibe_quant.discovery.run_spec import OPTIONS, build_parser

_CONFIG_FIELDS = {f.name for f in dataclasses.fields(DiscoveryConfig)}

#: Options the pipeline config does not take. ``to_config`` passes the others on by name, so
#: an option whose config field is missing or misnamed is dropped silently unless listed here.
NOT_IN_CONFIG = {
    "port", "num_seeds", "seed", "seed_from_run", "evaluator", "bnb_discount", "fee_tier",
    "liquidation_mode", "leverage", "liquidation_leverage", "max_position_pct",
    "risk_per_trade", "max_margin_pct", "sizing_mode", "sizing_atr_period",
    "sizing_atr_multiplier", "bankroll_modes", "bankroll_leverages", "bankroll_max_margin_pcts",
}  # fmt: skip

#: (config field, CLI dest, API field). ``None`` = that path has no such knob. The typed
#: 365-day limits are converted into the config field without the suffix.
SHARED: list[tuple[str | None, str, str | None]] = [
    (name if (name := dest.removesuffix("_365")) in _CONFIG_FIELDS else None, dest, option.api)
    for dest, option in OPTIONS.items()
]

#: option -> ((config, CLI, API), why the defaults must differ).
_BUILDER_BUDGET = (
    "internal builder default kept 20x15 so seeded goldens/tests do not move; user-facing "
    "CLI/API default = launch form 4h budget 50x20 (clmmc.1)"
)
_TYPED_365 = "None = stored default; typed values are 365-day"
INTENTIONAL: dict[str, tuple[tuple[object, object, object], str]] = {
    "population_size": ((20, 50, 50), _BUILDER_BUDGET),
    "max_generations": ((15, 20, 20), _BUILDER_BUDGET),
    "max_workers": ((0, 0, 4), "API caps one run at 4 processes, rejects 0 (a9905cde)"),
    "symbols": (([], ["BTCUSDT"], ["BTCUSDT"]), "config takes the caller's symbols"),
    "start_date": (
        ("", "2024-01-01", None),
        "API None = today - 365 d (router); CLI pins a range; config gets the train slice",
    ),
    "end_date": (("", "2026-02-24", None), "API None = today"),
    "train_test_split": ((0.0, 0.8, 0.8), "config takes the CLI's split"),
    "bootstrap_min_sharpe": ((1.0, None, None), "None = CLI timeframe rule"),
    "cross_window_min_sharpe": ((0.5, None, None), _TYPED_365),
    "holdout_min_sharpe": ((0.0, None, None), _TYPED_365),
}


def _config_defaults() -> dict[str, object]:
    return {
        f.name: f.default if f.default is not MISSING else f.default_factory()
        for f in dataclasses.fields(DiscoveryConfig)
    }


def _cli_defaults() -> dict[str, object]:
    return vars(build_parser().parse_args(["--run-id", "1"]))


def _api_defaults() -> dict[str, object]:
    return {name: field.default for name, field in DiscoveryLaunchRequest.model_fields.items()}


def _normalise_config(name: str, value: object) -> object:
    if name == "cross_window_months" and value == []:
        return None
    return value


def _normalise_cli(dest: str, value: object) -> object:
    if dest == "symbols" and isinstance(value, str):
        return value.split(",")
    return value


def _normalise_api(name: str, value: object) -> object:
    if name == "timeframes" and isinstance(value, list):
        return value[0] if len(value) == 1 else value
    if name == "no_bootstrap_ci":
        return not value
    return value


def _option(row: tuple[str | None, str, str | None]) -> str:
    config_name, cli_dest, _api_name = row
    return config_name or cli_dest


def _values(
    row: tuple[str | None, str, str | None],
    config: dict[str, object],
    cli: dict[str, object],
    api: dict[str, object],
) -> tuple[object, object | None, object | None]:
    config_name, cli_dest, api_name = row
    config_value = (
        _normalise_config(config_name, config[config_name]) if config_name is not None else None
    )
    api_value = _normalise_api(api_name, api[api_name]) if api_name is not None else None
    return config_value, _normalise_cli(cli_dest, cli[cli_dest]), api_value


def test_shared_discovery_defaults_agree() -> None:
    """Every non-intentional shared knob defaults to the same value on all paths."""
    config = _config_defaults()
    cli = _cli_defaults()
    api = _api_defaults()

    for row in SHARED:
        option = _option(row)
        if option in INTENTIONAL:
            continue
        config_value, cli_value, api_value = _values(row, config, cli, api)
        values: list[object] = []
        if row[0] is not None:
            values.append(config_value)
        values.append(cli_value)
        if row[2] is not None:
            values.append(api_value)
        assert all(v == values[0] for v in values), (
            f"{option}: config={config_value!r} cli={cli_value!r} api={api_value!r}"
        )


def test_intentional_default_differences_are_pinned() -> None:
    """Each known difference keeps its exact values; a fixed difference leaves the list."""
    config = _config_defaults()
    cli = _cli_defaults()
    api = _api_defaults()
    rows = {_option(row): row for row in SHARED}

    for option, (expected, reason) in INTENTIONAL.items():
        actual = _values(rows[option], config, cli, api)
        assert actual == expected, f"{option}: {actual!r} != {expected!r} ({reason})"
        assert not all(v == actual[0] for v in actual), (
            f"{option} is now equal on every path; drop it from INTENTIONAL ({reason})"
        )


def test_every_option_reaches_the_config_or_is_exempt() -> None:
    assert {dest for config_name, dest, _ in SHARED if config_name is None} == NOT_IN_CONFIG


def test_every_api_field_is_classified() -> None:
    """A new API field must belong to an option (or be exempted here)."""
    api = _api_defaults()
    classified = {row[2] for row in SHARED if row[2] is not None}
    assert set(api) - classified == {"entry_order", "bankroll_grid"}


#: CLI dest -> why the API has no field for it (the API->CLI direction is above).
CLI_ONLY: dict[str, str] = {
    "run_id": "the router creates the run row and passes its id",
    "db": "job subprocesses inherit VIBE_QUANT_DB",
    "mock": "test/demo switch, never a dashboard launch",
    "port": "CLI-only until the dashboard can pick a port (a --port run is launched from the shell)",
    "bankroll_modes": "API takes them as one bankroll_grid object",
    "bankroll_leverages": "API takes them as one bankroll_grid object",
    "bankroll_max_margin_pcts": "API takes them as one bankroll_grid object",
    "holdout_min_sharpe_365": "gate tuning, no API field yet",
    "holdout_min_trades": "gate tuning, no API field yet",
    "bootstrap_ci_level": "gate tuning, no API field yet",
    "require_dsr": "API launches always run the DSR gate (preflight has its own no_dsr)",
    "dsr_rule": "gate tuning, no API field yet",
    "require_buy_hold": "gate tuning, no API field yet",
}


def test_every_cli_flag_is_classified() -> None:
    """A new CLI flag must name its API field or be exempted in CLI_ONLY with a reason.

    The ATR sizing flags (2026-11-05) shipped CLI-only and only an external review
    noticed that the dashboard could not launch them.
    """
    shared = {dest for _, dest, api_name in SHARED if api_name is not None}
    assert set(_cli_defaults()) - shared == set(CLI_ONLY)


def test_sharpe_limit_defaults_resolve_to_the_config_defaults() -> None:
    """An omitted typed limit (None) gates exactly like the config default, no x F / F round trip."""
    spec = spec_from_argv([])
    config = _config_defaults()

    assert spec.resolved_cross_window_min_sharpe() == config["cross_window_min_sharpe"] == 0.5
    assert spec.resolved_holdout_min_sharpe() == config["holdout_min_sharpe"] == 0.0

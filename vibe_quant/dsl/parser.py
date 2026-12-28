"""DSL parser for trading strategies.

Parses YAML strategy definitions into validated StrategyDSL objects
with comprehensive error reporting including line numbers.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from vibe_quant.dsl.conditions import (
    ConditionParseError,
    parse_condition,
)
from vibe_quant.dsl.indicators import indicator_registry
from vibe_quant.dsl.schema import StrategyDSL


class DSLParseError(Exception):
    def __init__(
        self,
        message: str,
        file_path: Path | str | None = None,
        line_number: int | None = None,
        details: list[str] | None = None,
    ) -> None:
        self.file_path = file_path
        self.line_number = line_number
        self.details = details or []

        parts = []
        if file_path:
            parts.append(f"File: {file_path}")
        if line_number:
            parts.append(f"Line: {line_number}")
        parts.append(message)
        if details:
            parts.extend(f"  - {d}" for d in details)

        super().__init__("\n".join(parts))


class DSLValidationError(DSLParseError):
    """Error raised when DSL validation fails after parsing."""


def _format_pydantic_errors(error: ValidationError) -> list[str]:
    messages = []
    for err in error.errors():
        loc = ".".join(str(x) for x in err["loc"])
        msg = err["msg"]
        messages.append(f"{loc}: {msg}")
    return messages


def _find_yaml_line_number(yaml_str: str, key_path: list[str]) -> int | None:
    """Attempt to find line number for a YAML key path.

    This is a best-effort function that scans the YAML for the key.

    """
    lines = yaml_str.splitlines()
    current_indent = -1
    path_index = 0

    for i, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue

        indent = len(line) - len(stripped)

        if path_index < len(key_path):
            target_key = key_path[path_index]
            is_target_key = stripped.startswith(f"{target_key}:")
            valid_indent = indent > current_indent or (path_index == 0 and indent == 0)
            if is_target_key and valid_indent:
                current_indent = indent
                path_index += 1
                if path_index == len(key_path):
                    return i

    return None


def parse_strategy(yaml_path: Path | str) -> StrategyDSL:
    """Parse a strategy DSL from a YAML file."""
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Strategy file not found: {path}")

    return parse_strategy_string(path.read_text(encoding="utf-8"), file_path=path)


def parse_strategy_string(
    yaml_content: str,
    file_path: Path | str | None = None,
) -> StrategyDSL:
    """Parse a strategy DSL from a YAML string."""
    try:
        data = yaml.safe_load(yaml_content)
    except yaml.YAMLError as e:
        line = getattr(e, "problem_mark", None)
        line_num = line.line + 1 if line else None
        raise DSLParseError(
            f"Invalid YAML syntax: {e}",
            file_path=file_path,
            line_number=line_num,
        ) from e

    if data is None:
        raise DSLParseError("Empty YAML document", file_path=file_path)

    if not isinstance(data, dict):
        raise DSLParseError(
            f"Expected YAML mapping (dict), got {type(data).__name__}",
            file_path=file_path,
        )

    try:
        strategy = StrategyDSL.model_validate(data)
    except ValidationError as e:
        errors = _format_pydantic_errors(e)
        key_path = [str(x) for x in e.errors()[0]["loc"] if not isinstance(x, int)]
        line_num = _find_yaml_line_number(yaml_content, key_path)

        raise DSLValidationError(
            "Strategy validation failed",
            file_path=file_path,
            line_number=line_num,
            details=errors,
        ) from e

    _validate_condition_indicators(strategy, yaml_content, file_path)

    _validate_sweep_parameters(strategy, yaml_content, file_path)

    return strategy


def _build_valid_indicator_names(strategy: StrategyDSL) -> list[str]:
    """Build list of valid indicator names including multi-output sub-names.

    For multi-output indicators (e.g., MACD with outputs macd/signal/histogram),
    adds both the base name and ``{base}_{output}`` sub-names so conditions
    like ``macd.histogram > 0`` (resolved to ``macd_histogram``) validate.

    """
    names: list[str] = list(strategy.indicators.keys())
    for name, config in strategy.indicators.items():
        spec = indicator_registry.get(config.type)
        if spec is not None and spec.output_names != ("value",):
            for output_name in spec.output_names:
                names.append(f"{name}_{output_name}")
    return names


def _validate_condition_indicators(
    strategy: StrategyDSL,
    yaml_content: str,
    file_path: Path | str | None,
) -> None:
    valid_names = _build_valid_indicator_names(strategy)
    errors: list[str] = []

    for cond_str in strategy.entry_conditions.long:
        try:
            parse_condition(cond_str, valid_names)
        except ConditionParseError as e:
            errors.append(f"entry_conditions.long: {e}")

    for cond_str in strategy.entry_conditions.short:
        try:
            parse_condition(cond_str, valid_names)
        except ConditionParseError as e:
            errors.append(f"entry_conditions.short: {e}")

    for cond_str in strategy.exit_conditions.long:
        try:
            parse_condition(cond_str, valid_names)
        except ConditionParseError as e:
            errors.append(f"exit_conditions.long: {e}")

    for cond_str in strategy.exit_conditions.short:
        try:
            parse_condition(cond_str, valid_names)
        except ConditionParseError as e:
            errors.append(f"exit_conditions.short: {e}")

    if errors:
        line_num = _find_yaml_line_number(yaml_content, ["entry_conditions"])
        raise DSLValidationError(
            "Condition validation failed",
            file_path=file_path,
            line_number=line_num,
            details=errors,
        )


def _validate_sweep_parameters(
    strategy: StrategyDSL,
    yaml_content: str,
    file_path: Path | str | None,
) -> None:
    if not strategy.sweep:
        return

    errors: list[str] = []
    indicator_names = set(strategy.indicators.keys())

    for param_path, values in strategy.sweep.items():
        if not values:
            errors.append(f"sweep.{param_path}: Empty sweep range")
            continue

        # Parse the parameter path
        parts = param_path.split(".")
        if len(parts) == 1:
            # Simple param like "rsi_period" - these are strategy-level params
            # We allow any name here as they're passed to the compiled strategy
            continue

        # Compound path like "rsi.period" or "stop_loss.atr_multiplier"
        root = parts[0]
        field = parts[1]

        if root in indicator_names:
            # Look up actual indicator type and validate against its param_schema
            ind_config = strategy.indicators[root]
            spec = indicator_registry.get(ind_config.type)
            if spec is not None and field:
                # Accept param_schema keys plus common DSL config fields
                valid_fields = set(spec.param_schema.keys()) | {"source"}
                if field not in valid_fields:
                    valid_list = ", ".join(sorted(valid_fields))
                    errors.append(
                        f"sweep.{param_path}: Invalid field '{field}' "
                        f"for {ind_config.type}. Valid: {valid_list}"
                    )
        elif root == "stop_loss":
            valid_fields = {"percent", "atr_multiplier"}
            if field and field not in valid_fields:
                errors.append(f"sweep.{param_path}: Invalid stop_loss field '{field}'")
        elif root == "take_profit":
            valid_fields = {"percent", "atr_multiplier", "risk_reward_ratio"}
            if field and field not in valid_fields:
                errors.append(f"sweep.{param_path}: Invalid take_profit field '{field}'")
        # Any other root is allowed as a custom parameter.

    if errors:
        line_num = _find_yaml_line_number(yaml_content, ["sweep"])
        raise DSLValidationError(
            "Sweep parameter validation failed",
            file_path=file_path,
            line_number=line_num,
            details=errors,
        )


def validate_strategy_dict(data: dict[str, object]) -> StrategyDSL:
    try:
        strategy = StrategyDSL.model_validate(data)
    except ValidationError as e:
        errors = _format_pydantic_errors(e)
        raise DSLValidationError(
            "Strategy validation failed",
            details=errors,
        ) from e

    _validate_condition_indicators(strategy, "", None)

    return strategy

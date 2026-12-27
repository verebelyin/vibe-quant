"""Tests for indicator registry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vibe_quant.dsl.indicators import (
    IndicatorRegistry,
    IndicatorSpec,
    indicator_registry,
    invoke_compute_fn,
)


class TestIndicatorSpec:
    """Tests for IndicatorSpec dataclass."""

    def test_asof_context_requires_single_output_context_compute_fn(self) -> None:
        """asof_context needs needs_context, a compute_fn and exactly one output."""
        compute = lambda df, params: df["close"]  # noqa: E731 — a callable is all the check needs
        common: dict[str, object] = {
            "name": "TEST",
            "nt_class": None,
            "pandas_ta_func": None,
            "default_params": {"period": 2},
            "param_schema": {"period": int},
            "compute_fn": compute,
        }
        cases: list[tuple[str, dict[str, object]]] = [
            ("needs_context", {"needs_context": False}),
            ("compute_fn", {"needs_context": True, "compute_fn": None, "nt_class": object}),
            (
                "output_names",
                {"needs_context": True, "output_names": ("value", "other")},
            ),
        ]
        for marker, overrides in cases:
            with pytest.raises(ValueError, match=f"TEST.*{marker}"):
                IndicatorSpec(**{**common, **overrides, "asof_context": True})  # type: ignore[arg-type]

        exact = IndicatorSpec(**{**common, "needs_context": True}, asof_context=True)  # type: ignore[arg-type]
        assert exact.asof_context is True

    def test_registered_asof_context_specs(self) -> None:
        """Every needs_context compute_fn spec opts into the whole-frame replay."""
        flagged = (
            "TAKER_IMBALANCE",
            "FUNDING",
            "FUNDING_Z",
            "BTC_TREND",
            "OWN_TREND",
            "BTC_ROC",
            "OI_CHANGE",
            "LS_RATIO_Z",
            "DVOL_Z",
        )
        for name in flagged:
            spec = indicator_registry.get(name)
            assert spec is not None, name
            assert spec.asof_context is True, name
            assert spec.needs_context is True, name
            assert spec.output_names == ("value",), name
            assert spec.compute_fn is not None, name
        unflagged_context = {
            name
            for name in indicator_registry.list_indicators()
            if (spec := indicator_registry.get(name)) is not None and spec.needs_context
        }
        assert unflagged_context == set(flagged)

    def test_unknown_nt_output_attr_raises(self) -> None:
        """nt_output_attrs keys must be declared outputs when nt_class is set."""
        with pytest.raises(ValueError, match="nt_output_attrs keys not in output_names"):
            IndicatorSpec(
                name="TEST",
                nt_class=object,
                pandas_ta_func=None,
                default_params={"period": 14},
                param_schema={"period": int},
                output_names=("value",),
                nt_output_attrs={"bogus_output": "value"},
            )

    def test_primary_output_not_in_output_names_raises(self) -> None:
        """primary_output, when set, must be a declared output name."""
        with pytest.raises(ValueError, match="primary_output"):
            IndicatorSpec(
                name="TEST",
                nt_class=None,
                pandas_ta_func="test",
                default_params={},
                param_schema={},
                output_names=("upper", "middle", "lower"),
                primary_output="missing",
            )

    def test_computed_outputs_unknown_helper_raises(self) -> None:
        """computed_outputs values must resolve to a helper in derived.py."""
        with pytest.raises(ValueError, match="computed_outputs helpers not found"):
            IndicatorSpec(
                name="TEST",
                nt_class=None,
                pandas_ta_func="test",
                default_params={},
                param_schema={},
                output_names=("upper", "middle", "lower", "fake_output"),
                computed_outputs={"fake_output": "compute_nonexistent_helper"},
            )

    def test_param_ranges_typo_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """A typo in param_ranges keys logs a warning (not a raise)."""
        import logging as _logging

        with caplog.at_level(_logging.WARNING, logger="vibe_quant.dsl.indicators"):
            IndicatorSpec(
                name="TEST",
                nt_class=None,
                pandas_ta_func="test",
                default_params={"period": 14},
                param_schema={"period": int},
                param_ranges={"perriod": (5.0, 50.0)},  # typo
            )
        assert any("perriod" in record.getMessage() for record in caplog.records), (
            "Expected warning about param_ranges typo"
        )

    def test_unregister_removes_spec_case_insensitively(self) -> None:
        """unregister() drops the spec and returns True; repeat returns False."""
        registry = IndicatorRegistry()
        spec = IndicatorSpec(
            name="TEMP_UNREG",
            nt_class=None,
            pandas_ta_func="tmp",
            default_params={},
            param_schema={},
        )
        registry.register_spec(spec)
        assert registry.get("TEMP_UNREG") is not None
        assert registry.unregister("TEMP_UNREG") is True
        assert registry.get("TEMP_UNREG") is None
        assert registry.unregister("TEMP_UNREG") is False

        registry.register_spec(
            IndicatorSpec(
                name="TEMP_CASE",
                nt_class=None,
                pandas_ta_func="tmp",
                default_params={},
                param_schema={},
            )
        )
        assert registry.unregister("temp_case") is True


class TestIndicatorRegistry:
    """Tests for IndicatorRegistry class."""

    def test_register_decorator(self) -> None:
        """@register decorator adds indicator to registry."""
        registry = IndicatorRegistry()

        @registry.register("CUSTOM")
        def _custom_spec() -> IndicatorSpec:
            return IndicatorSpec(
                name="CUSTOM",
                nt_class=None,
                pandas_ta_func="custom",
                default_params={"period": 10},
                param_schema={"period": int},
            )

        spec = registry.get("CUSTOM")
        assert spec is not None
        assert spec.name == "CUSTOM"
        assert spec.default_params == {"period": 10}

    def test_register_spec_case_insensitive(self) -> None:
        """register_spec() stores the instance itself; get() is case-insensitive."""
        registry = IndicatorRegistry()
        spec = IndicatorSpec(
            name="MYIND",
            nt_class=None,
            pandas_ta_func="myind",
            default_params={},
            param_schema={},
        )
        registry.register_spec(spec)
        assert registry.get("myind") is not None
        assert registry.get("MYIND") is spec
        assert registry.get("MyInd") is not None

    def test_register_name_mismatch_raises(self) -> None:
        """Register with mismatched name raises ValueError."""
        registry = IndicatorRegistry()

        with pytest.raises(ValueError, match="Registered name .* != spec.name"):

            @registry.register("FOO")
            def _bar_spec() -> IndicatorSpec:
                return IndicatorSpec(
                    name="BAR",
                    nt_class=None,
                    pandas_ta_func="bar",
                    default_params={},
                    param_schema={},
                )

    def test_list_indicators_sorted(self) -> None:
        """list_indicators() returns sorted list."""
        registry = IndicatorRegistry()
        registry.register_spec(
            IndicatorSpec(
                name="ZZZ", nt_class=None, pandas_ta_func="z", default_params={}, param_schema={}
            )
        )
        registry.register_spec(
            IndicatorSpec(
                name="AAA", nt_class=None, pandas_ta_func="a", default_params={}, param_schema={}
            )
        )
        registry.register_spec(
            IndicatorSpec(
                name="MMM", nt_class=None, pandas_ta_func="m", default_params={}, param_schema={}
            )
        )
        assert registry.list_indicators() == ["AAA", "MMM", "ZZZ"]


_BUILTIN_SPEC_PINS: dict[str, dict[str, object]] = {
    "RSI": {
        "pandas_ta_func": "rsi",
        "default_params": {"period": 14},
        "param_schema": {"period": int},
        "output_names": ("value",),
        "nt_output_attrs": {"value": "value"},
        "threshold_range": (25.0, 75.0),
        "param_ranges": {"period": (5.0, 50.0)},
        "category": "Momentum",
    },
    "MACD": {
        "pandas_ta_func": "macd",
        "nt_class": None,  # intentional — MACD always uses pandas-ta
        "default_params": {"fast_period": 12, "slow_period": 26, "signal_period": 9},
        "output_names": ("macd", "signal", "histogram"),
    },
    "STOCH": {
        "output_names": ("k", "d"),
        "default_params": {"period_k": 14, "period_d": 3},
    },
    "BBANDS": {
        "default_params": {"period": 20, "std_dev": 2.0},
        "output_names": ("upper", "middle", "lower", "percent_b", "bandwidth"),
    },
    "EMA": {"pandas_ta_func": "ema"},
    "SMA": {"pandas_ta_func": "sma"},
    "ATR": {"pandas_ta_func": "atr"},
    "OBV": {"pandas_ta_func": "obv"},
    "VWAP": {"pandas_ta_func": "vwap"},
    "CCI": {"default_params": {"period": 20}},
    "ROC": {"default_params": {"period": 10}},
    "MFI": {"pandas_ta_func": "mfi"},
    "WILLR": {"nt_class": None, "pandas_ta_func": "willr"},  # pandas-ta only
    "KC": {"output_names": ("upper", "middle", "lower")},
    "DONCHIAN": {
        "output_names": (
            "upper",
            "middle",
            "lower",
            "position",
            "upper_prev",
            "lower_prev",
        ),
    },
}


class TestBuiltinIndicators:
    """Tests for built-in indicator registrations."""

    def test_builtin_spec_data(self) -> None:
        """Every built-in's execution path, params and outputs are pinned.

        One table, not one test per indicator: these are static registry data, and a
        silent change here runs the wrong indicator or the wrong period.
        """
        for name, expected in _BUILTIN_SPEC_PINS.items():
            spec = indicator_registry.get(name)
            assert spec is not None, name
            for field, want in expected.items():
                assert getattr(spec, field) == want, f"{name}.{field}"
        kc = indicator_registry.get("KC")
        rsi = indicator_registry.get("RSI")
        assert kc is not None and "atr_multiplier" in kc.param_schema
        assert rsi is not None and rsi.compute_fn is not None

    def test_core_indicators_registered(self) -> None:
        """The SPEC.md MVP indicator set must all live in the registry.

        Post-P5 the schema is backed by the registry (no more static
        ``VALID_INDICATOR_TYPES`` frozenset), so this test just pins the
        MVP set so shrinking the registry never silently drops a core name.
        """
        required = {
            # Trend
            "EMA",
            "SMA",
            "WMA",
            "DEMA",
            "TEMA",
            "ICHIMOKU",
            # Momentum
            "RSI",
            "MACD",
            "STOCH",
            "CCI",
            "WILLR",
            "ROC",
            "ADX",
            # Volatility
            "ATR",
            "BBANDS",
            "KC",
            "DONCHIAN",
            # Volume
            "OBV",
            "VWAP",
            "MFI",
            "VOLSMA",
        }
        registered = set(indicator_registry.list_indicators())
        missing = required - registered
        assert not missing, f"Core MVP indicators not in registry: {missing}"


class TestNTIndicatorCreation:
    """Tests for create_nt_indicator (without NautilusTrader installed)."""

    def test_create_unknown_raises(self) -> None:
        """create_nt_indicator raises for unknown indicator."""
        registry = IndicatorRegistry()
        with pytest.raises(ValueError, match="Unknown indicator"):
            registry.create_nt_indicator("UNKNOWN", {})

    def test_create_no_nt_class_raises(self) -> None:
        """create_nt_indicator raises for indicator without NT class."""
        registry = IndicatorRegistry()
        registry.register_spec(
            IndicatorSpec(
                name="PANDAS_ONLY",
                nt_class=None,
                pandas_ta_func="test",
                default_params={},
                param_schema={},
            )
        )
        with pytest.raises(ValueError, match="has no NautilusTrader class"):
            registry.create_nt_indicator("PANDAS_ONLY", {})


class TestExtendedIndicatorSpecFields:
    """Coverage for the callback-dispatch fields added by P1."""

    def test_spec_rejects_when_all_execution_paths_none(self) -> None:
        """__post_init__ rejects a spec with none of the three paths."""
        with pytest.raises(
            ValueError,
            match="must have nt_class, compute_fn, or pandas_ta_func",
        ):
            IndicatorSpec(
                name="NO_PATH",
                nt_class=None,
                pandas_ta_func=None,
                default_params={},
                param_schema={},
            )

    def test_all_specs_returns_registered_set(self) -> None:
        """all_specs() returns every registered spec in name-sorted order."""
        registry = IndicatorRegistry()
        registry.register_spec(
            IndicatorSpec(
                name="ZZZ",
                nt_class=None,
                pandas_ta_func="z",
                default_params={},
                param_schema={},
            )
        )
        registry.register_spec(
            IndicatorSpec(
                name="AAA",
                nt_class=None,
                pandas_ta_func="a",
                default_params={},
                param_schema={},
            )
        )
        specs = registry.all_specs()
        assert [s.name for s in specs] == ["AAA", "ZZZ"]
        assert all(isinstance(s, IndicatorSpec) for s in specs)

    def test_all_specs_on_singleton_matches_list_indicators(self) -> None:
        """The singleton registry's all_specs() and list_indicators() agree."""
        names_from_specs = [s.name for s in indicator_registry.all_specs()]
        names_from_list = indicator_registry.list_indicators()
        assert names_from_specs == names_from_list


class TestBuiltinSpecsBackwardCompat:
    """Registry-wide invariants on the built-in specs."""

    def test_every_computed_output_is_a_declared_output(self) -> None:
        """A computed_outputs key outside output_names is unreferenceable dead config."""
        dead = {
            spec.name: sorted(set(spec.computed_outputs) - set(spec.output_names))
            for spec in indicator_registry.all_specs()
            if set(spec.computed_outputs) - set(spec.output_names)
        }
        assert dead == {}


def _ohlcv_frame(n: int) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {
            "open": np.ones(n),
            "high": np.ones(n),
            "low": np.ones(n),
            "close": np.ones(n),
            "volume": np.ones(n),
        },
        index=idx,
    )


class TestInvokeComputeFn:
    """Tests for the compute_fn output-contract adapter."""

    def test_single_output_none_normalized_to_nan_series(self) -> None:
        spec = IndicatorSpec(
            name="TEST_NONE",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            compute_fn=lambda _df, _p: None,
        )
        df = _ohlcv_frame(4)
        result = invoke_compute_fn(spec, df, {})
        assert isinstance(result, pd.Series)
        assert len(result) == 4
        assert result.isna().all()
        assert result.index.equals(df.index)

    def test_single_output_wrong_length_raises(self) -> None:
        spec = IndicatorSpec(
            name="TEST_SHORT",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            compute_fn=lambda _df, _p: pd.Series([1.0, 2.0]),
        )
        df = _ohlcv_frame(5)
        with pytest.raises(ValueError, match="length 2, expected 5"):
            invoke_compute_fn(spec, df, {})

    def test_multi_output_valid_dict(self) -> None:
        def fn(df: pd.DataFrame, _p: dict[str, object]) -> dict[str, pd.Series]:
            return {"a": df["close"], "b": df["close"] * 2}

        spec = IndicatorSpec(
            name="TEST_MULTI",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            output_names=("a", "b"),
            compute_fn=fn,
        )
        df = _ohlcv_frame(4)
        result = invoke_compute_fn(spec, df, {})
        assert isinstance(result, dict)
        assert set(result) == {"a", "b"}
        assert (result["a"] == 1.0).all()
        assert (result["b"] == 2.0).all()

    def test_multi_output_none_normalized_to_nan_dict(self) -> None:
        spec = IndicatorSpec(
            name="TEST_MULTI_NONE",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            output_names=("a", "b"),
            compute_fn=lambda _df, _p: None,
        )
        df = _ohlcv_frame(3)
        result = invoke_compute_fn(spec, df, {})
        assert isinstance(result, dict)
        assert set(result) == {"a", "b"}
        for key in ("a", "b"):
            assert result[key].isna().all()
            assert len(result[key]) == 3

    def test_multi_output_missing_key_raises(self) -> None:
        def fn(df: pd.DataFrame, _p: dict[str, object]) -> dict[str, pd.Series]:
            return {"a": df["close"]}

        spec = IndicatorSpec(
            name="TEST_MULTI_MISSING",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            output_names=("a", "b"),
            compute_fn=fn,
        )
        df = _ohlcv_frame(3)
        with pytest.raises(ValueError, match="missing declared output keys"):
            invoke_compute_fn(spec, df, {})

    def test_multi_output_nested_none_normalized(self) -> None:
        """A dict whose value is None gets normalized to a NaN series."""

        def fn(df: pd.DataFrame, _p: dict[str, object]) -> dict[str, object]:
            return {"a": df["close"], "b": None}

        spec = IndicatorSpec(
            name="TEST_MULTI_PARTIAL_NONE",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            output_names=("a", "b"),
            compute_fn=fn,
        )
        df = _ohlcv_frame(4)
        result = invoke_compute_fn(spec, df, {})
        assert isinstance(result, dict)
        assert (result["a"] == 1.0).all()
        assert result["b"].isna().all()

    def test_multi_output_wrong_length_raises(self) -> None:
        def fn(_df: pd.DataFrame, _p: dict[str, object]) -> dict[str, pd.Series]:
            return {"a": pd.Series([1.0]), "b": pd.Series([1.0])}

        spec = IndicatorSpec(
            name="TEST_MULTI_SHORT",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            output_names=("a", "b"),
            compute_fn=fn,
        )
        df = _ohlcv_frame(5)
        with pytest.raises(ValueError, match="has length 1, expected 5"):
            invoke_compute_fn(spec, df, {})

    def test_single_output_dict_return_raises(self) -> None:
        """Single-output spec whose compute_fn returns a dict is a bug."""

        def fn(df: pd.DataFrame, _p: dict[str, object]) -> dict[str, pd.Series]:
            return {"value": df["close"]}

        spec = IndicatorSpec(
            name="TEST_SINGLE_DICT",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            compute_fn=fn,
        )
        df = _ohlcv_frame(3)
        with pytest.raises(ValueError, match="returned a dict"):
            invoke_compute_fn(spec, df, {})

    def test_multi_output_bare_series_raises(self) -> None:
        """Multi-output spec whose compute_fn returns a bare Series is a bug."""
        spec = IndicatorSpec(
            name="TEST_MULTI_BARE",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
            output_names=("a", "b"),
            compute_fn=lambda df, _p: df["close"],
        )
        df = _ohlcv_frame(3)
        with pytest.raises(ValueError, match="returned a bare Series"):
            invoke_compute_fn(spec, df, {})

    def test_raises_on_spec_without_compute_fn(self) -> None:
        spec = IndicatorSpec(
            name="TEST_NO_FN",
            nt_class=object,
            pandas_ta_func=None,
            default_params={"period": 3},
            param_schema={"period": int},
        )
        df = _ohlcv_frame(3)
        with pytest.raises(ValueError, match="has no compute_fn"):
            invoke_compute_fn(spec, df, {})


def test_tradingview_ma_family_is_registered_and_the_helper_is_not() -> None:
    """The five plugins register under their names; ``_tv_ma`` (underscore helper) adds no spec."""
    registered = set(indicator_registry.list_indicators())
    assert {"PRICE", "MA", "HULL", "MA_MACD", "AO"} <= registered
    assert not any(name.startswith("_") or name == "TV_MA" for name in registered)
    for name in ("PRICE", "MA", "HULL", "MA_MACD", "AO"):
        spec = indicator_registry.get(name)
        assert spec is not None
        assert spec.compute_fn is not None
        assert spec.nt_class is None
        assert spec.pta_lookback_fn is not None
        assert "offset" in spec.param_schema

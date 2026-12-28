from decimal import Decimal
from types import SimpleNamespace

import pytest
from nautilus_trader.config import (
    BacktestVenueConfig,
    LatencyModelConfig,
)
from nautilus_trader.model.enums import OrderType
from nautilus_trader.model.objects import Price
from nautilus_trader.test_kit.providers import TestInstrumentProvider

from vibe_quant.fees import BINANCE_USDTM_TIERS, FeeSchedule
from vibe_quant.validation.fill_model import (
    ScreeningFillModelConfig,
    SlippageEstimator,
    VolumeSlippageFillModel,
    VolumeSlippageFillModelConfig,
)
from vibe_quant.validation.latency import (
    LATENCY_PRESETS,
    LatencyPreset,
    LatencyValues,
    get_latency_model,
)
from vibe_quant.validation.venue import (
    VenueConfig,
    create_backtest_venue_config,
    create_venue_config_for_screening,
    create_venue_config_for_validation,
)


class TestLatencyPresets:
    def test_all_presets_have_values(self) -> None:
        for preset in LatencyPreset:
            assert preset in LATENCY_PRESETS
            values = LATENCY_PRESETS[preset]
            assert isinstance(values, LatencyValues)

    def test_get_latency_model_by_enum(self) -> None:
        config = get_latency_model(LatencyPreset.COLOCATED)
        assert isinstance(config, LatencyModelConfig)
        # Co-located: 1ms base (SPEC value)
        assert config.base_latency_nanos == 1_000_000

    def test_get_near_exchange_preset(self) -> None:
        config = get_latency_model(LatencyPreset.NEAR_EXCHANGE)
        assert config.base_latency_nanos == 10_000_000

    def test_get_latency_model_by_string(self) -> None:
        config = get_latency_model("retail")
        assert isinstance(config, LatencyModelConfig)
        # Retail: 200ms base (SPEC value)
        assert config.base_latency_nanos == 200_000_000

    def test_get_latency_model_invalid_preset(self) -> None:
        with pytest.raises(ValueError, match="Unknown latency preset"):
            get_latency_model("invalid")

    def test_latency_values_to_config(self) -> None:
        values = LatencyValues(
            base_ms=10.0,
            insert_ms=5.0,
            update_ms=5.0,
            cancel_ms=5.0,
        )
        config = values.to_config()

        assert config.base_latency_nanos == 10_000_000
        assert config.insert_latency_nanos == 5_000_000
        assert config.update_latency_nanos == 5_000_000
        assert config.cancel_latency_nanos == 5_000_000

    def test_preset_latency_ordering(self) -> None:
        """Presets are ordered by increasing latency."""
        colocated = LATENCY_PRESETS[LatencyPreset.COLOCATED]
        near_exchange = LATENCY_PRESETS[LatencyPreset.NEAR_EXCHANGE]
        domestic = LATENCY_PRESETS[LatencyPreset.DOMESTIC]
        international = LATENCY_PRESETS[LatencyPreset.INTERNATIONAL]
        retail = LATENCY_PRESETS[LatencyPreset.RETAIL]

        assert colocated.base_ms < near_exchange.base_ms
        assert near_exchange.base_ms < domestic.base_ms
        assert domestic.base_ms < international.base_ms
        assert international.base_ms < retail.base_ms


class TestFillModels:
    def test_volume_slippage_fill_model_config_defaults(self) -> None:
        """VolumeSlippageFillModelConfig has sensible defaults."""
        config = VolumeSlippageFillModelConfig()
        assert config.prob_fill_on_limit == 0.8
        assert config.prob_slippage == 0.0

    def test_volume_slippage_fill_model_defaults(self) -> None:
        model = VolumeSlippageFillModel()
        assert isinstance(model, VolumeSlippageFillModel)
        assert model.impact_coefficient == 0.1
        assert model.prob_best_price_fill == 1.0
        assert model.max_adverse_ticks == 1

    def test_volume_slippage_fill_model_with_config(self) -> None:
        config = VolumeSlippageFillModelConfig(
            impact_coefficient=0.2,
            prob_fill_on_limit=0.7,
            prob_best_price_fill=0.6,
            max_adverse_ticks=2,
            prob_slippage=0.9,
        )
        model = VolumeSlippageFillModel(config)
        assert model.impact_coefficient == 0.2
        assert model.prob_fill_on_limit == 0.7
        assert model.prob_best_price_fill == 0.6
        assert model.max_adverse_ticks == 2
        assert model.prob_slippage == 0.9

    def test_volume_slippage_fill_model_best_price_book(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Best-price branch should keep the synthetic book at current best levels."""
        instrument = TestInstrumentProvider.btcusdt_binance()
        model = VolumeSlippageFillModel(
            VolumeSlippageFillModelConfig(prob_best_price_fill=0.7, max_adverse_ticks=2)
        )
        monkeypatch.setattr(model._rng, "random", lambda: 0.2)

        book = model.get_orderbook_for_fill_simulation(
            instrument,
            SimpleNamespace(order_type=OrderType.MARKET),
            Price(100_000.00, precision=2),
            Price(100_000.10, precision=2),
        )

        assert book.best_bid_price().as_double() == pytest.approx(100_000.0)
        assert book.best_ask_price().as_double() == pytest.approx(100_000.1)

    def test_volume_slippage_fill_model_adverse_book(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Adverse branch should shift the synthetic book away from best prices."""
        instrument = TestInstrumentProvider.btcusdt_binance()
        model = VolumeSlippageFillModel(
            VolumeSlippageFillModelConfig(prob_best_price_fill=0.7, max_adverse_ticks=2)
        )
        monkeypatch.setattr(model._rng, "random", lambda: 0.95)
        monkeypatch.setattr(model._rng, "randint", lambda start, stop: 2)

        book = model.get_orderbook_for_fill_simulation(
            instrument,
            SimpleNamespace(order_type=OrderType.MARKET),
            Price(100_000.00, precision=2),
            Price(100_000.10, precision=2),
        )

        assert book.best_bid_price().as_double() == pytest.approx(99_999.98)
        assert book.best_ask_price().as_double() == pytest.approx(100_000.12)

    @pytest.mark.parametrize(
        "order_type",
        [OrderType.LIMIT, OrderType.STOP_MARKET, OrderType.STOP_LIMIT],
    )
    def test_volume_slippage_fill_model_defers_non_market_orders(
        self, order_type: OrderType
    ) -> None:
        """Resting limits / triggered stops use NT's default fill logic.

        regression: vibe-quant-e70tl.2
        """
        instrument = TestInstrumentProvider.btcusdt_binance()
        model = VolumeSlippageFillModel(
            VolumeSlippageFillModelConfig(prob_best_price_fill=0.0, max_adverse_ticks=2)
        )
        book = model.get_orderbook_for_fill_simulation(
            instrument,
            SimpleNamespace(order_type=order_type),
            Price(100_000.00, precision=2),
            Price(100_000.10, precision=2),
        )
        assert book is None

    def test_volume_slippage_fill_model_seeded_determinism(self) -> None:
        """Same seed -> identical draw sequences; validation replays reproduce."""
        cfg = VolumeSlippageFillModelConfig(
            prob_best_price_fill=0.5, max_adverse_ticks=3, prob_slippage=0.5, random_seed=123
        )
        model_a = VolumeSlippageFillModel(cfg)
        model_b = VolumeSlippageFillModel(cfg)
        seq_a = [model_a.is_slipped() for _ in range(50)]
        seq_b = [model_b.is_slipped() for _ in range(50)]
        assert seq_a == seq_b
        assert any(seq_a) and not all(seq_a)  # actually probabilistic

    def test_volume_slippage_fill_model_default_seed_fixed(self) -> None:
        """Default config carries a fixed seed (reproducible by default)."""
        assert VolumeSlippageFillModelConfig().random_seed == 42

    def test_slippage_estimator_calculate(self) -> None:
        """SlippageEstimator calculates slippage factor correctly.

        SPEC formula: slippage = spread/2 + k * volatility * sqrt(order_size / avg_volume)
        """
        estimator = SlippageEstimator(impact_coefficient=0.1)

        # With volatility=1.0, spread=0: factor = 0 + 0.1 * 1.0 * sqrt(0.01) = 0.01
        factor = estimator.calculate(order_size=100, avg_volume=10000, volatility=1.0)
        assert abs(factor - 0.01) < 1e-9

        # Larger order: 0 + 0.1 * 1.0 * sqrt(0.25) = 0.05
        factor = estimator.calculate(order_size=2500, avg_volume=10000, volatility=1.0)
        assert abs(factor - 0.05) < 1e-9

        # With spread: spread/2 + k * vol * sqrt(ratio) = 0.001/2 + 0.01 = 0.0105
        factor = estimator.calculate(order_size=100, avg_volume=10000, volatility=1.0, spread=0.001)
        assert abs(factor - 0.0105) < 1e-9


class TestVenueConfig:
    def test_venue_config_defaults(self) -> None:
        """VenueConfig has sensible defaults."""
        config = VenueConfig()
        # The default schedule is VIP0 + BNB: x0.9 of the tier rate.
        assert config.fee_schedule == FeeSchedule()
        assert config.fee_schedule.maker_rate == Decimal("0.00018")
        assert config.fee_schedule.taker_rate == Decimal("0.00045")

    def test_binance_vip0_base_rates(self) -> None:
        """VIP0 maker 0.02% / taker 0.05%."""
        assert BINANCE_USDTM_TIERS["VIP0"] == (Decimal("0.0002"), Decimal("0.0005"))

    def test_create_venue_config_for_screening(self) -> None:
        config = create_venue_config_for_screening()
        assert config.name == "BINANCE"
        assert config.latency_preset is None
        assert not config.use_volume_slippage
        assert isinstance(config.fill_config, ScreeningFillModelConfig)

    def test_create_venue_config_for_screening_custom(self) -> None:
        config = create_venue_config_for_screening(
            starting_balance_usdt=50_000,
            default_leverage=Decimal("5"),
        )
        assert config.starting_balance_usdt == 50_000
        assert config.default_leverage == Decimal("5")

    def test_create_venue_config_for_validation(self) -> None:
        config = create_venue_config_for_validation()
        assert config.name == "BINANCE"
        assert config.latency_preset == LatencyPreset.CLOUD
        assert config.use_volume_slippage
        assert isinstance(config.fill_config, VolumeSlippageFillModelConfig)
        assert config.fill_config.prob_slippage == 0.0

    def test_create_venue_config_for_validation_no_latency(self) -> None:
        """No-latency validation uses probabilistic book degradation."""
        config = create_venue_config_for_validation(latency_preset=None)
        assert config.latency_preset is None
        assert config.use_volume_slippage
        assert isinstance(config.fill_config, VolumeSlippageFillModelConfig)
        assert config.fill_config.prob_fill_on_limit == 0.7
        assert config.fill_config.prob_best_price_fill == 0.7
        assert config.fill_config.max_adverse_ticks == 2
        assert config.fill_config.prob_slippage == 0.0

    def test_create_venue_config_for_validation_custom(self) -> None:
        config = create_venue_config_for_validation(
            starting_balance_usdt=200_000,
            latency_preset=LatencyPreset.COLOCATED,
        )
        assert config.starting_balance_usdt == 200_000
        assert config.latency_preset == LatencyPreset.COLOCATED
        assert config.fill_config is not None
        assert isinstance(config.fill_config, VolumeSlippageFillModelConfig)
        assert config.fill_config.impact_coefficient == 0.1
        assert config.fill_config.prob_slippage == 0.0


class TestBacktestVenueConfig:
    def test_create_backtest_venue_config_screening(self) -> None:
        config = create_venue_config_for_screening()
        backtest_config = create_backtest_venue_config(config)

        assert isinstance(backtest_config, BacktestVenueConfig)
        assert backtest_config.name == "BINANCE"
        assert backtest_config.oms_type == "NETTING"
        assert backtest_config.account_type == "MARGIN"
        assert backtest_config.starting_balances == ["1000 USDT"]
        assert backtest_config.default_leverage == 10.0
        assert backtest_config.latency_model is None  # No latency for screening
        assert backtest_config.fill_model is not None
        assert backtest_config.fee_model is not None

    def test_create_backtest_venue_config_validation(self) -> None:
        config = create_venue_config_for_validation(
            latency_preset=LatencyPreset.DOMESTIC,
        )
        backtest_config = create_backtest_venue_config(config)

        assert isinstance(backtest_config, BacktestVenueConfig)
        assert backtest_config.latency_model is not None  # Has latency
        assert backtest_config.fill_model is not None

    def test_create_backtest_venue_config_with_leverages(self) -> None:
        config = VenueConfig(
            leverages={
                "BTCUSDT-PERP.BINANCE": Decimal("20"),
                "ETHUSDT-PERP.BINANCE": Decimal("15"),
            },
        )
        backtest_config = create_backtest_venue_config(config)

        assert backtest_config.leverages is not None
        assert backtest_config.leverages["BTCUSDT-PERP.BINANCE"] == 20.0
        assert backtest_config.leverages["ETHUSDT-PERP.BINANCE"] == 15.0

    def test_custom_latency_config_is_refused(self) -> None:
        """A custom latency config raises instead of being silently ignored."""
        config = VenueConfig(latency_config=LatencyModelConfig(base_latency_nanos=75_000_000))
        with pytest.raises(ValueError, match="latency_config"):
            create_backtest_venue_config(config)

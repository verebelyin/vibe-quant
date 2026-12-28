from decimal import Decimal

import pytest

from vibe_quant.ethereal.instruments import (
    ETHEREAL_INSTRUMENT_CONFIGS,
    create_ethereal_instrument,
    get_ethereal_symbols,
)


class TestEtherealInstrumentConfigs:
    def test_btcusd_max_leverage(self) -> None:
        assert ETHEREAL_INSTRUMENT_CONFIGS["BTCUSD"].max_leverage == 20

    def test_ethusd_max_leverage(self) -> None:
        assert ETHEREAL_INSTRUMENT_CONFIGS["ETHUSD"].max_leverage == 20

    def test_solusd_max_leverage(self) -> None:
        assert ETHEREAL_INSTRUMENT_CONFIGS["SOLUSD"].max_leverage == 10

    def test_maker_fee_is_zero(self) -> None:
        for config in ETHEREAL_INSTRUMENT_CONFIGS.values():
            assert config.maker_fee == Decimal("0.0000")

    def test_taker_fee_is_003_percent(self) -> None:
        for config in ETHEREAL_INSTRUMENT_CONFIGS.values():
            assert config.taker_fee == Decimal("0.0003")

    def test_all_symbols_present(self) -> None:
        expected = {"BTCUSD", "ETHUSD", "SOLUSD"}
        assert set(ETHEREAL_INSTRUMENT_CONFIGS.keys()) == expected


class TestCreateEtherealInstrument:
    @pytest.mark.parametrize("symbol", ["BTCUSD", "ETHUSD", "SOLUSD"])
    def test_instrument_id(self, symbol: str) -> None:
        """Each symbol has the right instrument ID."""
        instrument = create_ethereal_instrument(symbol)
        assert str(instrument.id.symbol) == f"{symbol}-PERP"
        assert str(instrument.id.venue) == "ETHEREAL"

    @pytest.mark.parametrize(
        ("symbol", "margin_init"),
        [("BTCUSD", Decimal("0.05")), ("ETHUSD", Decimal("0.05")), ("SOLUSD", Decimal("0.1"))],
    )
    def test_leverage_margin(self, symbol: str, margin_init: Decimal) -> None:
        """margin_init reflects max leverage (20x -> 0.05, 10x -> 0.1)."""
        assert create_ethereal_instrument(symbol).margin_init == margin_init

    def test_maker_fee_applied(self) -> None:
        instrument = create_ethereal_instrument("BTCUSD")
        assert instrument.maker_fee == Decimal("0.0000")

    def test_taker_fee_applied(self) -> None:
        instrument = create_ethereal_instrument("BTCUSD")
        assert instrument.taker_fee == Decimal("0.0003")

    def test_settlement_in_usde(self) -> None:
        instrument = create_ethereal_instrument("BTCUSD")
        assert str(instrument.settlement_currency) == "USDE"

    def test_is_not_inverse(self) -> None:
        instrument = create_ethereal_instrument("BTCUSD")
        assert instrument.is_inverse is False

    def test_unknown_symbol_raises(self) -> None:
        with pytest.raises(KeyError):
            create_ethereal_instrument("XYZUSD")


class TestGetEtherealSymbols:
    def test_contains_all_symbols(self) -> None:
        symbols = get_ethereal_symbols()
        assert "BTCUSD" in symbols
        assert "ETHUSD" in symbols
        assert "SOLUSD" in symbols

    def test_count_is_three(self) -> None:
        assert len(get_ethereal_symbols()) == 3


class TestInstrumentPrecision:
    @pytest.mark.parametrize(
        ("symbol", "attribute", "expected"),
        [
            ("BTCUSD", "price_precision", 1),
            ("ETHUSD", "price_precision", 2),
            ("SOLUSD", "price_precision", 3),
            ("BTCUSD", "size_precision", 4),
            ("SOLUSD", "size_precision", 2),
        ],
    )
    def test_precision(self, symbol: str, attribute: str, expected: int) -> None:
        """Each symbol's price and size precision."""
        assert getattr(create_ethereal_instrument(symbol), attribute) == expected

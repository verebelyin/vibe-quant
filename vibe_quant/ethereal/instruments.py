"""Ethereal DEX instrument definitions for CryptoPerpetual contracts.

Defines BTCUSD, ETHUSD, SOLUSD perpetual contracts with Ethereal-specific
parameters: leverage limits, fee structure, and 1-hour funding interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity

ETHEREAL_VENUE = Venue("ETHEREAL")

# USDe settlement currency (yield-bearing stablecoin)
USDE = Currency.from_str("USDE")


@dataclass(frozen=True)
class EtherealInstrumentConfig:
    symbol: str
    base_currency: str
    max_leverage: int
    price_precision: int
    size_precision: int
    price_increment: str
    size_increment: str
    maker_fee: Decimal = Decimal("0.0000")  # 0%
    taker_fee: Decimal = Decimal("0.0003")  # 0.03%


ETHEREAL_INSTRUMENT_CONFIGS: dict[str, EtherealInstrumentConfig] = {
    "BTCUSD": EtherealInstrumentConfig(
        symbol="BTCUSD",
        base_currency="BTC",
        max_leverage=20,
        price_precision=1,
        size_precision=4,
        price_increment="0.1",
        size_increment="0.0001",
    ),
    "ETHUSD": EtherealInstrumentConfig(
        symbol="ETHUSD",
        base_currency="ETH",
        max_leverage=20,
        price_precision=2,
        size_precision=4,
        price_increment="0.01",
        size_increment="0.0001",
    ),
    "SOLUSD": EtherealInstrumentConfig(
        symbol="SOLUSD",
        base_currency="SOL",
        max_leverage=10,
        price_precision=3,
        size_precision=2,
        price_increment="0.001",
        size_increment="0.01",
    ),
}


def create_ethereal_instrument(symbol: str) -> CryptoPerpetual:
    config = ETHEREAL_INSTRUMENT_CONFIGS[symbol]

    margin_init = Decimal(1) / Decimal(config.max_leverage)
    # margin_maint ~= 50% of initial margin
    margin_maint = margin_init / Decimal(2)

    return CryptoPerpetual(
        instrument_id=InstrumentId(Symbol(f"{symbol}-PERP"), ETHEREAL_VENUE),
        raw_symbol=Symbol(symbol),
        base_currency=Currency.from_str(config.base_currency),
        quote_currency=USDE,
        settlement_currency=USDE,
        is_inverse=False,
        price_precision=config.price_precision,
        size_precision=config.size_precision,
        price_increment=Price.from_str(config.price_increment),
        size_increment=Quantity.from_str(config.size_increment),
        max_quantity=None,
        min_quantity=None,
        max_notional=None,
        min_notional=Money(1, USDE),
        max_price=None,
        min_price=None,
        margin_init=margin_init,
        margin_maint=margin_maint,
        maker_fee=config.maker_fee,
        taker_fee=config.taker_fee,
        ts_event=0,
        ts_init=0,
    )


def get_ethereal_symbols() -> list[str]:
    return list(ETHEREAL_INSTRUMENT_CONFIGS.keys())

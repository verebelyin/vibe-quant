from decimal import Decimal

from vibe_quant.ethereal import (
    ETHEREAL_FUNDING_INTERVAL,
    ETHEREAL_LATENCY_PRESETS,
    ETHEREAL_MAKER_FEE,
    ETHEREAL_TAKER_FEE,
    EtherealLatencyPreset,
)


class TestEtherealFeeStructure:
    def test_maker_fee_is_zero(self) -> None:
        assert Decimal("0.0000") == ETHEREAL_MAKER_FEE

    def test_taker_fee_is_003_percent(self) -> None:
        assert Decimal("0.0003") == ETHEREAL_TAKER_FEE


class TestEtherealFundingInterval:
    def test_funding_interval_is_one_hour(self) -> None:
        assert ETHEREAL_FUNDING_INTERVAL == 3600


class TestEtherealLatencyPresets:
    def test_all_presets_have_values(self) -> None:
        for preset in EtherealLatencyPreset:
            assert preset in ETHEREAL_LATENCY_PRESETS

    def test_testnet_latency_is_moderate(self) -> None:
        values = ETHEREAL_LATENCY_PRESETS[EtherealLatencyPreset.TESTNET]
        assert values.base_ms == 500.0

    def test_mainnet_latency_accounts_for_block_time(self) -> None:
        """Mainnet latency accounts for ~2 second block time."""
        values = ETHEREAL_LATENCY_PRESETS[EtherealLatencyPreset.MAINNET]
        assert values.base_ms == 2000.0

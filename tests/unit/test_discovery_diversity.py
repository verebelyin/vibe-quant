"""Tests for population diversity metrics and interventions."""

import pytest

from vibe_quant.discovery.diversity import (
    population_entropy,
)
from vibe_quant.discovery.operators import (
    ConditionType,
    Direction,
    StrategyChromosome,
    StrategyGene,
)


def _gene(ind: str = "RSI") -> StrategyGene:
    params = {"period": 14.0}
    if ind == "MACD":
        params = {"fast_period": 12.0, "slow_period": 26.0, "signal_period": 9.0}
    elif ind == "STOCH":
        params = {"k_period": 14.0, "d_period": 3.0}
    return StrategyGene(
        indicator_type=ind,
        parameters=params,
        condition=ConditionType.GT,
        threshold=50.0,
    )


def _chrom(indicator: str = "RSI", direction: Direction = Direction.LONG) -> StrategyChromosome:
    return StrategyChromosome(
        entry_genes=[_gene(indicator)],
        exit_genes=[_gene(indicator)],
        stop_loss_pct=2.0,
        take_profit_pct=5.0,
        direction=direction,
    )


class TestPopulationEntropy:
    """Tests for Shannon entropy of population."""

    def test_monoculture_zero_entropy(self) -> None:
        """All-identical population has zero entropy."""
        pop = [_chrom("RSI", Direction.LONG) for _ in range(10)]
        ent = population_entropy(pop)
        assert ent == pytest.approx(0.0, abs=1e-6)

    def test_diverse_population_high_entropy(self) -> None:
        """Population with varied indicators, directions, and conditions has high entropy."""
        indicators = ["RSI", "ATR", "CCI", "MFI", "ADX", "STOCH", "WILLR", "ROC"]
        directions = [Direction.LONG, Direction.SHORT]
        conditions = [
            ConditionType.GT,
            ConditionType.LT,
            ConditionType.CROSSES_ABOVE,
            ConditionType.CROSSES_BELOW,
        ]
        pop = []
        for i in range(16):
            ind = indicators[i % len(indicators)]
            d = directions[i % len(directions)]
            gene = StrategyGene(
                indicator_type=ind,
                parameters={"period": 14.0},
                condition=conditions[i % len(conditions)],
                threshold=50.0,
            )
            pop.append(
                StrategyChromosome(
                    entry_genes=[gene],
                    exit_genes=[gene],
                    stop_loss_pct=2.0,
                    take_profit_pct=5.0,
                    direction=d,
                )
            )
        ent = population_entropy(pop)
        assert ent > 0.3

    def test_entropy_between_0_and_1(self) -> None:
        """Entropy is normalized to [0, 1]."""
        pop = [_chrom("RSI")] * 5 + [_chrom("CCI")] * 5
        ent = population_entropy(pop)
        assert 0.0 <= ent <= 1.0

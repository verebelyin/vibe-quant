"""Tests for population diversity metrics and interventions."""

import pytest

from vibe_quant.discovery.diversity import (
    inject_random_immigrants,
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
    def test_monoculture_zero_entropy(self) -> None:
        pop = [_chrom("RSI", Direction.LONG) for _ in range(10)]
        ent = population_entropy(pop)
        assert ent == pytest.approx(0.0, abs=1e-6)

    def test_diverse_population_high_entropy(self) -> None:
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
        pop = [_chrom("RSI")] * 5 + [_chrom("CCI")] * 5
        ent = population_entropy(pop)
        assert 0.0 <= ent <= 1.0

    def test_replaces_a_fraction(self) -> None:
        pop = [_chrom("RSI") for _ in range(10)]
        immigrants: list[StrategyChromosome] = []

        def draw() -> StrategyChromosome:
            chrom = _chrom("CCI")
            immigrants.append(chrom)
            return chrom

        new_pop = inject_random_immigrants(pop, draw, fraction=0.2)
        assert len(new_pop) == 10
        replaced = {i for i in range(10) if new_pop[i] is not pop[i]}
        assert len(replaced) == 2
        assert len(immigrants) == 2
        assert all(new_pop[i].entry_genes[0].indicator_type == "CCI" for i in replaced)
        assert all(any(new_pop[i] is imm for imm in immigrants) for i in replaced)

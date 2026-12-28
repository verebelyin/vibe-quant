"""An explicit discovery indicator pool restricts the PriceVsMA genes too.

Before the fix the pool only pruned the scalar-threshold pool, so a run
launched with ``--indicator-pool ROC,RSI`` still drew KAMA/VIDYA/FRAMA
price-vs-MA genes. The pool now also restricts ``genome.MA_POOL``: a MA name in
the pool enables that MA's genes, an explicit pool without MA names yields none,
and ``indicator_pool=None`` keeps the default behaviour (pinned bit for bit by
``single_direction_digests.json``).

regression: vibe-quant-nn7i7
"""

from __future__ import annotations

import logging
import random

import pytest

from tests.unit.test_discovery_fast_evaluator import _notes
from tests.unit.test_discovery_pipeline import _make_config, _mock_backtest
from vibe_quant.discovery import genome, operators
from vibe_quant.discovery.operators import (
    ConditionType,
    Direction,
    PriceVsMAConditionGene,
    StrategyChromosome,
    StrategyGene,
    crossover,
    initialize_population,
    mutate,
    validate_indicator_pool,
)
from vibe_quant.discovery.pipeline import DiscoveryPipeline, DiscoveryResult

_ALL_MA_NAMES = ["FRAMA", "KAMA", "VIDYA"]


def _filter_pool(pool: list[str] | None) -> None:
    pipe = DiscoveryPipeline(_make_config(indicator_pool=pool), _mock_backtest)
    pipe._apply_indicator_pool_filter()


def _ma_genes_of(population: list[StrategyChromosome]) -> list[PriceVsMAConditionGene]:
    return [
        gene
        for chrom in population
        for gene in (
            chrom.ma_entry_genes
            + chrom.ma_exit_genes
            + chrom.short_ma_entry_genes
            + chrom.short_ma_exit_genes
        )
    ]


def _ma_types(population: list[StrategyChromosome]) -> set[str]:
    return {gene.indicator_type for gene in _ma_genes_of(population)}


def _evolve(population: list[StrategyChromosome]) -> list[StrategyChromosome]:
    """Twenty crossover+mutate rounds at full mutation rate (add/remove included)."""
    random.seed(20261019)
    pop = population
    for _ in range(20):
        children: list[StrategyChromosome] = []
        for i in range(0, len(pop) - 1, 2):
            child_a, child_b = crossover(pop[i], pop[i + 1])
            children.append(mutate(child_a, 1.0))
            children.append(mutate(child_b, 1.0))
        pop = children
    return pop


def _seed_with_kama() -> StrategyChromosome:
    return StrategyChromosome(
        entry_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.LT, 30.0)],
        exit_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.GT, 70.0)],
        stop_loss_pct=2.0,
        take_profit_pct=5.0,
        direction=Direction.LONG,
        ma_entry_genes=[PriceVsMAConditionGene("KAMA", {"period": 10.0}, ConditionType.GT)],
    )


_MA_LISTS = ["ma_entry_genes", "ma_exit_genes", "short_ma_entry_genes", "short_ma_exit_genes"]


def _both_seed_with_kama_in(lists: list[str]) -> StrategyChromosome:
    """A BOTH seed with valid scalar genes on each side and KAMA in ``lists``."""
    chrom = StrategyChromosome(
        entry_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.LT, 30.0)],
        exit_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.GT, 70.0)],
        stop_loss_pct=2.0,
        take_profit_pct=5.0,
        direction=Direction.BOTH,
        short_entry_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.GT, 70.0)],
        short_exit_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.LT, 30.0)],
    )
    for name in lists:
        setattr(chrom, name, [PriceVsMAConditionGene("KAMA", {"period": 10.0}, ConditionType.GT)])
    return chrom


class TestPoolWithoutMaNames:
    def test_no_ma_genes_in_the_seeded_population_or_after_twenty_rounds(self) -> None:
        random.seed(11)
        _filter_pool(["ROC", "RSI"])

        assert operators._MA_NAMES == []
        assert genome.MA_POOL == {}

        population = initialize_population(12)
        assert _ma_genes_of(population) == []

        assert _ma_genes_of(_evolve(population)) == []

    def test_a_seed_ma_gene_outside_the_pool_is_dropped(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        random.seed(14)
        _filter_pool(["RSI", "VIDYA"])

        with caplog.at_level(logging.INFO, logger="vibe_quant.discovery.operators"):
            population = initialize_population(4, seed_chromosomes=[_seed_with_kama()])

        assert "Warm-start: seeded 1/4 slots" in caplog.text
        assert population[0].ma_entry_genes == []
        assert _ma_types(population) <= {"VIDYA"}


class TestSeedMaListsFiltered:
    @pytest.mark.parametrize(
        "ma_lists",
        [*[[name] for name in _MA_LISTS], _MA_LISTS],
        ids=[*_MA_LISTS, "all_four"],
    )
    def test_forbidden_ma_gene_dropped_from_each_list_and_seed_admitted(
        self, ma_lists: list[str]
    ) -> None:
        random.seed(15)
        _filter_pool(["RSI", "VIDYA"])

        population = initialize_population(4, seed_chromosomes=[_both_seed_with_kama_in(ma_lists)])

        seed = population[0]
        assert seed.direction is Direction.BOTH
        for name in ma_lists:
            assert getattr(seed, name) == []
        assert seed.entry_genes[0].indicator_type == "RSI"  # the seed itself was admitted


class TestPoolWithVidya:
    def test_only_vidya_ma_genes_in_the_seeded_population_and_after_twenty_rounds(self) -> None:
        random.seed(12)
        _filter_pool(["RSI", "VIDYA"])

        assert operators._MA_NAMES == ["VIDYA"]

        population = initialize_population(24)
        assert _ma_types(population) == {"VIDYA"}

        assert _ma_types(_evolve(population)) == {"VIDYA"}


class TestPoolNone:
    def test_default_pool_keeps_every_ma(self) -> None:
        random.seed(13)
        _filter_pool(None)

        assert sorted(genome.MA_POOL) == _ALL_MA_NAMES
        assert sorted(operators._MA_NAMES) == _ALL_MA_NAMES

        population = initialize_population(24)
        types = _ma_types(population)
        assert types, "the default pool must still draw MA genes"
        assert types <= set(_ALL_MA_NAMES)


class TestPoolValidation:
    def test_ma_names_are_valid_pool_names(self) -> None:
        validate_indicator_pool(["RSI", "VIDYA"])
        validate_indicator_pool(["VIDYA", "KAMA", "FRAMA", "ROC"])


def test_run_notes_record_an_explicit_pool_and_default_runs_add_no_key() -> None:
    """A harness checks the pool the run recorded (scripts/research/power config_violations)."""
    result = DiscoveryResult(
        generations=[], top_strategies=[], total_candidates_evaluated=10, converged=True,
        convergence_generation=1,
    )  # fmt: skip
    explicit = _notes(result, indicator_pool=["ROC", "RSI"])
    assert explicit["indicator_pool"] == ["ROC", "RSI"]
    assert "indicator_pool" not in _notes(result)

"""Gower distance metric for strategy chromosomes.

Handles mixed-type genome: categorical genes (indicator_type, condition, direction)
use exact match (0/1), continuous genes (threshold, parameters, SL/TP) use
range-normalized absolute difference. Result always in [0, 1].

Structural features (indicator_type, condition) weighted 2x vs parameter features
because a different indicator is a fundamentally different strategy, while a
threshold tweak is a parameter variation.
"""

from __future__ import annotations

from vibe_quant.discovery.exit_genes import rules_distance
from vibe_quant.discovery.operators import (
    SL_RANGE,
    TP_RANGE,
    Direction,
    StrategyChromosome,
    StrategyGene,
    _ensure_pool,
)
from vibe_quant.discovery.param_genome import ParamGenome, param_distance

# Weights for gene components (structural vs parametric)
_W_INDICATOR: float = 2.0  # categorical: 0 or 1
_W_CONDITION: float = 1.0  # categorical: 0 or 1
_W_THRESHOLD: float = 1.0  # continuous: normalized
_W_PARAMS: float = 1.0  # continuous: avg normalized param distance

# Weights for chromosome-level components
_W_GENES: float = 3.0  # gene-by-gene distance (dominant)
_W_DIRECTION: float = 1.0  # categorical: 0, 0.5, or 1
_W_SL: float = 0.5  # continuous: normalized
_W_TP: float = 0.5  # continuous: normalized

_THRESHOLD_GLOBAL_RANGE: float = 400.0  # CCI range [-200, 200] is widest


def gene_distance(a: StrategyGene, b: StrategyGene) -> float:
    """Compute Gower distance between two genes. Returns value in [0, 1].

    Components:
    - indicator_type: 0 if same, 1 if different (weight 2x)
    - condition: 0 if same, 1 if different (weight 1x)
    - threshold: |norm(a) - norm(b)| using indicator-specific ranges (weight 1x)
    - parameters: avg |norm(a_p) - norm(b_p)| for shared params (weight 1x)

    When indicators differ, threshold and param distances are maxed to 1.0
    since they're on incomparable scales.
    """
    _ensure_pool()

    total_weight = _W_INDICATOR + _W_CONDITION + _W_THRESHOLD + _W_PARAMS
    weighted_sum = 0.0

    ind_same = a.indicator_type == b.indicator_type
    weighted_sum += _W_INDICATOR * (0.0 if ind_same else 1.0)

    cond_same = a.condition == b.condition
    weighted_sum += _W_CONDITION * (0.0 if cond_same else 1.0)

    if ind_same:
        from vibe_quant.discovery.operators import THRESHOLD_RANGES

        if a.indicator_type in THRESHOLD_RANGES:
            tlo, thi = THRESHOLD_RANGES[a.indicator_type]
            rng = thi - tlo
            t_dist = abs(a.threshold - b.threshold) / rng if rng > 0 else 0.0
        else:
            t_dist = abs(a.threshold - b.threshold) / _THRESHOLD_GLOBAL_RANGE
        weighted_sum += _W_THRESHOLD * min(1.0, t_dist)

        from vibe_quant.discovery.operators import INDICATOR_POOL

        ranges = INDICATOR_POOL.get(a.indicator_type, {})
        if ranges:
            param_dists: list[float] = []
            for pname, (lo, hi) in ranges.items():
                va = a.parameters.get(pname, lo)
                vb = b.parameters.get(pname, lo)
                rng = hi - lo
                if rng > 0:
                    param_dists.append(abs(va - vb) / rng)
                else:
                    param_dists.append(0.0)
            weighted_sum += _W_PARAMS * (sum(param_dists) / len(param_dists))
        else:
            # Out-of-pool indicator (e.g. legacy ATR genes from warm-start seeds):
            # no ranges to normalise by, but identical params are still distance 0.
            weighted_sum += _W_PARAMS * (0.0 if a.parameters == b.parameters else 0.5)
    else:
        weighted_sum += _W_THRESHOLD * 1.0
        weighted_sum += _W_PARAMS * 1.0

    return weighted_sum / total_weight


def chromosome_distance(
    a: StrategyChromosome | ParamGenome, b: StrategyChromosome | ParamGenome
) -> float:
    """Compute Gower distance between two genomes. Returns value in [0, 1].

    Two ``ParamGenome`` s of one port use ``param_distance``; a legacy chromosome
    and a param genome are never in one population (``TypeError``).

    Components:
    - Gene-by-gene distance (entry + exit), padded with 1.0 for missing slots (weight 3x)
    - Direction distance (weight 1x)
    - SL distance, range-normalized (weight 0.5x)
    - TP distance, range-normalized (weight 0.5x)

    When both genomes carry exit rules the SL slot is their stop distance and the TP slot
    their target + time-exit distance (``rules_distance``); the weights are unchanged.
    """
    if isinstance(a, ParamGenome) or isinstance(b, ParamGenome):
        if not (isinstance(a, ParamGenome) and isinstance(b, ParamGenome)):
            msg = "cannot measure distance between a legacy chromosome and a param genome"
            raise TypeError(msg)
        if a.port.sha256 != b.port.sha256:
            msg = "cannot measure distance between genomes of different ports"
            raise ValueError(msg)
        return param_distance(a, b)

    total_weight = _W_GENES + _W_DIRECTION + _W_SL + _W_TP
    weighted_sum = 0.0

    # Gene distances: a slot the other chromosome lacks is a missing gene and counts
    # 1.0. The short-side lists (inydc T2, R18) are empty for a non-BOTH pair, so
    # their floats are unchanged (R7c).
    gene_dists: list[float] = []
    for genes_a, genes_b in (
        (a.entry_genes, b.entry_genes),
        (a.exit_genes, b.exit_genes),
        (a.short_entry_genes, b.short_entry_genes),
        (a.short_exit_genes, b.short_exit_genes),
    ):
        for i in range(max(len(genes_a), len(genes_b))):
            if i < len(genes_a) and i < len(genes_b):
                gene_dists.append(gene_distance(genes_a[i], genes_b[i]))
            else:
                gene_dists.append(1.0)

    avg_gene_dist = sum(gene_dists) / len(gene_dists) if gene_dists else 0.0
    weighted_sum += _W_GENES * avg_gene_dist

    if a.direction != b.direction:
        # LONG<->SHORT = 1.0, either side <->BOTH = 0.5
        weighted_sum += _W_DIRECTION * (
            0.5 if Direction.BOTH in (a.direction, b.direction) else 1.0
        )

    if a.exit_rules is not None and b.exit_rules is not None:
        stop_dist, target_dist = rules_distance(a.exit_rules, b.exit_rules)
        weighted_sum += _W_SL * stop_dist
        weighted_sum += _W_TP * target_dist
    else:
        sl_range = SL_RANGE[1] - SL_RANGE[0]
        weighted_sum += _W_SL * (abs(a.stop_loss_pct - b.stop_loss_pct) / sl_range)

        tp_range = TP_RANGE[1] - TP_RANGE[0]
        weighted_sum += _W_TP * (abs(a.take_profit_pct - b.take_profit_pct) / tp_range)

    return min(1.0, weighted_sum / total_weight)

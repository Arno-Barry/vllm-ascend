# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Warm-start swap-search optimizer for the MoEving CPU reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluator import LayerEvaluation, MoevingEvaluator
from .types import ExpertPlacement, RoutedStepTrace


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Deterministic work budget for the reference optimizer."""

    max_evaluations: int | None = 4096
    max_passes: int = 8
    allow_full_sweep: bool = True

    def __post_init__(self) -> None:
        if self.max_evaluations is not None and self.max_evaluations < 1:
            raise ValueError("max_evaluations must be positive or None")
        if self.max_passes < 1:
            raise ValueError("max_passes must be positive")


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Best placement found from a warm start."""

    placement: ExpertPlacement
    initial_ns: float
    best_ns: float
    evaluations: int
    passes: int

    @property
    def improvement_ns(self) -> float:
        """Predicted latency reduction from the initial placement."""
        return self.initial_ns - self.best_ns

    @property
    def improvement_ratio(self) -> float:
        """Predicted reduction as a fraction of the initial latency."""
        if self.initial_ns <= 0.0:
            return 0.0
        return self.improvement_ns / self.initial_ns


def _candidate_pairs(
    owners: np.ndarray,
    evaluation: LayerEvaluation,
    *,
    allow_full_sweep: bool,
) -> list[tuple[int, int]]:
    """Order swaps touching critical ranks first, then optionally all cross-rank pairs."""
    num_experts = owners.shape[0]
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    critical_ranks = sorted(
        {evaluation.dispatch_critical_rank, evaluation.compute_critical_rank, evaluation.combine_critical_rank}
    )
    for rank in critical_ranks:
        for left in np.flatnonzero(owners == rank).tolist():
            for right in range(num_experts):
                if owners[right] == rank:
                    continue
                pair = (left, right) if left < right else (right, left)
                if pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)
    if allow_full_sweep:
        for left in range(num_experts):
            for right in range(left + 1, num_experts):
                pair = (left, right)
                if owners[left] != owners[right] and pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)
    return pairs


def optimize(
    evaluator: MoevingEvaluator,
    trace: RoutedStepTrace,
    initial: ExpertPlacement,
    *,
    config: SearchConfig | None = None,
) -> SearchResult:
    """Improve a placement by single-expert swaps that strictly lower latency.

    Every accepted swap preserves equal expert capacity and the single-copy
    contract. Layers are independent under the evaluator's settled contract, so
    an improving layer move always reduces the predicted step latency.
    """
    search_config = config or SearchConfig()
    initial_evaluation = evaluator.evaluate(trace, initial)
    owners = initial.owners.copy()
    layer_costs: list[LayerEvaluation] = list(initial_evaluation.layers)
    evaluations = 0
    passes = 0

    for _ in range(search_config.max_passes):
        passes += 1
        improved_pass = False
        budget_exhausted = False
        for layer in range(trace.num_layers):
            current_cost = layer_costs[layer]
            for left, right in _candidate_pairs(
                owners[layer],
                current_cost,
                allow_full_sweep=search_config.allow_full_sweep,
            ):
                if search_config.max_evaluations is not None and evaluations >= search_config.max_evaluations:
                    budget_exhausted = True
                    break
                candidate_owners = owners[layer].copy()
                candidate_owners[[left, right]] = candidate_owners[[right, left]]
                candidate_cost = evaluator.evaluate_layer_for_owners(trace, layer, candidate_owners)
                evaluations += 1
                if candidate_cost.latency_ns < current_cost.latency_ns:
                    owners[layer] = candidate_owners
                    layer_costs[layer] = candidate_cost
                    current_cost = candidate_cost
                    improved_pass = True
                    break
            if budget_exhausted:
                break
        if budget_exhausted or not improved_pass:
            break

    placement = ExpertPlacement(owners, num_ranks=trace.world_size)
    best_ns = float(sum(cost.latency_ns for cost in layer_costs))
    return SearchResult(
        placement=placement,
        initial_ns=initial_evaluation.total_ns,
        best_ns=best_ns,
        evaluations=evaluations,
        passes=passes,
    )

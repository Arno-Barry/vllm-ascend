# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""EPLB policy adapter for the Phase-1 MoEving CPU optimizer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from vllm.distributed.eplb.policy import AbstractEplbPolicy, EplbStats
from vllm.logger import logger

from vllm_ascend.ascend_config import MoevingConfig
from vllm_ascend.distributed.eplb.moeving import (
    ExpertPlacement,
    MoEModelSpec,
    MoevingEvaluator,
    MoevingPlatformProfile,
    RoutedStepTrace,
    SearchConfig,
    build_placement_plan,
    optimize,
    owners_from_physical_map,
)
from vllm_ascend.distributed.eplb.policy import PreparedLoadStats
from vllm_ascend.distributed.eplb.policy.stair import StairPlan


@dataclass(frozen=True, slots=True)
class MoevingTarget:
    """Typed local policy result consumed by the Ascend transfer worker."""

    mapping: torch.Tensor
    plan: StairPlan


class MoevingEplbPolicy(AbstractEplbPolicy):
    """Optimize a single-copy placement from a pre-captured routed trace.

    Phase 1 intentionally uses one fixed routed step supplied through
    ``moeving_config.trace_path``. The policy returns the same P2L mapping and
    explicit source/slot plan format as STAIR so the existing asynchronous
    movement worker can commit its result without a second transfer path.
    """

    def __init__(self, config: MoevingConfig) -> None:
        if config.profile_path is None or config.trace_path is None or config.hidden_size is None:
            raise ValueError(
                "MoevingEplbPolicy requires moeving_config.profile_path, trace_path, and hidden_size."
            )
        self.config = config
        self._profile = MoevingPlatformProfile.from_json(config.profile_path)
        self._routes_lxk, self._home_x = self._load_trace(config.trace_path)
        self._trace: RoutedStepTrace | None = None
        self._evaluator: MoevingEvaluator | None = None
        self._model_key: tuple[int, int, int, int] | None = None

    @staticmethod
    def _load_trace(path: str) -> tuple[np.ndarray, np.ndarray | None]:
        try:
            with np.load(path, allow_pickle=False) as data:
                if "routes_lxk" not in data:
                    raise ValueError("trace archive must contain routes_lxk")
                routes = np.array(data["routes_lxk"], copy=True)
                home_x = np.array(data["home_x"], copy=True) if "home_x" in data else None
        except (OSError, ValueError) as error:
            raise ValueError(f"Failed to load Moeving trace {path}: {error}") from error
        return routes, home_x

    def prepare_local_load_stats(self, load_samples: torch.Tensor) -> PreparedLoadStats:
        """Compress the custom window to one summed sample for the worker stats path."""
        if load_samples.ndim != 3:
            raise ValueError("load_samples must have shape [steps, layers, experts]")
        return PreparedLoadStats(load_samples.sum(dim=0, keepdim=True), None)

    def _ensure_evaluator(
        self,
        num_layers: int,
        num_experts: int,
        num_ranks: int,
    ) -> tuple[RoutedStepTrace, MoevingEvaluator]:
        top_k = int(self._routes_lxk.shape[2]) if self._routes_lxk.ndim == 3 else -1
        key = (num_layers, num_experts, num_ranks, top_k)
        if self._trace is not None and self._evaluator is not None and self._model_key == key:
            return self._trace, self._evaluator

        try:
            trace = RoutedStepTrace(
                self._routes_lxk,
                num_experts=num_experts,
                world_size=num_ranks,
                home_x=self._home_x,
            )
        except ValueError as error:
            raise ValueError(f"Invalid Moeving trace {self.config.trace_path}: {error}") from error
        if trace.num_layers != num_layers:
            raise ValueError(
                f"Moeving trace has {trace.num_layers} layers, but the EPLB placement has {num_layers}."
            )
        model = MoEModelSpec(
            num_layers=num_layers,
            num_experts=num_experts,
            top_k=trace.top_k,
            hidden_size=int(self.config.hidden_size),
            activation_dtype_bytes=self.config.activation_dtype_bytes,
            output_dtype_bytes=self.config.output_dtype_bytes,
        )
        evaluator = MoevingEvaluator.from_profile(model, self._profile)
        self._trace = trace
        self._evaluator = evaluator
        self._model_key = key
        return trace, evaluator

    def plan_for_worker(self, stats: EplbStats, current_map: torch.Tensor) -> MoevingTarget:
        if not isinstance(stats, EplbStats):
            raise ValueError("MoevingEplbPolicy requires an EplbStats snapshot.")
        if current_map.ndim != 2:
            raise ValueError("current_map must have shape [layers, physical_experts]")
        current_np = current_map.detach().cpu().numpy().astype(np.int64, copy=False)
        num_layers, num_replicas = current_np.shape
        num_ranks = int(stats.num_gpus)
        if num_ranks < 1 or num_replicas != int(stats.num_replicas):
            raise ValueError("Moeving load stats do not match the current EPLB placement.")
        if num_replicas % num_ranks:
            raise ValueError("Moeving EPLB requires physical experts divisible by the EPLB rank count")
        current_placement, owners = owners_from_physical_map(current_np, num_ranks)
        trace, evaluator = self._ensure_evaluator(num_layers, num_replicas, num_ranks)
        initial = ExpertPlacement(owners, num_ranks=num_ranks)
        result = optimize(
            evaluator,
            trace,
            initial,
            config=SearchConfig(
                max_evaluations=self.config.max_evaluations,
                max_passes=self.config.max_passes,
                allow_full_sweep=self.config.allow_full_sweep,
            ),
        )
        load_window = stats.global_expert_load_window.detach().cpu().numpy()
        placement_plan = build_placement_plan(
            current_np,
            result.placement.owners,
            load_window,
            num_ranks,
        )
        changed = np.any(placement_plan.rank_expert_ids != current_placement, axis=(1, 2))
        plan = StairPlan(
            rank_expert_ids=placement_plan.rank_expert_ids,
            source_rank_ids=placement_plan.source_rank_ids,
            source_slot_ids=placement_plan.source_slot_ids,
            predicted_mean_ratios=placement_plan.predicted_mean_ratios,
            imbalance_ratios=None,
        )
        mapping = torch.from_numpy(plan.rank_expert_ids.reshape(num_layers, num_replicas).copy()).to(
            dtype=current_map.dtype
        )
        logger.info(
            "MoEving EPLB plan: layers=%d changed=%d evaluations=%d predicted_ns=%.1f->%.1f",
            num_layers,
            int(changed.sum()),
            result.evaluations,
            result.initial_ns,
            result.best_ns,
        )
        return MoevingTarget(mapping=mapping, plan=plan)

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if old_global_expert_indices is None:
            raise ValueError("MoevingEplbPolicy requires the current placement mapping.")
        return self.plan_for_worker(stats, old_global_expert_indices).mapping

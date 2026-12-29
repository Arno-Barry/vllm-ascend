# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Per-layer placement evaluator for the MoEving CPU reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import CommunicationModel, ComputeModel, FlowCommModel, StairComputeModel
from .profile import MoevingPlatformProfile
from .types import ExpertPlacement, MoEModelSpec, RoutedStepTrace
from .work import MappedLayerWork, MappedStepWork


@dataclass(frozen=True, slots=True)
class LayerEvaluation:
    """Timing and critical ranks for one MoE layer."""

    latency_ns: float
    dispatch_ready_ns: np.ndarray
    compute_ns: np.ndarray
    combine_ready_ns: np.ndarray
    dispatch_critical_rank: int
    compute_critical_rank: int
    combine_critical_rank: int


@dataclass(frozen=True, slots=True)
class StepEvaluation:
    """Sum of independent per-layer advances under the settled contract."""

    total_ns: float
    layers: tuple[LayerEvaluation, ...]


class MoevingEvaluator:
    """Evaluate candidate single-copy placements on the CPU reference model.

    The evaluator follows the paper's per-layer recurrence under a settled
    contract: each layer starts from a zero frontier, the predicted step latency
    is the sum of independent layer advances, and each layer's latency is the
    maximum rank completion time. A backend adapter can implement the same
    semantics with Ascend-calibrated compute and communication operators.
    """

    def __init__(
        self,
        model: MoEModelSpec,
        compute_model: ComputeModel,
        comm_model: CommunicationModel,
    ) -> None:
        self.model = model
        self.compute_model = compute_model
        self.comm_model = comm_model

    @classmethod
    def from_profile(cls, model: MoEModelSpec, profile: MoevingPlatformProfile) -> MoevingEvaluator:
        """Build the reference evaluator from a loaded platform profile."""
        return cls(model, StairComputeModel(profile.compute), FlowCommModel(profile.comm))

    def _validate_trace(self, trace: RoutedStepTrace) -> None:
        if trace.num_layers != self.model.num_layers:
            raise ValueError("trace layer count does not match model")
        if trace.num_experts != self.model.num_experts:
            raise ValueError("trace expert count does not match model")
        if trace.top_k != self.model.top_k:
            raise ValueError("trace top_k does not match model")
        if int(trace.routes_lxk.max()) >= self.model.num_experts:
            raise ValueError("trace contains an expert id outside the model")

    def _validate_placement(self, trace: RoutedStepTrace, placement: ExpertPlacement) -> None:
        if placement.num_layers != self.model.num_layers:
            raise ValueError("placement layer count does not match model")
        if placement.num_experts != self.model.num_experts:
            raise ValueError("placement expert count does not match model")
        if placement.num_ranks != trace.world_size:
            raise ValueError("placement rank count does not match trace world size")

    def _validate_owner_vector(
        self,
        trace: RoutedStepTrace,
        layer: int,
        owners_l: np.ndarray,
    ) -> np.ndarray:
        if layer < 0 or layer >= self.model.num_layers:
            raise IndexError(f"layer {layer} is outside [0, {self.model.num_layers})")
        raw_owners = np.asarray(owners_l)
        if not np.issubdtype(raw_owners.dtype, np.integer):
            raise ValueError("owners must contain integers")
        owners = np.ascontiguousarray(raw_owners, dtype=np.int64)
        if owners.shape != (self.model.num_experts,):
            raise ValueError("owners must have one rank per expert")
        if owners.min() < 0 or owners.max() >= trace.world_size:
            raise ValueError("owners contains an out-of-range rank")
        if self.model.num_experts % trace.world_size:
            raise ValueError("equal-capacity lowering requires num_experts divisible by world_size")
        expected = self.model.num_experts // trace.world_size
        if np.any(np.bincount(owners, minlength=trace.world_size) != expected):
            raise ValueError("owners must keep equal expert capacity per rank")
        return owners

    def lower_layer_for_owners(
        self,
        trace: RoutedStepTrace,
        layer: int,
        owners_l: np.ndarray,
    ) -> MappedLayerWork:
        """Lower one layer for an expert-to-rank owner vector."""
        self._validate_trace(trace)
        owners = self._validate_owner_vector(trace, layer, owners_l)
        num_ranks = trace.world_size
        num_experts = self.model.num_experts
        routes = trace.routes_lxk[layer]

        counts = np.bincount(routes.ravel(), minlength=num_experts)
        assignments = np.zeros((num_ranks, num_experts), dtype=np.int64)
        assignments[owners, np.arange(num_experts, dtype=np.int64)] = counts

        destinations = owners[routes]
        sorted_destinations = np.sort(destinations, axis=1)
        keep = np.ones_like(sorted_destinations, dtype=bool)
        if trace.top_k > 1:
            keep[:, 1:] = sorted_destinations[:, 1:] != sorted_destinations[:, :-1]
        homes = np.repeat(trace.home_x, trace.top_k).reshape(trace.num_tokens, trace.top_k)
        keys = homes[keep] * num_ranks + sorted_destinations[keep]
        dispatch_rows = np.bincount(keys, minlength=num_ranks * num_ranks).reshape(num_ranks, num_ranks)
        dispatch_bytes = dispatch_rows.astype(np.int64) * self.model.dispatch_row_bytes
        combine_bytes = (dispatch_rows.astype(np.int64) * self.model.combine_row_bytes).T.copy()
        return MappedLayerWork(
            layer=layer,
            assignments_re=assignments,
            dispatch_bytes_sr=dispatch_bytes,
            combine_bytes_sr=combine_bytes,
        )

    def lower_layer(
        self,
        trace: RoutedStepTrace,
        placement: ExpertPlacement,
        layer: int,
    ) -> MappedLayerWork:
        """Lower one layer for a validated placement."""
        self._validate_trace(trace)
        self._validate_placement(trace, placement)
        return self.lower_layer_for_owners(trace, layer, placement.owners[layer])

    def lower(self, trace: RoutedStepTrace, placement: ExpertPlacement) -> MappedStepWork:
        """Lower a complete routed step for a validated placement."""
        self._validate_trace(trace)
        self._validate_placement(trace, placement)
        layers = tuple(
            self.lower_layer_for_owners(trace, layer, placement.owners[layer])
            for layer in range(trace.num_layers)
        )
        return MappedStepWork(layers=layers)

    def _evaluate_layer_work(self, work: MappedLayerWork) -> LayerEvaluation:
        assignments = np.asarray(work.assignments_re)
        dispatch_bytes = np.asarray(work.dispatch_bytes_sr)
        combine_bytes = np.asarray(work.combine_bytes_sr)
        if assignments.ndim != 2 or assignments.shape[0] < 1 or assignments.shape[1] < 1:
            raise ValueError("assignments_re must be a non-empty [ranks, experts] array")
        num_ranks = assignments.shape[0]
        if assignments.shape[1] != self.model.num_experts:
            raise ValueError("assignments_re expert count does not match model")
        if dispatch_bytes.shape != (num_ranks, num_ranks) or combine_bytes.shape != (num_ranks, num_ranks):
            raise ValueError("traffic matrices must be [ranks, ranks] and match assignments_re")

        ready = np.zeros(num_ranks, dtype=np.float64)
        dispatch_ready = np.asarray(self.comm_model.finish_ns(ready, dispatch_bytes), dtype=np.float64)
        compute_ns = np.asarray(self.compute_model.rank_times_ns(assignments), dtype=np.float64)
        if (
            dispatch_ready.shape != (num_ranks,)
            or not np.all(np.isfinite(dispatch_ready))
            or np.any(dispatch_ready < 0.0)
        ):
            raise ValueError("communication model returned invalid dispatch completion times")
        if compute_ns.shape != (num_ranks,) or not np.all(np.isfinite(compute_ns)) or np.any(compute_ns < 0.0):
            raise ValueError("compute model returned invalid rank compute times")
        combine_ready = np.asarray(
            self.comm_model.finish_ns(dispatch_ready + compute_ns, combine_bytes),
            dtype=np.float64,
        )
        if combine_ready.shape != (num_ranks,) or not np.all(np.isfinite(combine_ready)):
            raise ValueError("communication model returned invalid combine completion times")

        return LayerEvaluation(
            latency_ns=float(combine_ready.max()),
            dispatch_ready_ns=dispatch_ready,
            compute_ns=compute_ns,
            combine_ready_ns=combine_ready,
            dispatch_critical_rank=int(np.argmax(dispatch_ready)),
            compute_critical_rank=int(np.argmax(compute_ns)),
            combine_critical_rank=int(np.argmax(combine_ready)),
        )

    def evaluate_layer_work(self, work: MappedLayerWork) -> LayerEvaluation:
        """Evaluate one pre-lowered layer."""
        if work.layer < 0 or work.layer >= self.model.num_layers:
            raise IndexError(f"layer {work.layer} is outside [0, {self.model.num_layers})")
        return self._evaluate_layer_work(work)

    def evaluate_work(self, work: MappedStepWork) -> StepEvaluation:
        """Evaluate all pre-lowered layers under the settled contract."""
        if len(work.layers) != self.model.num_layers:
            raise ValueError("mapped work layer count does not match model")
        evaluations = []
        for index, layer_work in enumerate(work.layers):
            if layer_work.layer != index:
                raise ValueError("mapped layers must be ordered by layer index")
            evaluations.append(self._evaluate_layer_work(layer_work))
        layers = tuple(evaluations)
        total_ns = float(sum(layer.latency_ns for layer in layers))
        return StepEvaluation(total_ns=total_ns, layers=layers)

    def evaluate_layer_for_owners(
        self,
        trace: RoutedStepTrace,
        layer: int,
        owners_l: np.ndarray,
    ) -> LayerEvaluation:
        """Lower and evaluate one layer for candidate owners."""
        return self.evaluate_layer_work(self.lower_layer_for_owners(trace, layer, owners_l))

    def evaluate_layer(
        self,
        trace: RoutedStepTrace,
        placement: ExpertPlacement,
        layer: int,
    ) -> LayerEvaluation:
        """Lower and evaluate one layer for a validated placement."""
        return self.evaluate_layer_work(self.lower_layer(trace, placement, layer))

    def evaluate(self, trace: RoutedStepTrace, placement: ExpertPlacement) -> StepEvaluation:
        """Predict one routed step's MoE-path latency for a placement."""
        return self.evaluate_work(self.lower(trace, placement))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Pure-CPU conversion from optimizer owners to a transfer-ready plan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class PlacementPlan:
    """Single-copy placement plan with explicit current source coordinates."""

    rank_expert_ids: np.ndarray
    source_rank_ids: np.ndarray
    source_slot_ids: np.ndarray
    predicted_mean_ratios: np.ndarray


def owners_from_physical_map(
    current_map: np.ndarray,
    num_ranks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``[layers, ranks, slots]`` placement and ``[layers, experts]`` owners."""
    placement_map = np.asarray(current_map, dtype=np.int64)
    if placement_map.ndim != 2 or 0 in placement_map.shape:
        raise ValueError("current_map must have shape [layers, physical_experts]")
    if not isinstance(num_ranks, int) or isinstance(num_ranks, bool) or num_ranks < 1:
        raise ValueError("num_ranks must be a positive integer")
    num_layers, num_replicas = placement_map.shape
    if num_replicas % num_ranks:
        raise ValueError("Moeving EPLB requires physical experts divisible by the EPLB rank count")
    slots_per_rank = num_replicas // num_ranks
    sorted_map = np.sort(placement_map, axis=1)
    expected = np.broadcast_to(np.arange(num_replicas, dtype=np.int64), sorted_map.shape)
    if not np.array_equal(sorted_map, expected):
        raise ValueError("Moeving EPLB currently supports single-copy placement only; set num_redundant_experts=0.")
    placement = placement_map.reshape(num_layers, num_ranks, slots_per_rank)
    layer_ids = np.broadcast_to(np.arange(num_layers)[:, None, None], placement.shape)
    rank_ids = np.broadcast_to(np.arange(num_ranks)[None, :, None], placement.shape)
    owners = np.empty((num_layers, num_replicas), dtype=np.int64)
    owners[layer_ids, placement] = rank_ids
    return placement, owners


def _target_slots(owners: np.ndarray, num_ranks: int, slots_per_rank: int) -> np.ndarray:
    num_layers = owners.shape[0]
    target = np.empty((num_layers, num_ranks, slots_per_rank), dtype=np.int64)
    for layer in range(num_layers):
        for rank in range(num_ranks):
            owned = np.flatnonzero(owners[layer] == rank)
            if owned.size != slots_per_rank:
                raise ValueError("Moeving optimizer returned an invalid rank capacity")
            target[layer, rank] = owned
    return target


def _align_target_slots(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    aligned = np.full_like(target, -1)
    num_layers, num_ranks, _ = current.shape
    for layer in range(num_layers):
        for rank in range(num_ranks):
            target_set = set(map(int, target[layer, rank]))
            retained: set[int] = set()
            for slot, expert in enumerate(current[layer, rank]):
                if int(expert) in target_set:
                    aligned[layer, rank, slot] = int(expert)
                    retained.add(int(expert))
            empty_slots = np.flatnonzero(aligned[layer, rank] < 0)
            aligned[layer, rank, empty_slots] = sorted(target_set - retained)
    return aligned


def _source_coordinates(current: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_layers, num_ranks, slots_per_rank = current.shape
    num_experts = num_ranks * slots_per_rank
    current_rank = np.empty((num_layers, num_experts), dtype=np.int64)
    current_slot = np.empty((num_layers, num_experts), dtype=np.int64)
    for layer in range(num_layers):
        for rank in range(num_ranks):
            for slot in range(slots_per_rank):
                expert = int(current[layer, rank, slot])
                current_rank[layer, expert] = rank
                current_slot[layer, expert] = slot
    source_rank = np.empty_like(target)
    source_slot = np.empty_like(target)
    for layer in range(num_layers):
        for rank in range(num_ranks):
            for slot in range(slots_per_rank):
                expert = int(target[layer, rank, slot])
                source_rank[layer, rank, slot] = current_rank[layer, expert]
                source_slot[layer, rank, slot] = current_slot[layer, expert]
    return source_rank, source_slot


def _load_imbalance_ratios(
    load_window: np.ndarray,
    owners: np.ndarray,
    num_ranks: int,
) -> np.ndarray:
    loads = np.asarray(load_window, dtype=np.float64)
    if loads.ndim == 2:
        loads = loads[None, ...]
    if loads.ndim != 3 or loads.shape[1:] != owners.shape:
        raise ValueError("Moeving load stats do not match the current placement shape")
    layer_loads = loads.sum(axis=0)
    ratios = np.ones(owners.shape[0], dtype=np.float64)
    for layer in range(owners.shape[0]):
        rank_loads = np.bincount(owners[layer], weights=layer_loads[layer], minlength=num_ranks)
        total = float(rank_loads.sum())
        if total > 0.0:
            ratios[layer] = max(1.0, float(rank_loads.max()) / (total / rank_loads.size))
    return ratios


def build_placement_plan(
    current_map: np.ndarray,
    target_owners: np.ndarray,
    load_window: np.ndarray,
    num_ranks: int,
) -> PlacementPlan:
    """Build a source/slot plan while retaining experts in their current slots."""
    current_placement, _ = owners_from_physical_map(current_map, num_ranks)
    target = np.asarray(target_owners, dtype=np.int64)
    if target.shape != current_placement.reshape(current_placement.shape[0], -1).shape:
        raise ValueError("target owners must match the current placement dimensions")
    if target.min() < 0 or target.max() >= num_ranks:
        raise ValueError("target owners contain an out-of-range rank")
    num_layers, _, slots_per_rank = current_placement.shape
    target_placement = _target_slots(target, num_ranks, slots_per_rank)
    aligned = _align_target_slots(current_placement, target_placement)
    source_rank, source_slot = _source_coordinates(current_placement, aligned)
    target_ratios = _load_imbalance_ratios(load_window, target, num_ranks)
    changed = np.any(aligned != current_placement, axis=(1, 2))
    predicted = np.where(changed, target_ratios, np.nan)
    if not np.all(np.isfinite(aligned)):
        raise ValueError("failed to assign every target slot")
    return PlacementPlan(
        rank_expert_ids=aligned,
        source_rank_ids=source_rank,
        source_slot_ids=source_slot,
        predicted_mean_ratios=predicted,
    )

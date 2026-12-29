# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Pluggable compute and communication operators for the MoEving reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .profile import FlowCommProfile, StairComputeProfile


class ComputeModel(Protocol):
    """Predict per-rank expert compute time from assignment counts."""

    def rank_times_ns(self, counts_re: np.ndarray) -> np.ndarray:
        """Return ``[ranks]`` compute time in nanoseconds for ``[ranks, experts]`` counts."""
        ...


class CommunicationModel(Protocol):
    """Advance rank-ready times through one directed exchange phase."""

    def finish_ns(self, ready_ns: np.ndarray, traffic_bytes_sr: np.ndarray) -> np.ndarray:
        """Return ``[ranks]`` completion times for ``[sender, receiver]`` bytes."""
        ...


@dataclass(frozen=True, slots=True)
class StairComputeModel:
    """Calibrated staircase surrogate for one rank's grouped-expert compute.

    The profile is fitted per Ascend kernel/backend and captures discrete wave
    growth without assuming GPU SM occupancy or Triton tile configuration.
    """

    profile: StairComputeProfile

    def rank_times_ns(self, counts_re: np.ndarray) -> np.ndarray:
        counts = np.asarray(counts_re, dtype=np.float64)
        if counts.ndim != 2 or counts.shape[0] < 1 or counts.shape[1] < 1:
            raise ValueError("counts_re must be a non-empty [ranks, experts] array")
        if not np.all(np.isfinite(counts)) or np.any(counts < 0.0):
            raise ValueError("counts_re must be finite and non-negative")

        profile = self.profile
        active_experts = np.count_nonzero(counts, axis=1)
        tiles = np.ceil(counts / profile.tile_tokens).sum(axis=1)
        waves = np.ceil(tiles / profile.concurrent_tiles)
        total = counts.sum(axis=1)
        compute_ns = (
            profile.base_ns
            + np.maximum(profile.active_expert_ns * active_experts, profile.wave_ns * waves)
            + profile.per_token_ns * total
        )
        return np.where(total > 0.0, compute_ns, 0.0).astype(np.float64, copy=False)


@dataclass(frozen=True, slots=True)
class FlowCommModel:
    """Reference rank-pair flow operator with fixed startup and bandwidth.

    Each nonzero off-diagonal entry is a flow that starts when both endpoints
    are ready and completes after ``startup_ns + bytes / bandwidth``. A rank
    finishes once its ready time and all incoming and outgoing flows complete.
    The reference model intentionally omits shared-link contention; a calibrated
    Ascend operator can replace it through :class:`CommunicationModel`.
    """

    profile: FlowCommProfile

    def finish_ns(self, ready_ns: np.ndarray, traffic_bytes_sr: np.ndarray) -> np.ndarray:
        ready = np.asarray(ready_ns, dtype=np.float64)
        traffic = np.asarray(traffic_bytes_sr, dtype=np.float64)
        if ready.ndim != 1 or ready.shape[0] < 1:
            raise ValueError("ready_ns must be a non-empty [ranks] array")
        if traffic.shape != (ready.shape[0], ready.shape[0]):
            raise ValueError("traffic_bytes_sr must be square and match ready_ns")
        if not np.all(np.isfinite(ready)) or np.any(ready < 0.0):
            raise ValueError("ready_ns must be finite and non-negative")
        if not np.all(np.isfinite(traffic)) or np.any(traffic < 0.0):
            raise ValueError("traffic_bytes_sr must be finite and non-negative")

        active = traffic > 0.0
        np.fill_diagonal(active, False)
        if not bool(active.any()):
            return ready.copy()
        profile = self.profile
        flow_finish = (
            np.maximum(ready[:, None], ready[None, :])
            + profile.startup_ns
            + traffic / profile.bandwidth_bytes_per_ns
        )
        masked = np.where(active, flow_finish, 0.0)
        outgoing = masked.max(axis=1)
        incoming = masked.max(axis=0)
        return np.maximum.reduce([ready, outgoing, incoming]).astype(np.float64, copy=False)

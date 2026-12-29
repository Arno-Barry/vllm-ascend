# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Model, routed-workload, and placement types for the MoEving reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class MoEModelSpec:
    """Model shape consumed by the Phase-1 evaluator.

    Kernel tile geometry and platform parameters belong to a platform profile;
    this type only carries the model properties needed by workload lowering and
    payload sizing.
    """

    num_layers: int
    num_experts: int
    top_k: int
    hidden_size: int
    activation_dtype_bytes: int = 2
    output_dtype_bytes: int = 2

    def __post_init__(self) -> None:
        for name in (
            "num_layers",
            "num_experts",
            "top_k",
            "hidden_size",
            "activation_dtype_bytes",
            "output_dtype_bytes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"MoEModelSpec.{name} must be a positive integer")
        if self.top_k > self.num_experts:
            raise ValueError("MoEModelSpec.top_k must not exceed num_experts")

    @property
    def dispatch_row_bytes(self) -> int:
        """Payload bytes sent per token-to-destination row."""
        return self.hidden_size * self.activation_dtype_bytes

    @property
    def combine_row_bytes(self) -> int:
        """Payload bytes returned per destination-to-home row."""
        return self.hidden_size * self.output_dtype_bytes


class RoutedStepTrace:
    """One routed decode step: logical top-k expert ids per token per layer.

    ``routes_lxk`` has shape ``[layers, tokens, top_k]`` with distinct expert
    ids inside each ``(layer, token)`` row. ``home_x`` gives each token's source
    rank. The default assigns contiguous token blocks across ranks and therefore
    requires ``tokens`` to be divisible by ``world_size``.
    """

    __slots__ = ("home_x", "num_experts", "num_layers", "num_tokens", "routes_lxk", "top_k", "world_size")

    def __init__(
        self,
        routes_lxk: np.ndarray,
        *,
        num_experts: int,
        world_size: int,
        home_x: np.ndarray | None = None,
    ) -> None:
        raw_routes = np.asarray(routes_lxk)
        if not np.issubdtype(raw_routes.dtype, np.integer):
            raise ValueError("routes_lxk must contain integers")
        routes = np.ascontiguousarray(raw_routes, dtype=np.int64)
        if routes.ndim != 3:
            raise ValueError("routes_lxk must have shape [layers, tokens, top_k]")
        layers, tokens, top_k = routes.shape
        if layers == 0 or tokens == 0 or top_k == 0:
            raise ValueError("routes_lxk cannot be empty")
        if num_experts <= 0 or world_size <= 0:
            raise ValueError("num_experts and world_size must be positive")
        if routes.min() < 0 or routes.max() >= num_experts:
            raise ValueError("routes_lxk contains an out-of-range expert id")
        if top_k > 1:
            ordered = np.sort(routes, axis=2)
            if bool((np.diff(ordered, axis=2) == 0).any()):
                raise ValueError("routes_lxk contains duplicate top-k ids in a row")
        if home_x is None:
            if tokens % world_size:
                raise ValueError("default block-contiguous homes require tokens divisible by world_size")
            home = np.repeat(np.arange(world_size, dtype=np.int64), tokens // world_size)
        else:
            raw_home = np.asarray(home_x)
            if not np.issubdtype(raw_home.dtype, np.integer):
                raise ValueError("home_x must contain integers")
            home = np.ascontiguousarray(raw_home, dtype=np.int64)
            if home.shape != (tokens,):
                raise ValueError("home_x must have one source rank per token")
            if home.min() < 0 or home.max() >= world_size:
                raise ValueError("home_x contains an out-of-range rank")

        self.routes_lxk = routes
        self.home_x = home
        self.num_experts = int(num_experts)
        self.world_size = int(world_size)
        self.num_layers = layers
        self.num_tokens = tokens
        self.top_k = top_k


class ExpertPlacement:
    """Single-copy equal-capacity placement: ``owners[layer, expert]`` is a rank."""

    __slots__ = ("num_experts", "num_layers", "num_ranks", "owners")

    def __init__(self, owners: np.ndarray, *, num_ranks: int) -> None:
        raw_owners = np.asarray(owners)
        if not np.issubdtype(raw_owners.dtype, np.integer):
            raise ValueError("owners must contain integers")
        placement = np.ascontiguousarray(raw_owners, dtype=np.int64)
        if placement.ndim != 2 or placement.shape[0] == 0 or placement.shape[1] == 0:
            raise ValueError("owners must be a non-empty [layers, experts] array")
        if num_ranks <= 0:
            raise ValueError("num_ranks must be positive")
        num_layers, num_experts = placement.shape
        if num_experts % num_ranks:
            raise ValueError("single-copy equal-capacity placement requires num_experts divisible by num_ranks")
        if placement.min() < 0 or placement.max() >= num_ranks:
            raise ValueError("owners contains an out-of-range rank")
        expected = num_experts // num_ranks
        for row in placement:
            if np.any(np.bincount(row, minlength=num_ranks) != expected):
                raise ValueError("every rank must own the same number of experts in every layer")

        self.owners = placement
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.num_ranks = num_ranks

    @classmethod
    def block(cls, num_layers: int, num_experts: int, num_ranks: int) -> ExpertPlacement:
        """Contiguous expert blocks, one block per rank."""
        if num_layers < 1 or num_experts < 1 or num_ranks < 1:
            raise ValueError("num_layers, num_experts, and num_ranks must be positive")
        if num_experts % num_ranks:
            raise ValueError("block placement requires num_experts divisible by num_ranks")
        owners = np.arange(num_experts, dtype=np.int64) // (num_experts // num_ranks)
        return cls(np.tile(owners, (num_layers, 1)), num_ranks=num_ranks)

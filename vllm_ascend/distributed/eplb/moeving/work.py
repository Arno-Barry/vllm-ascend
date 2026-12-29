# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Mapping-dependent workload descriptors for the MoEving reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class MappedLayerWork:
    """One layer's assignment counts and directed payload matrices.

    ``dispatch_bytes_sr`` and ``combine_bytes_sr`` use explicit sender/receiver
    axes. The reference lowering coalesces each token's dispatch rows per
    destination rank and makes Combine the exact transpose; an Ascend backend
    with different send semantics can supply its own lowering later.
    """

    layer: int
    assignments_re: np.ndarray
    dispatch_bytes_sr: np.ndarray
    combine_bytes_sr: np.ndarray


@dataclass(frozen=True, slots=True)
class MappedStepWork:
    """All mapped layers for one routed step."""

    layers: tuple[MappedLayerWork, ...]

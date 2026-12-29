# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""JSON-backed platform profiles for the MoEving CPU reference."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MOEVING_PROFILE_SCHEMA = "moeving-profile-v1"


def _require_finite_nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_positive_float(value: object, name: str) -> float:
    result = _require_finite_nonnegative(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _check_keys(
    data: Mapping[str, Any],
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    name: str,
) -> None:
    missing = sorted(required - set(data))
    unsupported = sorted(set(data) - required - optional)
    if missing or unsupported:
        details = []
        if missing:
            details.append(f"missing keys {missing}")
        if unsupported:
            details.append(f"unsupported keys {unsupported}")
        raise ValueError(f"{name} has {'; '.join(details)}")


@dataclass(frozen=True, slots=True)
class StairComputeProfile:
    """Calibration fields for the reference discrete-wave compute surrogate.

    The reference time for a rank with ``total`` assignments, ``active``
    experts, and ``tiles`` padded expert tiles is

        base_ns + max(active_expert_ns * active, wave_ns * ceil(tiles / concurrent_tiles))
                + per_token_ns * total

    An idle rank returns zero. This is a calibratable surrogate, not the GPU
    CTA-wave formula from the paper.
    """

    base_ns: float
    tile_tokens: int
    concurrent_tiles: int
    wave_ns: float
    active_expert_ns: float = 0.0
    per_token_ns: float = 0.0

    def __post_init__(self) -> None:
        _require_finite_nonnegative(self.base_ns, "compute.base_ns")
        _require_positive_int(self.tile_tokens, "compute.tile_tokens")
        _require_positive_int(self.concurrent_tiles, "compute.concurrent_tiles")
        _require_finite_nonnegative(self.wave_ns, "compute.wave_ns")
        _require_finite_nonnegative(self.active_expert_ns, "compute.active_expert_ns")
        _require_finite_nonnegative(self.per_token_ns, "compute.per_token_ns")


@dataclass(frozen=True, slots=True)
class FlowCommProfile:
    """Calibration fields for the reference startup-plus-bandwidth flow model."""

    startup_ns: float
    bandwidth_bytes_per_ns: float

    def __post_init__(self) -> None:
        _require_finite_nonnegative(self.startup_ns, "comm.startup_ns")
        _require_positive_float(self.bandwidth_bytes_per_ns, "comm.bandwidth_bytes_per_ns")


@dataclass(frozen=True, slots=True)
class MoevingPlatformProfile:
    """Calibrated compute and communication parameters for one serving regime."""

    name: str
    hardware: str
    moe_backend: str
    compute: StairComputeProfile
    comm: FlowCommProfile

    def __post_init__(self) -> None:
        for name in ("name", "hardware", "moe_backend"):
            _require_nonempty_str(getattr(self, name), f"profile.{name}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MoevingPlatformProfile:
        """Parse a strict ``moeving-profile-v1`` mapping."""
        raw = _require_mapping(data, "profile")
        _check_keys(
            raw,
            required=frozenset({"schema", "name", "hardware", "moe_backend", "compute", "comm"}),
            name="profile",
        )
        if raw["schema"] != MOEVING_PROFILE_SCHEMA:
            raise ValueError(f"unsupported profile schema {raw['schema']!r}")
        compute_data = _require_mapping(raw["compute"], "profile.compute")
        _check_keys(
            compute_data,
            required=frozenset({"base_ns", "tile_tokens", "concurrent_tiles", "wave_ns"}),
            optional=frozenset({"active_expert_ns", "per_token_ns"}),
            name="profile.compute",
        )
        comm_data = _require_mapping(raw["comm"], "profile.comm")
        _check_keys(
            comm_data,
            required=frozenset({"startup_ns", "bandwidth_bytes_per_ns"}),
            name="profile.comm",
        )
        return cls(
            name=_require_nonempty_str(raw["name"], "profile.name"),
            hardware=_require_nonempty_str(raw["hardware"], "profile.hardware"),
            moe_backend=_require_nonempty_str(raw["moe_backend"], "profile.moe_backend"),
            compute=StairComputeProfile(
                base_ns=_require_finite_nonnegative(compute_data["base_ns"], "compute.base_ns"),
                tile_tokens=_require_positive_int(compute_data["tile_tokens"], "compute.tile_tokens"),
                concurrent_tiles=_require_positive_int(
                    compute_data["concurrent_tiles"], "compute.concurrent_tiles"
                ),
                wave_ns=_require_finite_nonnegative(compute_data["wave_ns"], "compute.wave_ns"),
                active_expert_ns=_require_finite_nonnegative(
                    compute_data.get("active_expert_ns", 0.0), "compute.active_expert_ns"
                ),
                per_token_ns=_require_finite_nonnegative(
                    compute_data.get("per_token_ns", 0.0), "compute.per_token_ns"
                ),
            ),
            comm=FlowCommProfile(
                startup_ns=_require_finite_nonnegative(comm_data["startup_ns"], "comm.startup_ns"),
                bandwidth_bytes_per_ns=_require_positive_float(
                    comm_data["bandwidth_bytes_per_ns"], "comm.bandwidth_bytes_per_ns"
                ),
            ),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> MoevingPlatformProfile:
        """Load a profile from a JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "schema": MOEVING_PROFILE_SCHEMA,
            "name": self.name,
            "hardware": self.hardware,
            "moe_backend": self.moe_backend,
            "compute": {
                "base_ns": self.compute.base_ns,
                "tile_tokens": self.compute.tile_tokens,
                "concurrent_tiles": self.compute.concurrent_tiles,
                "wave_ns": self.compute.wave_ns,
                "active_expert_ns": self.compute.active_expert_ns,
                "per_token_ns": self.compute.per_token_ns,
            },
            "comm": {
                "startup_ns": self.comm.startup_ns,
                "bandwidth_bytes_per_ns": self.comm.bandwidth_bytes_per_ns,
            },
        }

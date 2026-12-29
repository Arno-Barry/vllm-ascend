#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Fit a moeving-profile-v1 JSON file from A3 calibration measurements.

Input JSON::

    {
      "compute_samples": [
        {"expert_counts": [n0, n1, ...], "latency_ns": 1234.0}
      ],
      "comm_samples": [
        {"bytes_per_flow": 32768, "latency_ns": 456.0}
      ]
    }

``compute_samples`` are rank-local expert histograms and the corresponding
single-rank compute time. ``comm_samples`` are uniform all-to-all flow sizes
and phase completion times. This tool fits the Phase-1 staircase and
startup-plus-bandwidth surrogate; it is not a physical characterization of
every Ascend kernel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

PROFILE_SCHEMA = "moeving-profile-v1"


def _positive_int_list(value: str, name: str) -> list[int]:
    values = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        parsed = int(item)
        if parsed < 1:
            raise ValueError(f"{name} values must be positive integers")
        values.append(parsed)
    if not values:
        raise ValueError(f"{name} must contain at least one integer")
    return values


def _validate_compute_samples(raw: Any) -> tuple[list[np.ndarray], np.ndarray]:
    if not isinstance(raw, list):
        raise ValueError("compute_samples must be a list")
    if len(raw) < 4:
        raise ValueError("compute_samples needs at least four samples for the four compute parameters")
    histograms: list[np.ndarray] = []
    latencies: list[float] = []
    for index, sample in enumerate(raw):
        if not isinstance(sample, dict):
            raise ValueError(f"compute_samples[{index}] must be an object")
        counts = sample.get("expert_counts")
        if not isinstance(counts, list) or not counts:
            raise ValueError(f"compute_samples[{index}].expert_counts must be a non-empty list")
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in counts):
            raise ValueError(f"compute_samples[{index}].expert_counts must contain non-negative integers")
        latency = sample.get("latency_ns")
        if isinstance(latency, bool) or not isinstance(latency, (int, float)):
            raise ValueError(f"compute_samples[{index}].latency_ns must be a number")
        latency = float(latency)
        if not np.isfinite(latency) or latency < 0.0:
            raise ValueError(f"compute_samples[{index}].latency_ns must be finite and non-negative")
        histograms.append(np.asarray(counts, dtype=np.float64))
        latencies.append(latency)
    return histograms, np.asarray(latencies, dtype=np.float64)


def _validate_comm_samples(raw: Any) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(raw, list):
        raise ValueError("comm_samples must be a list")
    if len(raw) < 2:
        raise ValueError("comm_samples needs at least two samples")
    sizes: list[float] = []
    latencies: list[float] = []
    for index, sample in enumerate(raw):
        if not isinstance(sample, dict):
            raise ValueError(f"comm_samples[{index}] must be an object")
        size = sample.get("bytes_per_flow")
        latency = sample.get("latency_ns")
        for name, value in (("bytes_per_flow", size), ("latency_ns", latency)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"comm_samples[{index}].{name} must be a number")
        size = float(size)
        latency = float(latency)
        if not np.isfinite(size) or size < 0.0:
            raise ValueError(f"comm_samples[{index}].bytes_per_flow must be finite and non-negative")
        if not np.isfinite(latency) or latency < 0.0:
            raise ValueError(f"comm_samples[{index}].latency_ns must be finite and non-negative")
        sizes.append(size)
        latencies.append(latency)
    return np.asarray(sizes, dtype=np.float64), np.asarray(latencies, dtype=np.float64)


def _compute_features(
    histograms: list[np.ndarray],
    tile_tokens: int,
    concurrent_tiles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    active = []
    waves = []
    total = []
    for counts in histograms:
        tiles = int(np.ceil(counts / tile_tokens).sum())
        active.append(int(np.count_nonzero(counts)))
        waves.append(int(np.ceil(tiles / concurrent_tiles)))
        total.append(float(counts.sum()))
    return (
        np.asarray(active, dtype=np.float64),
        np.asarray(waves, dtype=np.float64),
        np.asarray(total, dtype=np.float64),
    )


def _predict_compute(
    theta: np.ndarray,
    active: np.ndarray,
    waves: np.ndarray,
    total: np.ndarray,
) -> np.ndarray:
    base_ns, wave_ns, active_expert_ns, per_token_ns = theta
    prediction = (
        base_ns
        + np.maximum(active_expert_ns * active, wave_ns * waves)
        + per_token_ns * total
    )
    return np.where(total > 0.0, prediction, 0.0)


def _fit_compute_for_layout(
    histograms: list[np.ndarray],
    latencies: np.ndarray,
    tile_tokens: int,
    concurrent_tiles: int,
) -> dict[str, Any]:
    try:
        from scipy.optimize import least_squares
    except ImportError as error:
        raise RuntimeError("fit_profile.py requires scipy for compute fitting; install scipy") from error

    active, waves, total = _compute_features(histograms, tile_tokens, concurrent_tiles)
    positive = latencies[latencies > 0.0]
    if positive.size == 0:
        raise ValueError("compute_samples need at least one positive latency")
    base_guess = float(positive.min()) * 0.25
    wave_guess = float(np.median(positive / np.maximum(waves[latencies > 0.0], 1.0)))
    active_guess = float(np.median(positive / np.maximum(active[latencies > 0.0], 1.0)))
    starts = [
        np.asarray([base_guess, max(wave_guess, 0.0), max(active_guess, 0.0), 0.0], dtype=np.float64),
        np.asarray([0.0, max(wave_guess, 0.0), 0.0, 0.0], dtype=np.float64),
    ]

    def residual(theta: np.ndarray) -> np.ndarray:
        prediction = _predict_compute(theta, active, waves, total)
        return (prediction - latencies) / np.maximum(latencies, 1.0)

    best_result = None
    for start in starts:
        result = least_squares(
            residual,
            x0=start,
            bounds=(0.0, np.inf),
            x_scale="jac",
            loss="soft_l1",
            f_scale=0.1,
            max_nfev=5000,
        )
        if best_result is None or result.cost < best_result.cost:
            best_result = result
    assert best_result is not None
    theta = best_result.x
    relative_error = residual(theta)
    return {
        "base_ns": float(theta[0]),
        "tile_tokens": int(tile_tokens),
        "concurrent_tiles": int(concurrent_tiles),
        "wave_ns": float(theta[1]),
        "active_expert_ns": float(theta[2]),
        "per_token_ns": float(theta[3]),
        "relative_rmse": float(np.sqrt(np.mean(relative_error**2))),
        "max_relative_error": float(np.max(np.abs(relative_error))),
    }


def fit_compute(measurements: dict[str, Any]) -> dict[str, Any]:
    """Fit the compute profile over the requested grid."""
    histograms, latencies = _validate_compute_samples(measurements.get("compute_samples"))
    tile_values = measurements.get("tile_tokens_grid", [64, 128, 256])
    concurrent_values = measurements.get("concurrent_tiles_grid", [4, 8, 16])
    if not isinstance(tile_values, list) or not tile_values:
        raise ValueError("tile_tokens_grid must be a non-empty list")
    if not isinstance(concurrent_values, list) or not concurrent_values:
        raise ValueError("concurrent_tiles_grid must be a non-empty list")
    best: dict[str, Any] | None = None
    for tile_tokens in tile_values:
        for concurrent_tiles in concurrent_values:
            if isinstance(tile_tokens, bool) or not isinstance(tile_tokens, int) or tile_tokens < 1:
                raise ValueError("tile_tokens_grid values must be positive integers")
            if isinstance(concurrent_tiles, bool) or not isinstance(concurrent_tiles, int) or concurrent_tiles < 1:
                raise ValueError("concurrent_tiles_grid values must be positive integers")
            candidate = _fit_compute_for_layout(
                histograms,
                latencies,
                tile_tokens,
                concurrent_tiles,
            )
            if best is None or candidate["relative_rmse"] < best["relative_rmse"]:
                best = candidate
    assert best is not None
    return best


def fit_comm(measurements: dict[str, Any]) -> dict[str, Any]:
    """Fit startup_ns and bandwidth_bytes_per_ns by non-negative linear least squares."""
    sizes, latencies = _validate_comm_samples(measurements.get("comm_samples"))
    if np.unique(sizes).size < 2:
        raise ValueError("comm_samples must contain at least two distinct bytes_per_flow values")
    design = np.column_stack([np.ones_like(sizes), sizes])
    theta, *_ = np.linalg.lstsq(design, latencies, rcond=None)
    if theta[0] >= 0.0:
        startup_ns = float(theta[0])
        slope = float(theta[1])
    else:
        startup_ns = 0.0
        slope = float(np.dot(sizes, latencies) / np.dot(sizes, sizes))
    if slope <= 0.0:
        raise ValueError("comm fit failed: bytes_per_flow and latency do not have a positive slope")
    bandwidth_bytes_per_ns = 1.0 / slope
    prediction = startup_ns + sizes / bandwidth_bytes_per_ns
    relative_error = (prediction - latencies) / np.maximum(latencies, 1.0)
    return {
        "startup_ns": startup_ns,
        "bandwidth_bytes_per_ns": bandwidth_bytes_per_ns,
        "relative_rmse": float(np.sqrt(np.mean(relative_error**2))),
        "max_relative_error": float(np.max(np.abs(relative_error))),
    }


def build_profile(
    measurements: dict[str, Any],
    *,
    name: str,
    hardware: str,
    moe_backend: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit both operators and return a schema-valid profile mapping."""
    compute = fit_compute(measurements)
    comm = fit_comm(measurements)
    profile = {
        "schema": PROFILE_SCHEMA,
        "name": name,
        "hardware": hardware,
        "moe_backend": moe_backend,
        "compute": {
            "base_ns": compute["base_ns"],
            "tile_tokens": compute["tile_tokens"],
            "concurrent_tiles": compute["concurrent_tiles"],
            "wave_ns": compute["wave_ns"],
            "active_expert_ns": compute["active_expert_ns"],
            "per_token_ns": compute["per_token_ns"],
        },
        "comm": {
            "startup_ns": comm["startup_ns"],
            "bandwidth_bytes_per_ns": comm["bandwidth_bytes_per_ns"],
        },
    }
    report = {
        "schema": "moeving-fit-report-v1",
        "compute": compute,
        "comm": comm,
    }
    return profile, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Profile name")
    parser.add_argument("--hardware", default="Ascend910_93")
    parser.add_argument("--moe-backend", default="MC2")
    parser.add_argument("--tile-tokens", default="64,128,256", help="Comma-separated tile token grid")
    parser.add_argument("--concurrent-tiles", default="4,8,16", help="Comma-separated concurrent tile grid")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    measurements = json.loads(args.measurements.read_text(encoding="utf-8-sig"))
    if not isinstance(measurements, dict):
        raise ValueError("measurements JSON must be an object")
    if measurements.get("synthetic") is True:
        print("WARNING: measurements are marked synthetic; the fitted profile is not A3 calibration.")
    measurements["tile_tokens_grid"] = _positive_int_list(args.tile_tokens, "tile-tokens")
    measurements["concurrent_tiles_grid"] = _positive_int_list(args.concurrent_tiles, "concurrent-tiles")
    profile, report = build_profile(
        measurements,
        name=args.name,
        hardware=args.hardware,
        moe_backend=args.moe_backend,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    compute, comm = report["compute"], report["comm"]
    print(
        f"wrote {args.output}: tile_tokens={compute['tile_tokens']} "
        f"concurrent_tiles={compute['concurrent_tiles']} "
        f"compute_rel_rmse={compute['relative_rmse']:.4f} "
        f"comm_rel_rmse={comm['relative_rmse']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

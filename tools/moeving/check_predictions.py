#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Check whether evaluator placement predictions rank measured A3 latencies.

The preferred measured source is ``vllm bench serve --save-result`` JSON files
named after each candidate. The measured metric defaults to ``mean_tpot_ms``
and is end-to-end; the evaluator predicts the MoE path, so this gate checks
ranking only, not absolute latency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based ranks with ties receiving their average rank."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    order = np.argsort(flat, kind="mergesort")
    sorted_values = flat[order]
    ranks = np.empty(flat.size, dtype=np.float64)
    index = 0
    while index < flat.size:
        end = index + 1
        while end < flat.size and sorted_values[end] == sorted_values[index]:
            end += 1
        ranks[order[index:end]] = (index + end - 1) / 2.0 + 1.0
        index = end
    return ranks


def spearman_rank_correlation(predicted: np.ndarray, measured: np.ndarray) -> float:
    """Compute Spearman rank correlation using tie-averaged ranks."""
    predicted_ranks = average_ranks(predicted)
    measured_ranks = average_ranks(measured)
    if predicted_ranks.size < 2:
        return float("nan")
    predicted_std = float(np.std(predicted_ranks))
    measured_std = float(np.std(measured_ranks))
    if predicted_std == 0.0 or measured_std == 0.0:
        return float("nan")
    return float(np.corrcoef(predicted_ranks, measured_ranks)[0, 1])


def _load_result_metric(path: Path, metric: str) -> float:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        if not payload:
            raise ValueError(f"{path} is an empty result list")
        payload = payload[-1]
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    value = payload.get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} has no numeric {metric!r} field")
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{path} has invalid {metric!r}: {value}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--metric", default="mean_tpot_ms")
    parser.add_argument("--measurements", type=Path, default=None)
    parser.add_argument("--min-spearman", type=float, default=0.9)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if (args.results_dir is None) == (args.measurements is None):
        parser.error("provide exactly one of --results-dir and --measurements")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    candidates = manifest.get("candidates")
    if not isinstance(candidates, list) or len(candidates) < 3:
        raise ValueError("manifest must contain at least three candidates")

    if args.measurements is not None:
        raw_measurements = json.loads(args.measurements.read_text(encoding="utf-8-sig"))
        if not isinstance(raw_measurements, dict):
            raise ValueError("--measurements must be a JSON object mapping candidate name to latency")
        measured_map = {str(name): float(value) for name, value in raw_measurements.items()}
    else:
        assert args.results_dir is not None
        measured_map = {}
        for candidate in candidates:
            name = str(candidate["name"])
            measured_map[name] = _load_result_metric(args.results_dir / f"{name}.json", args.metric)

    names: list[str] = []
    predicted: list[float] = []
    measured: list[float] = []
    for candidate in candidates:
        name = str(candidate["name"])
        if name not in measured_map:
            raise ValueError(f"missing measurement for candidate {name!r}")
        names.append(name)
        predicted.append(float(candidate["predicted_ns"]))
        measured.append(measured_map[name])

    predicted_array = np.asarray(predicted, dtype=np.float64)
    measured_array = np.asarray(measured, dtype=np.float64)
    correlation = spearman_rank_correlation(predicted_array, measured_array)
    predicted_ranks = average_ranks(predicted_array)
    measured_ranks = average_ranks(measured_array)
    order = np.argsort(-predicted_array, kind="mergesort")
    rows = [
        {
            "name": names[index],
            "predicted_ns": predicted[index],
            "measured": measured[index],
            "predicted_rank": float(predicted_ranks[index]),
            "measured_rank": float(measured_ranks[index]),
        }
        for index in order.tolist()
    ]
    print(f"{'name':<16} {'predicted_ns':>14} {'measured':>14} {'pred_rank':>10} {'meas_rank':>10}")
    for row in rows:
        print(
            f"{row['name']:<16} {row['predicted_ns']:>14.3f} {row['measured']:>14.4f} "
            f"{row['predicted_rank']:>10.2f} {row['measured_rank']:>10.2f}"
        )
    print(f"spearman={correlation:.4f} threshold={args.min_spearman:.4f}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "schema": "moeving-prediction-check-v1",
                    "metric": args.metric if args.results_dir is not None else "measurements",
                    "spearman": correlation,
                    "min_spearman": args.min_spearman,
                    "rows": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    if not np.isfinite(correlation) or correlation < args.min_spearman:
        print("GATE FAILED: do not use this profile for online placement decisions.")
        return 1
    print("GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Build static EPLB placement snapshots and evaluator predictions for A/B tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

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
from vllm_ascend.distributed.eplb.placement import write_placement_snapshot


def _load_trace(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        with np.load(path, allow_pickle=False) as data:
            if "routes_lxk" not in data:
                raise ValueError("trace archive must contain routes_lxk")
            routes = np.array(data["routes_lxk"], copy=True)
            home_x = np.array(data["home_x"], copy=True) if "home_x" in data else None
    except (OSError, ValueError) as error:
        raise ValueError(f"failed to load trace {path}: {error}") from error
    return routes, home_x


def _predict_ns(
    evaluator: MoevingEvaluator,
    trace: RoutedStepTrace,
    mapping: np.ndarray,
    num_ranks: int,
) -> float:
    _, owners = owners_from_physical_map(mapping, num_ranks)
    placement = ExpertPlacement(owners, num_ranks=num_ranks)
    return evaluator.evaluate(trace, placement).total_ns


def _write_snapshot(path: Path, mapping: np.ndarray, num_ranks: int, num_experts: int) -> None:
    snapshot = {
        "version": 1,
        "ep_size": num_ranks,
        "target": {
            "num_logical_experts": num_experts,
            "num_redundant_experts": 0,
            "physical_to_logical_map": mapping.astype(int).tolist(),
        },
    }
    write_placement_snapshot(path, snapshot)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--num-experts", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True, help="EPLB rank count")
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-evaluations", type=int, default=4096)
    parser.add_argument("--activation-dtype-bytes", type=int, default=2)
    parser.add_argument("--output-dtype-bytes", type=int, default=2)
    args = parser.parse_args()

    if args.num_experts < 1 or args.world_size < 1 or args.hidden_size < 1:
        parser.error("--num-experts, --world-size, and --hidden-size must be positive")
    if args.num_experts % args.world_size:
        parser.error("--num-experts must be divisible by --world-size")
    if args.random_count < 0:
        parser.error("--random-count cannot be negative")

    routes, home_x = _load_trace(args.trace)
    trace = RoutedStepTrace(
        routes,
        num_experts=args.num_experts,
        world_size=args.world_size,
        home_x=home_x,
    )
    profile = MoevingPlatformProfile.from_json(args.profile)
    model = MoEModelSpec(
        num_layers=trace.num_layers,
        num_experts=args.num_experts,
        top_k=trace.top_k,
        hidden_size=args.hidden_size,
        activation_dtype_bytes=args.activation_dtype_bytes,
        output_dtype_bytes=args.output_dtype_bytes,
    )
    evaluator = MoevingEvaluator.from_profile(model, profile)
    num_layers = trace.num_layers
    slots_per_rank = args.num_experts // args.world_size

    default_mapping = np.tile(np.arange(args.num_experts, dtype=np.int64), (num_layers, 1))
    _, initial_owners = owners_from_physical_map(default_mapping, args.world_size)
    result = optimize(
        evaluator,
        trace,
        ExpertPlacement(initial_owners, num_ranks=args.world_size),
        config=SearchConfig(max_evaluations=args.max_evaluations),
    )
    optimized_plan = build_placement_plan(
        default_mapping,
        result.placement.owners,
        np.zeros((1, num_layers, args.num_experts), dtype=np.float64),
        args.world_size,
    )
    optimized_mapping = optimized_plan.rank_expert_ids.reshape(num_layers, args.num_experts)

    mappings: list[tuple[str, np.ndarray]] = [
        ("default", default_mapping),
        ("moeving", optimized_mapping),
    ]
    rng = np.random.default_rng(args.seed)
    for index in range(args.random_count):
        random_mapping = np.stack(
            [rng.permutation(args.num_experts).astype(np.int64) for _ in range(num_layers)]
        )
        mappings.append((f"random_{index}", random_mapping))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    placements_dir = args.output_dir / "placements"
    placements_dir.mkdir(parents=True, exist_ok=True)
    candidates = []
    for name, mapping in mappings:
        snapshot_path = placements_dir / f"{name}.json"
        _write_snapshot(snapshot_path, mapping, args.world_size, args.num_experts)
        predicted_ns = _predict_ns(evaluator, trace, mapping, args.world_size)
        candidates.append(
            {
                "name": name,
                "snapshot": str(snapshot_path.relative_to(args.output_dir)),
                "predicted_ns": predicted_ns,
            }
        )
        print(f"{name}: predicted_ns={predicted_ns:.3f} snapshot={snapshot_path}")

    manifest = {
        "schema": "moeving-candidates-v1",
        "trace": str(args.trace),
        "profile": str(args.profile),
        "world_size": args.world_size,
        "num_experts": args.num_experts,
        "hidden_size": args.hidden_size,
        "slots_per_rank": slots_per_rank,
        "candidates": candidates,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path} with {len(candidates)} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

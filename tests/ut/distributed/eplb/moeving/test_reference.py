# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
import unittest
from pathlib import Path

import numpy as np

from vllm_ascend.distributed.eplb.moeving import (
    ExpertPlacement,
    FlowCommProfile,
    MoEModelSpec,
    MoevingEvaluator,
    MoevingPlatformProfile,
    RoutedStepTrace,
    SearchConfig,
    StairComputeProfile,
    optimize,
)


def _profile(
    *,
    base_ns: float = 0.0,
    tile_tokens: int = 2,
    concurrent_tiles: int = 1,
    wave_ns: float = 10.0,
    startup_ns: float = 0.0,
    bandwidth_bytes_per_ns: float = 1_000_000_000.0,
) -> MoevingPlatformProfile:
    return MoevingPlatformProfile(
        name="test-profile",
        hardware="test-hardware",
        moe_backend="test-backend",
        compute=StairComputeProfile(
            base_ns=base_ns,
            tile_tokens=tile_tokens,
            concurrent_tiles=concurrent_tiles,
            wave_ns=wave_ns,
        ),
        comm=FlowCommProfile(
            startup_ns=startup_ns,
            bandwidth_bytes_per_ns=bandwidth_bytes_per_ns,
        ),
    )


class TestMoevingReference(unittest.TestCase):
    def _lowering_fixture(self) -> tuple[MoEModelSpec, RoutedStepTrace, ExpertPlacement]:
        model = MoEModelSpec(num_layers=1, num_experts=4, top_k=2, hidden_size=8)
        routes = np.array([[[0, 1], [0, 2], [2, 3], [0, 3]]], dtype=np.int64)
        trace = RoutedStepTrace(
            routes,
            num_experts=4,
            world_size=2,
            home_x=np.array([0, 0, 0, 1]),
        )
        placement = ExpertPlacement([[0, 0, 1, 1]], num_ranks=2)
        return model, trace, placement

    def test_trace_and_placement_validation(self):
        cases = [
            (
                lambda: RoutedStepTrace(np.array([[[0, 0]]], dtype=np.int64), num_experts=2, world_size=1),
                "duplicate top-k",
            ),
            (
                lambda: RoutedStepTrace(np.array([[[0]]] * 3, dtype=np.int64), num_experts=2, world_size=2),
                "divisible by world_size",
            ),
            (
                lambda: ExpertPlacement(np.array([[0, 0, 0, 1]], dtype=np.int64), num_ranks=2),
                "same number of experts",
            ),
        ]
        for factory, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    factory()

    def test_lowering_coalesces_destinations_and_builds_combine_traffic(self):
        model, trace, placement = self._lowering_fixture()
        evaluator = MoevingEvaluator.from_profile(model, _profile())
        work = evaluator.lower(trace, placement)
        self.assertEqual(len(work.layers), 1)
        layer = work.layers[0]

        np.testing.assert_array_equal(
            layer.assignments_re,
            np.array([[3, 1, 0, 0], [0, 0, 2, 2]], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            layer.dispatch_bytes_sr,
            np.array([[32, 32], [16, 16]], dtype=np.int64),
        )
        np.testing.assert_array_equal(
            layer.combine_bytes_sr,
            np.array([[32, 16], [32, 16]], dtype=np.int64),
        )

    def test_evaluator_matches_hand_computed_times(self):
        model, trace, placement = self._lowering_fixture()
        profile = _profile(
            base_ns=10.0,
            tile_tokens=2,
            concurrent_tiles=2,
            wave_ns=5.0,
            startup_ns=3.0,
            bandwidth_bytes_per_ns=8.0,
        )
        evaluator = MoevingEvaluator.from_profile(model, profile)
        step = evaluator.evaluate(trace, placement)
        layer = step.layers[0]

        np.testing.assert_allclose(layer.compute_ns, np.array([20.0, 15.0]))
        np.testing.assert_allclose(layer.dispatch_ready_ns, np.array([7.0, 7.0]))
        np.testing.assert_allclose(layer.combine_ready_ns, np.array([34.0, 34.0]))
        self.assertAlmostEqual(layer.latency_ns, 34.0)
        self.assertAlmostEqual(step.total_ns, 34.0)
        self.assertEqual(layer.compute_critical_rank, 0)
        self.assertEqual(layer.combine_critical_rank, 0)

    def test_optimizer_improves_skewed_placement_and_preserves_capacity(self):
        model = MoEModelSpec(num_layers=1, num_experts=6, top_k=1, hidden_size=8)
        routes = np.array([[[0]] * 4 + [[1]] * 4], dtype=np.int64)
        trace = RoutedStepTrace(routes, num_experts=6, world_size=2)
        initial = ExpertPlacement([[0, 0, 0, 1, 1, 1]], num_ranks=2)
        evaluator = MoevingEvaluator.from_profile(model, _profile())

        result = optimize(evaluator, trace, initial)

        self.assertGreater(result.evaluations, 0)
        self.assertGreater(result.improvement_ns, 0.0)
        self.assertAlmostEqual(result.initial_ns, 40.0, places=4)
        self.assertAlmostEqual(result.best_ns, 20.0, places=4)
        self.assertAlmostEqual(
            evaluator.evaluate(trace, result.placement).total_ns,
            result.best_ns,
        )
        for row in result.placement.owners:
            np.testing.assert_array_equal(np.bincount(row, minlength=2), np.array([3, 3]))

        second = optimize(evaluator, trace, result.placement)
        self.assertAlmostEqual(second.best_ns, result.best_ns, places=4)
        self.assertAlmostEqual(second.improvement_ns, 0.0, places=4)

    def test_search_budget_is_respected(self):
        model = MoEModelSpec(num_layers=1, num_experts=6, top_k=1, hidden_size=8)
        routes = np.array([[[0]] * 4 + [[1]] * 4], dtype=np.int64)
        trace = RoutedStepTrace(routes, num_experts=6, world_size=2)
        initial = ExpertPlacement([[0, 1, 0, 0, 1, 1]], num_ranks=2)
        evaluator = MoevingEvaluator.from_profile(model, _profile())

        result = optimize(evaluator, trace, initial, config=SearchConfig(max_evaluations=1))

        self.assertEqual(result.evaluations, 1)
        self.assertAlmostEqual(result.best_ns, result.initial_ns)

    def test_profile_round_trip_and_strict_parsing(self):
        payload = {
            "schema": "moeving-profile-v1",
            "name": "test-profile",
            "hardware": "Ascend910_93",
            "moe_backend": "MC2",
            "compute": {
                "base_ns": 0.0,
                "tile_tokens": 2,
                "concurrent_tiles": 1,
                "wave_ns": 10.0,
            },
            "comm": {
                "startup_ns": 0.0,
                "bandwidth_bytes_per_ns": 1_000_000_000.0,
            },
        }
        profile = MoevingPlatformProfile.from_dict(payload)
        self.assertEqual(MoevingPlatformProfile.from_dict(profile.to_dict()), profile)
        fixture = Path(__file__).with_name("data") / "example_profile.json"
        self.assertEqual(MoevingPlatformProfile.from_json(fixture), profile)
        self.assertEqual(json.loads(fixture.read_text(encoding="utf-8")), payload)

        with self.assertRaisesRegex(ValueError, "unsupported profile schema"):
            MoevingPlatformProfile.from_dict({**payload, "schema": "moeving-profile-v0"})
        with self.assertRaisesRegex(ValueError, "unsupported keys"):
            MoevingPlatformProfile.from_dict({**payload, "unexpected": True})

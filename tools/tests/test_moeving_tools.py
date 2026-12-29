# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import base64
import importlib.util
import io
import json
import unittest
from pathlib import Path

import numpy as np

from tools.moeving.capture_routes import build_home_x, decode_routed_experts, to_layer_major
from tools.moeving.check_predictions import average_ranks, spearman_rank_correlation
from tools.moeving.fit_profile import fit_comm, fit_compute

EXAMPLE_MEASUREMENTS = Path(__file__).resolve().parents[1] / "moeving" / "calibration_measurements.example.json"


class TestCaptureRoutesHelpers(unittest.TestCase):
    def test_decode_and_transpose_routed_experts(self):
        routes = np.array([[[0, 1], [2, 3]], [[1, 2], [3, 0]]], dtype=np.uint8)
        buffer = io.BytesIO()
        np.save(buffer, routes, allow_pickle=False)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

        decoded = decode_routed_experts(encoded)
        layer_major = to_layer_major(decoded)

        np.testing.assert_array_equal(decoded, routes)
        np.testing.assert_array_equal(layer_major, routes.transpose(1, 0, 2))

    def test_rejects_invalid_routed_expert_payload(self):
        with self.assertRaisesRegex(ValueError, "valid base64"):
            decode_routed_experts("not base64!")
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((4, 2), dtype=np.int64), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, r"\[tokens, layers, top_k\]"):
            decode_routed_experts(base64.b64encode(buffer.getvalue()).decode("ascii"))

    def test_home_x_strategies(self):
        np.testing.assert_array_equal(build_home_x(5, 4, "round_robin"), [0, 1, 2, 3, 0])
        np.testing.assert_array_equal(build_home_x(5, 4, "single_rank"), [0, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "unsupported home strategy"):
            build_home_x(2, 2, "bad_strategy")


class TestFitProfileTools(unittest.TestCase):
    def test_example_measurements_are_schema_complete(self):
        payload = json.loads(EXAMPLE_MEASUREMENTS.read_text(encoding="utf-8"))
        self.assertIs(payload["synthetic"], True)
        fitted = fit_comm(payload)
        self.assertGreater(fitted["bandwidth_bytes_per_ns"], 0.0)
        self.assertGreaterEqual(len(payload["compute_samples"]), 4)
        self.assertGreaterEqual(len(payload["comm_samples"]), 2)

    def test_fit_comm_recovers_startup_and_bandwidth(self):
        sizes = np.array([1024, 8192, 32768, 131072], dtype=np.float64)
        expected_startup = 2500.0
        expected_bandwidth = 64.0
        measurements = {
            "comm_samples": [
                {
                    "bytes_per_flow": float(size),
                    "latency_ns": expected_startup + float(size) / expected_bandwidth,
                }
                for size in sizes
            ]
        }

        fitted = fit_comm(measurements)

        self.assertAlmostEqual(fitted["startup_ns"], expected_startup, places=3)
        self.assertAlmostEqual(fitted["bandwidth_bytes_per_ns"], expected_bandwidth, places=3)
        self.assertLess(fitted["relative_rmse"], 1e-6)

    def test_rejects_incomplete_comm_samples(self):
        with self.assertRaisesRegex(ValueError, "at least two samples"):
            fit_comm({"comm_samples": [{"bytes_per_flow": 1, "latency_ns": 1}]})
        with self.assertRaisesRegex(ValueError, "distinct"):
            fit_comm(
                {
                    "comm_samples": [
                        {"bytes_per_flow": 1024, "latency_ns": 1.0},
                        {"bytes_per_flow": 1024, "latency_ns": 2.0},
                    ]
                }
            )

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "scipy not installed")
    def test_fit_compute_recovers_synthetic_curve(self):
        histograms = [
            [0, 0, 0, 0, 0, 0, 0, 0],
            [10, 0, 0, 0, 0, 0, 0, 0],
            [200, 40, 0, 0, 0, 0, 0, 0],
            [512, 256, 128, 0, 0, 0, 0, 0],
            [2000, 1000, 500, 250, 0, 0, 0, 0],
        ]
        base_ns, wave_ns, active_ns, per_token_ns = 3000.0, 4000.0, 2500.0, 1.5
        samples = []
        for counts in histograms:
            values = np.asarray(counts, dtype=np.float64)
            total = values.sum()
            active = np.count_nonzero(values)
            tiles = int(np.ceil(values / 64).sum())
            waves = int(np.ceil(tiles / 4))
            latency = 0.0 if total == 0 else base_ns + max(active_ns * active, wave_ns * waves) + per_token_ns * total
            samples.append({"expert_counts": counts, "latency_ns": latency})
        measurements = {
            "compute_samples": samples,
            "tile_tokens_grid": [64],
            "concurrent_tiles_grid": [4],
            "comm_samples": [
                {"bytes_per_flow": 1024, "latency_ns": 1000.0},
                {"bytes_per_flow": 4096, "latency_ns": 2000.0},
            ],
        }

        fitted = fit_compute(measurements)

        self.assertEqual(fitted["tile_tokens"], 64)
        self.assertEqual(fitted["concurrent_tiles"], 4)
        self.assertLess(fitted["relative_rmse"], 1e-4)


class TestCheckPredictionTools(unittest.TestCase):
    def test_average_ranks_and_spearman(self):
        np.testing.assert_array_equal(average_ranks(np.array([10.0, 20.0, 20.0, 30.0])), [1.0, 2.5, 2.5, 4.0])
        self.assertAlmostEqual(
            spearman_rank_correlation(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])),
            1.0,
        )
        self.assertAlmostEqual(
            spearman_rank_correlation(np.array([1.0, 2.0, 3.0, 4.0]), np.array([40.0, 30.0, 20.0, 10.0])),
            -1.0,
        )
        self.assertTrue(
            np.isnan(
                spearman_rank_correlation(np.ones(3), np.array([1.0, 2.0, 3.0]))
            )
        )


if __name__ == "__main__":
    unittest.main()

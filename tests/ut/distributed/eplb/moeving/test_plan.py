# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest

import numpy as np

from vllm_ascend.distributed.eplb.moeving import build_placement_plan, owners_from_physical_map


class TestMoevingPlacementPlan(unittest.TestCase):
    def test_builds_aligned_plan_with_current_source_coordinates(self):
        current_map = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64)
        target_owners = np.array([[1, 0, 0, 0, 1, 1]], dtype=np.int64)
        load_window = np.array([[[4.0, 4.0, 0.0, 0.0, 0.0, 0.0]]], dtype=np.float64)

        placement, owners = owners_from_physical_map(current_map, 2)
        plan = build_placement_plan(current_map, target_owners, load_window, 2)

        np.testing.assert_array_equal(placement, [[[0, 1, 2], [3, 4, 5]]])
        np.testing.assert_array_equal(owners, [[0, 0, 0, 1, 1, 1]])
        np.testing.assert_array_equal(plan.rank_expert_ids, [[[3, 1, 2], [0, 4, 5]]])
        np.testing.assert_array_equal(plan.source_rank_ids, [[[1, 0, 0], [0, 1, 1]]])
        np.testing.assert_array_equal(plan.source_slot_ids, [[[0, 1, 2], [0, 1, 2]]])
        np.testing.assert_allclose(plan.predicted_mean_ratios, [1.0])

    def test_unchanged_placement_keeps_sources_and_nan_ratio(self):
        current_map = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64)
        target_owners = np.array([[0, 0, 0, 1, 1, 1]], dtype=np.int64)
        load_window = np.zeros((1, 1, 6), dtype=np.float64)

        plan = build_placement_plan(current_map, target_owners, load_window, 2)

        np.testing.assert_array_equal(plan.rank_expert_ids, [[[0, 1, 2], [3, 4, 5]]])
        np.testing.assert_array_equal(plan.source_rank_ids, [[[0, 0, 0], [1, 1, 1]]])
        np.testing.assert_array_equal(plan.source_slot_ids, [[[0, 1, 2], [0, 1, 2]]])
        self.assertTrue(np.isnan(plan.predicted_mean_ratios[0]))

    def test_rejects_redundant_or_invalid_placements(self):
        with self.assertRaisesRegex(ValueError, "single-copy placement"):
            owners_from_physical_map(np.array([[0, 0, 1, 2, 3, 4]], dtype=np.int64), 2)
        with self.assertRaisesRegex(ValueError, "invalid rank capacity"):
            build_placement_plan(
                np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64),
                np.array([[0, 0, 0, 0, 0, 0]], dtype=np.int64),
                np.zeros((1, 1, 6), dtype=np.float64),
                2,
            )

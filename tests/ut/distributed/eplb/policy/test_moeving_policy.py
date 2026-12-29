# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.config import EPLBConfig
from vllm.distributed.eplb.policy import AbstractEplbPolicy

from vllm_ascend.ascend_config import MoevingConfig, StairConfig
from vllm_ascend.distributed.eplb import async_transfer
from vllm_ascend.distributed.eplb.policy import AscendEplbStats
from vllm_ascend.distributed.eplb.policy.factory import create_eplb_policy
from vllm_ascend.distributed.eplb.policy.moeving import MoevingEplbPolicy, MoevingTarget
from vllm_ascend.distributed.eplb.policy.stair import StairPlan
from vllm_ascend.platform import NPUPlatform

PROFILE_PATH = Path(__file__).resolve().parents[1] / "moeving" / "data" / "example_profile.json"
TRACE_ROUTES = np.array([[[0]] * 4 + [[1]] * 4], dtype=np.int64)


class TestMoevingEplbPolicy(unittest.TestCase):
    def _config(self) -> MoevingConfig:
        return MoevingConfig(
            profile_path=str(PROFILE_PATH),
            trace_path="/tmp/moeving_trace.npz",
            hidden_size=8,
            max_evaluations=128,
        )

    def _stats(self) -> AscendEplbStats:
        return AscendEplbStats(
            global_expert_load_window=torch.tensor([[[4.0, 4.0, 0.0, 0.0, 0.0, 0.0]]]),
            num_replicas=6,
            num_groups=1,
            num_nodes=2,
            num_gpus=2,
            sample_counts=None,
            generation=0,
            last_committed_mean_ratios=None,
            rank_node_ids=np.array([0, 1], dtype=np.int64),
        )

    def _policy(self) -> MoevingEplbPolicy:
        with patch.object(MoevingEplbPolicy, "_load_trace", return_value=(TRACE_ROUTES, None)):
            return MoevingEplbPolicy(self._config())

    def test_implements_upstream_contract(self):
        self.assertTrue(issubclass(MoevingEplbPolicy, AbstractEplbPolicy))
        self.assertFalse(MoevingEplbPolicy.__abstractmethods__)

    def test_plan_is_improved_single_copy_and_has_explicit_sources(self):
        policy = self._policy()
        stats = self._stats()
        current = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int64)

        target = policy.plan_for_worker(stats, current)

        self.assertIsInstance(target, MoevingTarget)
        self.assertIsInstance(target.plan, StairPlan)
        self.assertEqual(target.mapping.shape, current.shape)
        self.assertEqual(target.mapping.device.type, "cpu")
        self.assertFalse(torch.equal(target.mapping, current))

        target_placement = target.mapping.numpy().reshape(1, 2, 3)
        rank_of = {int(expert): rank for rank in range(2) for expert in target_placement[0, rank]}
        self.assertNotEqual(rank_of[0], rank_of[1])

        plan = target.plan
        current_placement = current.numpy().reshape(1, 2, 3)
        self.assertEqual(plan.rank_expert_ids.shape, (1, 2, 3))
        for rank in range(2):
            for slot in range(3):
                expert = int(plan.rank_expert_ids[0, rank, slot])
                source_rank = int(plan.source_rank_ids[0, rank, slot])
                source_slot = int(plan.source_slot_ids[0, rank, slot])
                self.assertEqual(int(current_placement[0, source_rank, source_slot]), expert)
                if current_placement[0, rank, slot] == expert:
                    self.assertEqual((source_rank, source_slot), (rank, slot))
        self.assertTrue(np.isfinite(plan.predicted_mean_ratios[0]))
        self.assertGreaterEqual(plan.predicted_mean_ratios[0], 1.0)
        torch.testing.assert_close(policy.rebalance_experts(stats, current), target.mapping)

    def test_prepare_local_load_stats_sums_the_window(self):
        policy = self._policy()
        samples = torch.arange(3 * 1 * 6, dtype=torch.float32).reshape(3, 1, 6)

        prepared = policy.prepare_local_load_stats(samples)

        torch.testing.assert_close(prepared.values, samples.sum(dim=0, keepdim=True))
        self.assertIsNone(prepared.sample_counts)

    def test_async_worker_plan_uses_moeving_source_plan(self):
        policy = self._policy()
        stats = self._stats()
        current = torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.int64)
        model = SimpleNamespace(
            eplb_stats=stats,
            physical_to_logical_map=current,
            rebalanced=True,
        )
        state = SimpleNamespace(
            parallel_config=SimpleNamespace(enable_fault_tolerance=False),
            policy=policy,
        )

        outcome = async_transfer._plan(state, model, None, 0, None)

        self.assertIsNone(outcome.policy_error)
        self.assertIsNotNone(outcome.plan)
        assert outcome.plan is not None
        self.assertFalse(torch.equal(outcome.plan.mapping, current))
        self.assertEqual(outcome.plan.layers, [0])
        assert outcome.plan.sources is not None
        self.assertEqual(outcome.plan.sources.rank_expert_ids.shape, (1, 2, 3))

    def test_rejects_redundant_expert_mapping(self):
        policy = self._policy()
        current = torch.tensor([[0, 0, 1, 2, 3, 4]], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "single-copy placement"):
            policy.plan_for_worker(self._stats(), current)

    def test_factory_and_platform_registration(self):
        config = EPLBConfig(policy="moeving", communicator="hixl")
        NPUPlatform.check_and_update_eplb_config(SimpleNamespace(eplb_config=config))
        self.assertEqual(config.policy, "moeving")

        with patch.object(MoevingEplbPolicy, "_load_trace", return_value=(TRACE_ROUTES, None)):
            policy = create_eplb_policy("moeving", StairConfig(), self._config())
        self.assertIsInstance(policy, MoevingEplbPolicy)

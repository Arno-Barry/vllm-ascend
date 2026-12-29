# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.distributed.eplb.policy import AbstractEplbPolicy, DefaultEplbPolicy

from vllm_ascend.ascend_config import MoevingConfig, StairConfig
from vllm_ascend.distributed.eplb.policy.moeving import MoevingEplbPolicy
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy


def create_eplb_policy(
    policy: str,
    stair_config: StairConfig,
    moeving_config: MoevingConfig | None = None,
) -> AbstractEplbPolicy:
    """Create the configured Ascend EPLB policy."""
    if policy == "default":
        return DefaultEplbPolicy()
    if policy == "stair":
        return StairEplbPolicy(stair_config)
    if policy == "moeving":
        if moeving_config is None:
            raise ValueError("Moeving EPLB policy requires moeving_config.")
        return MoevingEplbPolicy(moeving_config)
    raise ValueError(f"Unsupported EPLB policy: {policy!r}")

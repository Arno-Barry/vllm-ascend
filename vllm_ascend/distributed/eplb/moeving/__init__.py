# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU reference building blocks for MoEving-style EPLB placement search."""

from .evaluator import LayerEvaluation, MoevingEvaluator, StepEvaluation
from .models import CommunicationModel, ComputeModel, FlowCommModel, StairComputeModel
from .optimizer import SearchConfig, SearchResult, optimize
from .plan import PlacementPlan, build_placement_plan, owners_from_physical_map
from .profile import (
    MOEVING_PROFILE_SCHEMA,
    FlowCommProfile,
    MoevingPlatformProfile,
    StairComputeProfile,
)
from .types import ExpertPlacement, MoEModelSpec, RoutedStepTrace
from .work import MappedLayerWork, MappedStepWork

__all__ = [
    "MOEVING_PROFILE_SCHEMA",
    "CommunicationModel",
    "ComputeModel",
    "ExpertPlacement",
    "FlowCommModel",
    "FlowCommProfile",
    "LayerEvaluation",
    "MappedLayerWork",
    "MappedStepWork",
    "MoEModelSpec",
    "MoevingEvaluator",
    "MoevingPlatformProfile",
    "PlacementPlan",
    "RoutedStepTrace",
    "SearchConfig",
    "SearchResult",
    "StairComputeModel",
    "StairComputeProfile",
    "StepEvaluation",
    "build_placement_plan",
    "optimize",
    "owners_from_physical_map",
]

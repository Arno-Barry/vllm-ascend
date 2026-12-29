# MoEving EPLB on Ascend: CPU Reference and Policy Adapter

This page defines the CPU reference implementation and its EPLB policy adapter
for a MoEving-style expert-placement policy in vLLM Ascend. The reference
implementation lives in `vllm_ascend/distributed/eplb/moeving/` and runs
entirely on the CPU. The policy adapter lives in
`vllm_ascend/distributed/eplb/policy/moeving.py` and is selected with
`--eplb-config.policy moeving`.

The paper, [Beyond Token Balance: Chasing the Drifting Optimum of Expert
Placement in MoE Serving](https://arxiv.org/abs/2612.37069), separates placement
optimization into a platform-aware evaluator and an evaluator-guided optimizer.
Ascend needs its own calibrated operators because the paper's packaged
platforms target GPU fused kernels and NVLink/PCIe fabrics.

For the executable A3 procedure, see the [MoEving A3 Validation Runbook](../performance_and_debug/moeving_a3_test.md).

## Phase-1 scope

In scope:

- Logical routed-step input and single-copy, equal-capacity placement types.
- Destination-coalesced workload lowering into assignment counts and directed
  Dispatch/Combine byte matrices.
- A settled per-layer evaluator that composes pluggable compute and
  communication operators.
- A JSON platform-profile schema for calibrated operators.
- A warm-start swap optimizer with a strict-improvement rule and an explicit
  evaluation budget.
- CPU-only behavior tests using synthetic profiles.
- A registered `MoevingEplbPolicy` that consumes a pre-captured routed trace
  and emits an explicit source/slot reuse of the Ascend EPLB transfer path.

Out of scope for this milestone:

- NPU measurements, trace capture, or Ascend performance claims.
- Live routed-trace capture and drift-triggered re-planning; the policy adapter
  currently consumes one fixed `.npz` trace per deployment.
- Request- or semantic-drift triggers, or cross-cluster request scheduling.
- Redundant-expert routing or per-token replica assignment.
- The GPU CTA-wave formula, NVLink/PCIe profiles, or the authors' vLLM 0.18
  worker extension.

## Data flow

```mermaid
flowchart LR
    A["RoutedStepTrace"] --> B["Placement lowering"]
    C["ExpertPlacement"] --> B
    B --> D["MappedStepWork"]
    D --> E["MoevingEvaluator"]
    F["Platform profile or custom operators"] --> E
    E --> G["StepEvaluation and bottleneck ranks"]
    G --> H["Warm-start swap optimizer"]
    H --> C
```

## Module map

| Path | Responsibility |
| --- | --- |
| `eplb/moeving/types.py` | `MoEModelSpec`, `RoutedStepTrace`, `ExpertPlacement` |
| `eplb/moeving/profile.py` | Strict `moeving-profile-v1` JSON parsing and serialization |
| `eplb/moeving/models.py` | `ComputeModel`/`CommunicationModel` protocols and Phase-1 reference operators |
| `eplb/moeving/work.py` | `MappedLayerWork` and `MappedStepWork` |
| `eplb/moeving/evaluator.py` | Lowering, settled per-layer evaluation, and bottleneck ranks |
| `eplb/moeving/optimizer.py` | Warm-start swap search and search budget |
| `eplb/moeving/plan.py` | Pure-CPU conversion from target owners to aligned placement and explicit source coordinates |
| `eplb/policy/moeving.py` | EPLB policy adapter, explicit source/slot plan, and worker statistics hook |

## Quick start with a synthetic profile

```python
import numpy as np

from vllm_ascend.distributed.eplb.moeving import (
    ExpertPlacement,
    MoEModelSpec,
    MoevingEvaluator,
    MoevingPlatformProfile,
    RoutedStepTrace,
    SearchConfig,
    optimize,
)

model = MoEModelSpec(num_layers=2, num_experts=8, top_k=2, hidden_size=4096)
profile = MoevingPlatformProfile.from_json("profile.json")
evaluator = MoevingEvaluator.from_profile(model, profile)
trace = RoutedStepTrace(routes, num_experts=8, world_size=2)  # routes: [2, tokens, 2]
start = ExpertPlacement.block(num_layers=2, num_experts=8, num_ranks=2)
result = optimize(evaluator, trace, start, config=SearchConfig(max_evaluations=256))
```

The snippet deliberately uses synthetic inputs. It validates the CPU data flow
before any NPU calibration or runtime integration exists.

## Semantics

### Routed trace and lowering

`RoutedStepTrace` stores logical top-k expert ids with shape
`[layers, tokens, top_k]` and one source rank per token. Duplicate expert ids
inside one token row are rejected. If source ranks are omitted, contiguous
token blocks are assigned across ranks, which requires `tokens` to be divisible
by the world size.

`ExpertPlacement.owners[layer, expert]` is the rank that owns an expert. The
reference placement covers every expert once and requires every rank to own the
same number of experts in every layer. A swap therefore preserves capacity
without a separate repair step.

For each layer, the reference lowering:

1. Counts assignments per rank and expert.
2. Maps each assignment to its owner rank.
3. Coalesces one token's Dispatch rows per destination rank.
4. Transposes the Dispatch row counts and applies Combine row bytes to obtain
   the return traffic.

Dispatch and Combine byte matrices retain their diagonal entries because local
rows are real kernel rows. The reference communication operator ignores
diagonal entries when pricing flows; a backend adapter can define different
diagonal semantics.

This lowering intentionally follows the paper's destination-coalesced contract.
The current vLLM Ascend AllToAll implementation sends one row per top-k
assignment and does not coalesce by destination, so a production adapter must
either reproduce that send semantics in lowering or expose a separate lowering
contract.

### Settled evaluator

For one layer, with zero starting ready times:

1. Dispatch advances every rank through `dispatch_bytes_sr`.
2. Each rank adds its local expert compute time from assignment counts.
3. Combine advances the ranks through `combine_bytes_sr`.
4. The layer's predicted latency is the maximum Combine completion time.

The step latency is the sum of independent layer advances. This matches the
settled schedule contract used by the authors' implementation and is the
easier contract to map onto Ascend MoE paths that synchronize between layers.
The evaluator exposes the critical Dispatch, compute, and Combine ranks for
optimizer candidate ordering.

### Reference operators

`StairComputeModel` is a calibratable discrete-wave surrogate:

```text
base_ns
+ max(active_expert_ns * active_experts,
      wave_ns * ceil(padded_tiles / concurrent_tiles))
+ per_token_ns * assignments
```

Padded tiles use `tile_tokens` per expert. An idle rank returns zero. This is
not the paper's GPU CTA/SM formula; it provides a minimal operator that can be
fitted to an Ascend kernel and later replaced by a more detailed backend model.

`FlowCommModel` starts each off-diagonal flow when both endpoints are ready and
completes it after `startup_ns + bytes / bandwidth_bytes_per_ns`. A rank
finishes once its ready time and all incoming and outgoing flows finish. The
Phase-1 operator does not model shared-link contention. It is a reference
implementation of the operator interface, not a calibrated HCCL/HIXL model.

Both are exposed through protocols (`ComputeModel` and `CommunicationModel`),
so a future Ascend adapter can introduce endpoint, topology, or fused-operator
models without changing the evaluator.

### Optimizer

The optimizer starts from the deployed placement and repeatedly evaluates
single-expert swaps within one layer. Candidate swaps that touch the current
critical ranks are tried first; the reference implementation can then sweep
remaining cross-rank pairs. A swap is accepted only when it strictly lowers
that layer's predicted latency. The process repeats for a bounded number of
passes or until the evaluation budget is exhausted.

The optimizer does not use the paper's LP lower bound, replica search, or
bottleneck-specific move families in Phase 1. Those require a calibrated
evaluator and a valid Ascend-specific lower-bound derivation.

## Policy adapter and registration

`MoevingEplbPolicy` implements the upstream `AbstractEplbPolicy` contract and
uses the Ascend EPLB custom-statistics path. It defines
`prepare_local_load_stats` and receives `AscendEplbStats` plus the current
physical-to-logical mapping. The policy is registered under
`--eplb-config.policy moeving`; `stair` remains the platform default.

The Phase-1 adapter is deliberately single-copy and trace-snapshot based:

- It requires `num_redundant_experts=0` and rejects physical maps containing
  duplicate logical experts.
- It loads one calibrated `moeving-profile-v1` JSON profile and one routed-step
  `.npz` archive at policy construction.
- It calls `MoevingEvaluator` and the warm-start optimizer, aligns the target
  placement to current slots, and emits a `StairPlan`-compatible plan with
  explicit source rank and source slot coordinates.
- It returns the same P2L mapping shape and dtype expected by the existing
  asynchronous EPLB transfer worker, so weight movement uses the existing HIXL
  or Gloo path.
- It leaves `predicted_mean_ratios` NaN for unchanged layers and records a
  load-imbalance ratio for changed layers; the ratio is not used by the
  optimizer's acceptance rule.

The trace archive uses:

```text
routes_lxk  int array [layers, tokens, top_k]
home_x      optional int array [tokens]
```

If `home_x` is omitted, the reference trace constructor uses contiguous token
blocks across ranks and requires `tokens` to be divisible by the EPLB rank
count. The policy validates that the trace layer count, expert count, and
top-k match the current EPLB model and mapping.

A route array captured from a request has shape `[tokens, layers, top_k]`;
transpose it to `[layers, tokens, top_k]` before saving `routes_lxk`. The
current request API does not expose each token's source rank, so a real
multi-rank capture must add a valid `home_x` vector; a single-source smoke test
can use `home_x=np.zeros(tokens, dtype=np.int64)` for diagnostics only, but that
does not model multi-rank traffic and must not be used to claim placement
quality.

Both files must be readable by every EPLB worker process.
The policy is configured through `additional_config.eplb_config.moeving_config`:

| Field | Default | Description |
| --- | --- | --- |
| `profile_path` | `None` | `.json` platform profile; required when `policy="moeving"` |
| `trace_path` | `None` | `.npz` routed trace; required when `policy="moeving"` |
| `hidden_size` | `None` | model hidden size; required for Dispatch/Combine row bytes |
| `activation_dtype_bytes` | `2` | Dispatch payload bytes per hidden element |
| `output_dtype_bytes` | `2` | Combine payload bytes per hidden element |
| `max_evaluations` | `4096` | optimizer candidate-evaluation budget |
| `max_passes` | `8` | maximum warm-start swap passes |
| `allow_full_sweep` | `true` | allow the exhaustive cross-rank fallback after critical-rank candidates |

Example:

```bash
vllm serve /models/Qwen3-30B-A3B-W8A8 \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config.policy moeving \
  --additional-config '{
    "eplb_config": {
      "moeving_config": {
        "profile_path": "/data/moeving/profile.json",
        "trace_path": "/data/moeving/routes.npz",
        "hidden_size": 2048
      }
    }
  }'
```

The dtype byte fields must match the actual communication payload; a
quantized Dispatch path may not use BF16-sized rows. This adapter does not yet
capture live routes or react to drift; replacing a fixed trace with live
window capture is the next runtime task.

## Profile schema

`MoevingPlatformProfile.from_json` loads a strict `moeving-profile-v1` file:

```json
{
  "schema": "moeving-profile-v1",
  "name": "example-a3-mc2",
  "hardware": "Ascend910_93",
  "moe_backend": "MC2",
  "compute": {
    "base_ns": 0,
    "tile_tokens": 2,
    "concurrent_tiles": 1,
    "wave_ns": 10,
    "active_expert_ns": 0,
    "per_token_ns": 0
  },
  "comm": {
    "startup_ns": 0,
    "bandwidth_bytes_per_ns": 1000000000
  }
}
```

The values above are illustrative test values. A production profile must be
produced by calibration for one specific hardware, MoE backend, software stack,
quantization format, and model shape regime. Keep those regimes separate because
vLLM Ascend selects AllGather, MC2, AllToAll, and FusedMC2 paths under different
batch and hardware conditions.

## Acceptance criteria for Phase 1

- Trace and placement validation rejects duplicate top-k ids, incomplete
  capacity, and out-of-range ranks.
- Lowering coalesces multiple assignments to one destination into one Dispatch
  row and produces explicit Combine traffic.
- A hand-computed trace/profile pair produces the expected per-rank compute,
  Dispatch, Combine, and step latency values.
- The optimizer improves an intentionally skewed placement, preserves equal
  capacity, and never returns a placement worse than its warm start.
- A profile survives JSON/dict round-trip and rejects unknown schema or keys.
- The policy adapter rejects redundant-expert maps and emits explicit source
  coordinates that match the current placement.

## Next steps

1. Capture logical routed traces on a single-node Ascend A3 EP deployment (EP16
   when all dual-die devices are visible, or EP8 with an eight-die allocation)
   for a fixed model, quantization format, and MoE backend.
2. Calibrate `StairComputeModel` and a staged MC2 or AllToAll communication
   operator; keep per-backend profiles separate and record provenance.
3. Add a production lowering contract that matches the selected Ascend
   communication path, including its destination-row semantics.
4. Replace the fixed `.npz` trace with live routed-trace capture and
   window aggregation in `AscendEplbStats`.
5. Validate predicted placement ordering against measured NPU step latency
   before connecting the policy to online rearrangement.

See [Model Runner V2 EPLB Architecture](model_runner_v2_eplb.md) for the
existing serving/runtime integration that a later phase will target.

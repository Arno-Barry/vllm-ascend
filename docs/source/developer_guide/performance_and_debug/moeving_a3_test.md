# MoEving A3 Validation Runbook

This runbook covers the first A3 validation loop for the experimental
`policy=moeving` EPLB path. It goes from a routed trace and calibration samples
to a prediction-ranking gate and a fixed-trace A/B run.

The current policy is single-copy and reads one fixed `.npz` trace. It does not
yet capture live routes or react to drift. The tools in `tools/moeving/` are:

| Script | Purpose |
| --- | --- |
| `capture_routes.py` | Capture logical routed experts from a running server and write `routes.npz` |
| `fit_profile.py` | Fit `moeving-profile-v1` JSON from compute/communication samples |
| `make_candidates.py` | Generate static EPLB placement snapshots and evaluator predictions |
| `check_predictions.py` | Compare predicted and measured placement rankings |

## Prerequisites

- Single-node Atlas A3 deployment. A full dual-die node exposes 16 die devices;
  set `ASCEND_VISIBLE_DEVICES=0-15`, `TP=16`. For an eight-die allocation use
  `ASCEND_VISIBLE_DEVICES=0-7`, `TP=8`.
- `Qwen3-30B-A3B-W8A8` (or another single-copy MoE model) loaded from a local
  path.
- Run with `enable_fused_mc2=0` so the initial profile describes the staged
  MC2/AllToAll path, not a fused MegaMoE operator.
- `scipy` is required by `fit_profile.py` compute fitting; it is already a
  vLLM Ascend dependency.
- Use the same model, quantization, EP/TP layout, and `enable_fused_mc2` value
  for trace capture, calibration, and candidate measurement.

Set shared variables:

```bash
export MODEL=/models/Qwen3-30B-A3B-W8A8
export TP=16
export ASCEND_VISIBLE_DEVICES=0-15
export WORK=/data/moeving
mkdir -p "$WORK"
```

## 1. Capture a fixed routed trace

`--enable-return-routed-experts` records logical expert IDs. Start a capture-only
server without EPLB and with non-streaming requests:

```bash
vllm serve "$MODEL" \
  --served-model-name qwen3-30b-a3b \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --enable-expert-parallel \
  --enable-return-routed-experts \
  --additional-config '{"enable_fused_mc2": 0}'
```

In another terminal, capture routes:

```bash
python tools/moeving/capture_routes.py \
  --base-url http://127.0.0.1:8000 \
  --model qwen3-30b-a3b \
  --prompt "The capital of France is" \
  --max-tokens 1 \
  --world-size "$TP" \
  --home-strategy round_robin \
  --output "$WORK/routes.npz"
```

The output archive contains:

```text
routes_lxk  int64 [layers, tokens, top_k]
home_x      int64 [tokens]
```

`capture_routes.py` prints a warning when `home_x` is synthetic. The current
request API does not expose each token's source rank, so `round_robin` and
`single_rank` are only for plumbing and smoke tests. A quantitative multi-rank
test needs a worker-side capture that records the source rank and passes it
with `--home-x-file`; do not use synthetic `home_x` results to claim placement
quality.

Stop the capture server after the trace is written.

## 2. Produce calibration measurements

`fit_profile.py` expects a JSON file with rank-local compute samples and
uniform-flow communication samples:

```json
{
  "compute_samples": [
    {"expert_counts": [1024, 0, 0, 0, 0, 0, 0, 0], "latency_ns": 123456.0},
    {"expert_counts": [512, 256, 128, 0, 0, 0, 0, 0], "latency_ns": 234567.0}
  ],
  "comm_samples": [
    {"bytes_per_flow": 32768, "latency_ns": 4567.0},
    {"bytes_per_flow": 131072, "latency_ns": 12345.0}
  ]
}
```

- `compute_samples` are one-rank expert token histograms and the matching
  single-rank fused/grouped expert compute time in nanoseconds. Collect at
  least four samples with different active-expert counts and total assignments.
- `comm_samples` are per-flow payloads and measured phase completion times in
  nanoseconds for one fixed path (MC2 or AllToAll). Collect at least two samples
  with distinct payload sizes.
- Use `msprof` to read kernel/operator durations. With dynamic attach:

```bash
export PROFILING_MODE=dynamic
msprof --dynamic=on --pid=<npu_worker_pid> --output=./msprof_profile
# start / stop / quit in the interactive prompt
```

Keep profiling runs separate from timing runs. Do not mix MC2 and AllToAll
samples in one profile.

`tools/moeving/calibration_measurements.example.json` is a schema-complete
synthetic starter. It is useful for testing the fitter, but it is explicitly
marked `"synthetic": true` and must not be used as A3 calibration data. Copy it
to your work directory, replace the latencies/histograms/payloads with measured
values, and set `"synthetic": false`.

## 3. Fit the profile

```bash
python tools/moeving/fit_profile.py \
  --measurements "$WORK/calibration_measurements.json" \
  --name a3-qwen3-30b-a3b-w8a8-mc2 \
  --hardware Ascend910_93 \
  --moe-backend MC2 \
  --tile-tokens 64,128,256 \
  --concurrent-tiles 4,8,16 \
  --output "$WORK/profile.json" \
  --report "$WORK/profile_fit_report.json"
```

The tool searches the requested tile grid and reports `compute_rel_rmse` and
`comm_rel_rmse`. These are fit errors against the specified measurements, not
A3 end-to-end validation. Inspect the report before using the profile.

## 4. Generate candidate placements

```bash
python tools/moeving/make_candidates.py \
  --trace "$WORK/routes.npz" \
  --profile "$WORK/profile.json" \
  --num-experts 128 \
  --world-size "$TP" \
  --hidden-size 2048 \
  --output-dir "$WORK/candidates" \
  --random-count 4 \
  --seed 0
```

This writes:

```text
candidates/manifest.json            predicted_ns for every candidate
candidates/placements/default.json
candidates/placements/moeving.json
candidates/placements/random_0.json ...
```

Each placement file is a version-1 static EPLB snapshot. `moeving.json` is the
optimizer result for the supplied trace/profile. Random candidates provide
ranking signal for the evaluator check.

## 5. Measure candidates on A3

For each candidate, start a static EPLB server and run the same `vllm bench
serve` workload. Keep model, TP/EP, environment, dataset, and warmup identical
across candidates.

```bash
export DATASET=/data/ShareGPT_V3_unfiltered_cleaned_split.json
export NUM_PROMPTS=200
export RESULTS="$WORK/bench_results"
mkdir -p "$RESULTS"

for placement in "$WORK"/candidates/placements/*.json; do
  name=$(basename "$placement" .json)
  echo "=== $name ==="
  vllm serve "$MODEL" \
    --served-model-name moeving-test \
    --trust-remote-code \
    --tensor-parallel-size "$TP" \
    --enable-expert-parallel \
    --enable-eplb \
    --additional-config "{\"enable_fused_mc2\":0,\"eplb_config\":{\"mode\":\"static\",\"expert_placement_path\":\"$placement\"}}" \
    > "$WORK/server_${name}.log" 2>&1 &
  server_pid=$!
  ready=0
  for _ in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then ready=1; break; fi
    sleep 5
  done
  if [ "$ready" -ne 1 ]; then
    echo "server failed: $name"
    kill "$server_pid" 2>/dev/null || true
    exit 1
  fi
  vllm bench serve \
    --backend vllm \
    --model moeving-test \
    --endpoint /v1/completions \
    --dataset-name sharegpt \
    --dataset-path "$DATASET" \
    --num-prompts "$NUM_PROMPTS" \
    --save-result \
    --result-dir "$RESULTS" \
    --result-filename "${name}.json"
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
done
```

Do not enable `--enable-return-routed-experts`, `log_balancedness`, or a
profiler during these timing runs. Check for leftover processes before the next
candidate. A first run should also verify the server log and `/health` before
trusting the benchmark JSON.

## 6. Check the prediction gate

```bash
python tools/moeving/check_predictions.py \
  --manifest "$WORK/candidates/manifest.json" \
  --results-dir "$RESULTS" \
  --metric mean_tpot_ms \
  --min-spearman 0.9 \
  --output "$WORK/prediction_check.json"
```

The tool prints predicted/measured ranks and Spearman correlation and exits
nonzero if the gates fail. `mean_tpot_ms` is an end-to-end benchmark metric,
while the evaluator predicts the MoE path; this is a first ranking gate, not a
calibration-grade MoE timing comparison. Use a profiler-based per-step MoE
measurement when the gate is marginal.

If the gate fails, do not connect the profile to online placement decisions.
Revisit the compute/communication measurements, check `home_x`, and verify that
the profile path matches the server path.

## 7. Run the fixed-trace MoEving policy

After a passing gate, run the policy with the fitted profile and trace:

```bash
vllm serve "$MODEL" \
  --served-model-name moeving-test \
  --trust-remote-code \
  --tensor-parallel-size "$TP" \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config.policy moeving \
  --eplb-config.num_redundant_experts 0 \
  --eplb-config.window_size 200 \
  --eplb-config.step_interval 200 \
  --additional-config '{
    "enable_fused_mc2": 0,
    "eplb_config": {
      "moeving_config": {
        "profile_path": "/data/moeving/profile.json",
        "trace_path": "/data/moeving/routes.npz",
        "hidden_size": 2048
      }
    }
  }'
```

Compare this fixed-workload run with the STAIR baseline using the same dataset
and environment. The policy logs `MoEving EPLB plan: ...`; check that a cycle
commits with `Ascend async EPLB cycle committed`. This run still uses one fixed
trace and does not test drift adaptation.

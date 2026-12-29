#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Capture logical routed-expert rows from a running vLLM OpenAI server.

The server must be started with ``--enable-return-routed-experts``. The
resulting ``.npz`` archive is the Phase-1 fixed trace consumed by
``policy=moeving``.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_PROMPTS = [
    "The capital of France is",
    "The largest planet in our solar system is",
    "Water freezes at a temperature of",
    "The author of Pride and Prejudice is",
    "The chemical symbol for gold is",
    "The square root of 144 is",
    "The opposite of hot is",
    "The first month of the year is",
]


def decode_routed_experts(encoded: str) -> np.ndarray:
    """Decode the base64-encoded ``.npy`` payload into a ``[tokens, layers, top_k]`` array."""
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("routed_experts payload is empty")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("routed_experts payload is not valid base64") from error
    try:
        routes = np.load(io.BytesIO(raw), allow_pickle=False)
    except (OSError, ValueError) as error:
        raise ValueError("routed_experts payload is not a valid .npy array") from error
    if not isinstance(routes, np.ndarray) or routes.ndim != 3:
        raise ValueError("routed_experts must decode to [tokens, layers, top_k]")
    if 0 in routes.shape:
        raise ValueError("routed_experts array is empty")
    if not np.issubdtype(routes.dtype, np.integer):
        raise ValueError("routed_experts must contain integer expert ids")
    return routes.astype(np.int64, copy=False)


def to_layer_major(routes: np.ndarray) -> np.ndarray:
    """Convert ``[tokens, layers, top_k]`` to ``[layers, tokens, top_k]``."""
    if routes.ndim != 3 or 0 in routes.shape:
        raise ValueError("routes must be a non-empty [tokens, layers, top_k] array")
    return np.ascontiguousarray(np.transpose(routes, (1, 0, 2)), dtype=np.int64)


def build_home_x(
    num_tokens: int,
    world_size: int,
    strategy: str,
    home_x_file: Path | None = None,
) -> np.ndarray:
    """Build per-token source ranks for the fixed trace.

    ``round_robin`` and ``single_rank`` are synthetic smoke-test placements.
    A real capture must pass an explicit ``home_x`` file recorded by the worker.
    """
    if num_tokens < 1 or world_size < 1:
        raise ValueError("num_tokens and world_size must be positive")
    if home_x_file is not None:
        home_x = np.asarray(np.load(home_x_file, allow_pickle=False))
        if home_x.shape != (num_tokens,):
            raise ValueError(f"home_x shape {home_x.shape} does not match num_tokens={num_tokens}")
        if not np.issubdtype(home_x.dtype, np.integer):
            raise ValueError("home_x must contain integer ranks")
        home_x = home_x.astype(np.int64, copy=False)
        if home_x.min() < 0 or home_x.max() >= world_size:
            raise ValueError("home_x contains an out-of-range rank")
        return home_x
    if strategy == "round_robin":
        return np.arange(num_tokens, dtype=np.int64) % world_size
    if strategy == "single_rank":
        return np.zeros(num_tokens, dtype=np.int64)
    raise ValueError(f"unsupported home strategy: {strategy}")


def load_prompts(prompt_values: list[str] | None, prompt_file: Path | None, max_prompts: int | None) -> list[str]:
    """Read plain-text or JSONL prompt lines."""
    prompts: list[str] = []
    if prompt_file is not None:
        for line in prompt_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("{"):
                record = json.loads(stripped)
                if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
                    raise ValueError("JSONL prompt lines must contain a string 'prompt' field")
                prompts.append(record["prompt"])
            else:
                prompts.append(stripped)
    else:
        prompts.extend(prompt_values or DEFAULT_PROMPTS)
    if not prompts:
        raise ValueError("no prompts were provided")
    if max_prompts is not None:
        if max_prompts < 1:
            raise ValueError("max_prompts must be positive")
        prompts = prompts[:max_prompts]
    return prompts


def _request_routed_experts(
    *,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    api_key: str | None,
) -> np.ndarray:
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"request failed with HTTP {error.code}: {body}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"could not reach {url}: {error.reason}") from error
    choices = result.get("choices") if isinstance(result, dict) else None
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("completion response has no choices")
    encoded = choices[0].get("routed_experts")
    if not encoded:
        raise RuntimeError(
            "response has no routed_experts; start vllm serve with "
            "--enable-return-routed-experts and use stream=false"
        )
    return decode_routed_experts(encoded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--prompt", action="append", dest="prompts", default=None)
    parser.add_argument("--prompt-file", type=Path, default=None)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--world-size", type=int, required=True, help="EPLB rank count for the target deployment")
    parser.add_argument(
        "--home-strategy",
        choices=("round_robin", "single_rank"),
        default="round_robin",
        help="Synthetic home_x strategy used when --home-x-file is omitted",
    )
    parser.add_argument("--home-x-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    prompts = load_prompts(args.prompts, args.prompt_file, args.max_prompts)
    collected: list[np.ndarray] = []
    for prompt in prompts:
        routes = _request_routed_experts(
            base_url=args.base_url,
            model=args.model,
            prompt=prompt,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            api_key=args.api_key,
        )
        collected.append(to_layer_major(routes))
    num_layers, _, top_k = collected[0].shape
    for index, routes in enumerate(collected[1:], start=1):
        if routes.shape != (num_layers, routes.shape[1], top_k):
            raise ValueError(
                f"prompt {index} produced routes {routes.shape}, expected layer/top-k "
                f"({num_layers}, tokens, {top_k})"
            )
    routes_lxk = np.concatenate(collected, axis=1)
    num_tokens = routes_lxk.shape[1]
    home_x = build_home_x(
        num_tokens,
        args.world_size,
        args.home_strategy,
        args.home_x_file,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, routes_lxk=routes_lxk, home_x=home_x)
    metadata_path = args.metadata or args.output.with_suffix(".meta.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": "moeving-trace-v1",
        "source": "vllm:/v1/completions#routed_experts",
        "model": args.model,
        "base_url": args.base_url,
        "num_prompts": len(prompts),
        "max_tokens": args.max_tokens,
        "world_size": args.world_size,
        "routes_shape": list(routes_lxk.shape),
        "num_layers": num_layers,
        "num_tokens": num_tokens,
        "top_k": top_k,
        "home_x_synthetic": args.home_x_file is None,
        "home_x_strategy": "file" if args.home_x_file is not None else args.home_strategy,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} routes_lxk={routes_lxk.shape} home_x={home_x.shape}")
    if args.home_x_file is None:
        print(
            "WARNING: home_x is synthetic; this trace is suitable for smoke/plumbing tests, "
            "not quantitative multi-rank placement claims."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

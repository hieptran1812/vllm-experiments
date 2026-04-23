#!/usr/bin/env python3
"""Experiment 1: Offline vs Online Inference Basics.

vLLM technique: LLM Engine Constructor, request flow.

Goal: Understand the cost breakdown of engine initialization (model loading,
KV cache profiling, CUDA graph capture) and how offline batch inference
(vllm.LLM) differs from online serving (vllm serve + OpenAI API) in
latency and throughput. This reveals the fixed startup cost and per-request
overhead of the serving stack.

Setup:
  - Model: Qwen3-0.6B (small, for fast iteration)
  - GPU: 1x (first visible)
  - Phase 1 (offline): Spawns a subprocess running vllm.LLM with
    VLLM_ENABLE_V1_MULTIPROCESSING=0, times constructor + batch generate.
  - Phase 2 (online): Starts vllm serve on port 8100, sends 10 streaming
    requests sequentially via OpenAI client, records TTFT and total latency.
  - Outputs: phase timing comparison, throughput bar chart, per-request latency.
"""

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT, gpu_string_for_subprocess
from common.prompts import SHORT_PROMPTS
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client, timed_completion,
    COLORS,
)

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


EXPERIMENT_NAME = "exp01_offline_vs_online"
NUM_PROMPTS = 10
MAX_TOKENS = 128


# ── Offline helper that runs inside a child process ────────────
_OFFLINE_SCRIPT = r'''
import json, os, sys, time
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
sys.path.insert(0, os.environ["_EXP_DIR"])
from common.config import SMALL_MODEL
from common.prompts import SHORT_PROMPTS

NUM_PROMPTS = {num_prompts}
MAX_TOKENS  = {max_tokens}

from vllm import LLM, SamplingParams
prompts = SHORT_PROMPTS[:NUM_PROMPTS]
sp = SamplingParams(max_tokens=MAX_TOKENS, temperature=0.7)

t0 = time.perf_counter()
llm = LLM(model=SMALL_MODEL, gpu_memory_utilization=0.5)
constructor_time = time.perf_counter() - t0

t0 = time.perf_counter()
_ = llm.generate([prompts[0]], sp)
first_gen_time = time.perf_counter() - t0

t0 = time.perf_counter()
outputs = llm.generate(prompts, sp)
batch_gen_time = time.perf_counter() - t0

results = []
for i, out in enumerate(outputs):
    n = len(out.outputs[0].token_ids)
    results.append({{"prompt_idx": i, "prompt": prompts[i][:80],
                     "num_output_tokens": n,
                     "total_time": batch_gen_time / NUM_PROMPTS}})

total_tokens = sum(r["num_output_tokens"] for r in results)

print(json.dumps({{
    "mode": "offline", "model": SMALL_MODEL,
    "constructor_time_s": constructor_time,
    "first_gen_time_s": first_gen_time,
    "batch_gen_time_s": batch_gen_time,
    "total_output_tokens": total_tokens,
    "tokens_per_sec": total_tokens / batch_gen_time,
    "per_prompt_results": results,
}}))
'''


def run_offline():
    """Run offline inference in a subprocess so the GPU is fully freed afterwards."""
    env = os.environ.copy()
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    # Restrict to first visible GPU, preserving physical ID from parent's env
    cvd = gpu_string_for_subprocess(1)
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd
    env["_EXP_DIR"] = exp_dir

    script = _OFFLINE_SCRIPT.format(num_prompts=NUM_PROMPTS, max_tokens=MAX_TOKENS)

    with timer("Offline (subprocess)") as t:
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env, capture_output=True, text=True,
            cwd=exp_dir,
            timeout=300,
        )

    if result.returncode != 0:
        # vLLM logs go to stderr; the root cause is often early in the output
        full_output = (result.stdout or "") + "\n" + (result.stderr or "")
        print(f"Offline subprocess failed (exit code {result.returncode}):\n{full_output[-4000:]}")
        raise RuntimeError("Offline inference failed")

    # The last line of stdout is our JSON
    for line in reversed(result.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise RuntimeError(f"Could not parse offline results. stdout:\n{result.stdout[-2000:]}")


def run_online():
    """Run online inference via vllm serve + OpenAI client."""
    prompts = SHORT_PROMPTS[:NUM_PROMPTS]

    with timer("Server startup") as t_startup:
        proc = start_vllm_server(
            SMALL_MODEL, port=DEFAULT_PORT,
            extra_args=["--gpu-memory-utilization", "0.5"],
            num_gpus=1,
        )
    startup_time = t_startup["elapsed"]

    try:
        client = get_openai_client(DEFAULT_PORT)

        with timer("First request (warmup)") as t_first:
            first_result = timed_completion(client, SMALL_MODEL, prompts[0], MAX_TOKENS)
        first_req_time = t_first["elapsed"]

        results = []
        with timer(f"Sequential {NUM_PROMPTS} requests") as t_seq:
            for i, prompt in enumerate(prompts):
                r = timed_completion(client, SMALL_MODEL, prompt, MAX_TOKENS)
                results.append({
                    "prompt_idx": i,
                    "prompt": prompt[:80],
                    "ttft": r["ttft"],
                    "total_time": r["total_time"],
                    "num_output_tokens": r["num_tokens"],
                })
        seq_time = t_seq["elapsed"]

        total_tokens = sum(r["num_output_tokens"] for r in results)
        avg_ttft = np.mean([r["ttft"] for r in results])

        return {
            "mode": "online",
            "model": SMALL_MODEL,
            "startup_time_s": startup_time,
            "first_request_time_s": first_req_time,
            "sequential_total_time_s": seq_time,
            "total_output_tokens": total_tokens,
            "tokens_per_sec": total_tokens / seq_time,
            "avg_ttft_s": avg_ttft,
            "per_prompt_results": results,
        }
    finally:
        stop_server(proc)


def plot_results(offline, online):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Phase Timing", "Throughput", "Per-Request Latency (Online)"],
    )

    # Phase timing
    labels = ["Init/Startup", "First Gen/Req", "Batch/Sequential"]
    fig.add_trace(go.Bar(
        name="Offline", x=labels,
        y=[offline["constructor_time_s"], offline["first_gen_time_s"], offline["batch_gen_time_s"]],
        marker_color=COLORS[0], text=[f"{v:.2f}s" for v in [offline["constructor_time_s"], offline["first_gen_time_s"], offline["batch_gen_time_s"]]],
        textposition="auto",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        name="Online", x=labels,
        y=[online["startup_time_s"], online["first_request_time_s"], online["sequential_total_time_s"]],
        marker_color=COLORS[1], text=[f"{v:.2f}s" for v in [online["startup_time_s"], online["first_request_time_s"], online["sequential_total_time_s"]]],
        textposition="auto",
    ), row=1, col=1)

    # Throughput
    fig.add_trace(go.Bar(
        name="Throughput", x=["Offline", "Online"],
        y=[offline["tokens_per_sec"], online["tokens_per_sec"]],
        marker_color=[COLORS[0], COLORS[1]], showlegend=False,
        text=[f"{offline['tokens_per_sec']:.1f}", f"{online['tokens_per_sec']:.1f}"],
        textposition="auto",
    ), row=1, col=2)

    # Per-request latency (online)
    if online.get("per_prompt_results"):
        x_idx = list(range(len(online["per_prompt_results"])))
        ttfts = [r["ttft"] for r in online["per_prompt_results"]]
        totals = [r["total_time"] for r in online["per_prompt_results"]]
        fig.add_trace(go.Bar(
            name="Total time", x=x_idx, y=totals, marker_color=COLORS[4], opacity=0.6,
        ), row=1, col=3)
        fig.add_trace(go.Bar(
            name="TTFT", x=x_idx, y=ttfts, marker_color=COLORS[1],
        ), row=1, col=3)

    fig.update_layout(
        title=f"Exp 1: Offline vs Online Inference — {SMALL_MODEL}",
        template="plotly_white", height=500, width=1400,
        barmode="group",
    )
    fig.update_yaxes(title_text="Time (s)", row=1, col=1)
    fig.update_yaxes(title_text="Tokens/sec", row=1, col=2)
    fig.update_yaxes(title_text="Time (s)", row=1, col=3)
    fig.update_xaxes(title_text="Request index", row=1, col=3)
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 1: Offline vs Online Inference")
    print("=" * 60)

    print("\n--- Phase 1: Offline Inference ---")
    offline = run_offline()

    print("\n--- Phase 2: Online Inference ---")
    online = run_online()

    print_summary_table(
        ["Metric", "Offline", "Online"],
        [
            ["Init time (s)", offline["constructor_time_s"], online["startup_time_s"]],
            ["First gen/req (s)", offline["first_gen_time_s"], online["first_request_time_s"]],
            ["Batch/Seq total (s)", offline["batch_gen_time_s"], online["sequential_total_time_s"]],
            ["Throughput (tok/s)", offline["tokens_per_sec"], online["tokens_per_sec"]],
            ["Total tokens", offline["total_output_tokens"], online["total_output_tokens"]],
        ],
    )

    results = {"offline": offline, "online": online}
    save_results(EXPERIMENT_NAME, results)
    plot_results(offline, online)
    print("Done!")


if __name__ == "__main__":
    main()

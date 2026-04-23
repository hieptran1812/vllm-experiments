#!/usr/bin/env python3
"""Experiment 4: PagedAttention — Block Size & Memory Utilization.

vLLM technique: PagedAttention, KV cache blocks, gpu_memory_utilization.

Goal: Understand how the GPU memory budget controls max concurrency and
throughput. Higher gpu_memory_utilization allocates more KV cache blocks,
allowing more sequences in flight — but risks preemption under pressure.
This experiment sweeps utilization levels (0.5 to 0.95) and measures
throughput, latency, and request success rate under concurrent load.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, block_size=16.
  - Sweeps gpu_memory_utilization [0.5, 0.7, 0.85, 0.95].
  - For each setting: starts vllm serve, sends 100 concurrent requests
    (max_tokens=256), measures throughput, avg latency, success rate.
  - Outputs: bar charts of throughput, latency, and success rate per util level.
"""

import os
import sys
import subprocess
import re
import time
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT, gpu_string_for_subprocess
from common.prompts import SHORT_PROMPTS, MEDIUM_PROMPTS
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client, wait_for_server, COLORS,
)

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EXPERIMENT_NAME = "exp04_paged_attention_blocks"
GPU_MEM_UTILS = [0.5, 0.7, 0.85, 0.95]
NUM_CONCURRENT = 100
MAX_TOKENS = 256


def run_throughput_test(port, model, num_requests, max_tokens):
    client = get_openai_client(port)
    # Use diverse prompts so each request allocates its own KV blocks
    # (shared-prefix prompts would be absorbed by prefix cache and skew the
    # block-allocation measurement).
    pool = SHORT_PROMPTS + MEDIUM_PROMPTS
    prompts = [
        f"[request {i}] {pool[i % len(pool)]}"
        for i in range(num_requests)
    ]
    results = []
    t0 = time.perf_counter()

    def send_request(prompt):
        try:
            t_start = time.perf_counter()
            resp = client.completions.create(model=model, prompt=prompt, max_tokens=max_tokens)
            t_end = time.perf_counter()
            n_tokens = resp.usage.completion_tokens if resp.usage else 0
            return {"latency": t_end - t_start, "tokens": n_tokens, "ok": True}
        except Exception as e:
            return {"latency": 0, "tokens": 0, "ok": False, "error": str(e)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(num_requests, 50)) as pool:
        futures = [pool.submit(send_request, p) for p in prompts]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]
    total_time = time.perf_counter() - t0
    total_tokens = sum(r["tokens"] for r in results if r["ok"])
    successful = sum(1 for r in results if r["ok"])
    return {
        "total_time_s": total_time, "total_tokens": total_tokens,
        "throughput_tok_s": total_tokens / total_time if total_time > 0 else 0,
        "successful_requests": successful, "failed_requests": num_requests - successful,
        "avg_latency_s": np.mean([r["latency"] for r in results if r["ok"]]) if successful else 0,
    }


def run_experiment():
    results = []
    for gpu_util in GPU_MEM_UTILS:
        print(f"\n--- gpu_memory_utilization={gpu_util} ---")
        env = os.environ.copy()
        cvd = gpu_string_for_subprocess(1)
        if cvd:
            env["CUDA_VISIBLE_DEVICES"] = cvd
        port = DEFAULT_PORT + int(gpu_util * 100)
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", SMALL_MODEL, "--host", "127.0.0.1", "--port", str(port),
            "--gpu-memory-utilization", str(gpu_util), "--block-size", "16",
            "--no-enable-prefix-caching",
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            wait_for_server("127.0.0.1", port, proc, timeout=180)
            print(f"  Running throughput test ({NUM_CONCURRENT} requests)...")
            bench = run_throughput_test(port, SMALL_MODEL, NUM_CONCURRENT, MAX_TOKENS)
            results.append({"gpu_memory_utilization": gpu_util, **bench})
            print(f"  Throughput: {bench['throughput_tok_s']:.1f} tok/s, "
                  f"Success: {bench['successful_requests']}/{NUM_CONCURRENT}")
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except: proc.kill()
    return results


def plot_results(results):
    utils = [str(r["gpu_memory_utilization"]) for r in results]
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Throughput", "Avg Latency", "Success Rate"])

    fig.add_trace(go.Bar(x=utils, y=[r["throughput_tok_s"] for r in results],
                         marker_color=COLORS[0], text=[f"{r['throughput_tok_s']:.0f}" for r in results],
                         textposition="auto", showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=utils, y=[r["avg_latency_s"] for r in results],
                         marker_color=COLORS[4], text=[f"{r['avg_latency_s']:.2f}s" for r in results],
                         textposition="auto", showlegend=False), row=1, col=2)
    success_rates = [r["successful_requests"] / NUM_CONCURRENT * 100 for r in results]
    fig.add_trace(go.Bar(x=utils, y=success_rates,
                         marker_color=[COLORS[2] if s >= 99 else COLORS[4] if s >= 90 else COLORS[1] for s in success_rates],
                         text=[f"{s:.0f}%" for s in success_rates], textposition="auto", showlegend=False), row=1, col=3)

    fig.update_xaxes(title_text="GPU Memory Utilization")
    fig.update_yaxes(title_text="Tokens/sec", row=1, col=1)
    fig.update_yaxes(title_text="Seconds", row=1, col=2)
    fig.update_yaxes(title_text="%", range=[0, 105], row=1, col=3)
    fig.update_layout(title=f"Exp 4: PagedAttention Memory Utilization — {SMALL_MODEL}",
                      template="plotly_white", height=500, width=1400)
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 4: PagedAttention Block Size & Memory Utilization")
    print("=" * 60)
    results = run_experiment()
    headers = ["GPU Util", "Throughput", "Avg Lat(s)", "Success", "Failed"]
    rows = [[r["gpu_memory_utilization"], r["throughput_tok_s"], r["avg_latency_s"],
             r["successful_requests"], r["failed_requests"]] for r in results]
    print_summary_table(headers, rows)
    save_results(EXPERIMENT_NAME, results)
    plot_results(results)
    print("Done!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment 14: Data Parallelism with Load Balancing.

vLLM technique: Data parallelism (DP), DPCoordinator, load balancing.

Goal: Test how DP replicates an entire model across GPUs for independent
request processing. vLLM's load balancer routes requests using
score = waiting_count * 4 + running_count. This experiment compares DP=1
vs DP=2 throughput, measures scaling efficiency (ideal = 2x), and observes
how the load balancer handles skewed workloads with Poisson arrivals.

Setup:
  - Model: Qwen3-0.6B, gpu_memory_utilization=0.7
  - Generates 100 requests (70% short, 30% long) with Poisson-like arrival.
  - Run 1: DP=1, TP=1 (1 GPU) — vllm serve on 1 GPU.
  - Run 2: DP=2, TP=1 (2 GPUs) — vllm serve with --data-parallel-size 2.
  - Computes speedup and scaling efficiency (ideal = 2x).
  - Outputs: throughput bars, latency CDF, requests/sec comparison.
"""

import os
import sys
import time
import subprocess
import concurrent.futures
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT, gpu_string_for_subprocess, get_visible_gpu_count
from common.prompts import SHORT_PROMPTS, MEDIUM_PROMPTS
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client, wait_for_server,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from common.utils import COLORS


EXPERIMENT_NAME = "exp14_data_parallelism"
MAX_TOKENS = 128
NUM_REQUESTS = 100


def generate_workload(n):
    """Generate a realistic workload with Poisson-like arrivals."""
    prompts = []
    for i in range(n):
        if random.random() < 0.3:
            text = MEDIUM_PROMPTS[i % len(MEDIUM_PROMPTS)]
            category = "long"
        else:
            text = SHORT_PROMPTS[i % len(SHORT_PROMPTS)]
            category = "short"
        prompts.append({"text": text, "category": category, "idx": i})
    return prompts


def run_benchmark(port, model, prompts, max_workers=50):
    """Submit all prompts concurrently and measure throughput."""
    client = get_openai_client(port)

    # Warmup
    client.completions.create(model=model, prompt="Hello", max_tokens=5)

    results = []

    def send_request(prompt_info):
        # Small random delay to simulate Poisson arrivals
        time.sleep(random.expovariate(20))  # ~50ms avg spacing

        t0 = time.perf_counter()
        try:
            resp = client.completions.create(
                model=model,
                prompt=prompt_info["text"],
                max_tokens=MAX_TOKENS,
            )
            elapsed = time.perf_counter() - t0
            n_tokens = resp.usage.completion_tokens if resp.usage else 0
            return {
                "idx": prompt_info["idx"],
                "category": prompt_info["category"],
                "time": elapsed,
                "tokens": n_tokens,
                "ok": True,
            }
        except Exception as e:
            return {
                "idx": prompt_info["idx"],
                "category": prompt_info["category"],
                "time": time.perf_counter() - t0,
                "tokens": 0,
                "ok": False,
                "error": str(e),
            }

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(send_request, p) for p in prompts]
        results = [f.result() for f in futures]
    wall_time = time.perf_counter() - t_start

    ok_results = [r for r in results if r["ok"]]
    total_tokens = sum(r["tokens"] for r in ok_results)

    return {
        "wall_time": wall_time,
        "total_tokens": total_tokens,
        "throughput": total_tokens / wall_time if wall_time > 0 else 0,
        "requests_per_sec": len(ok_results) / wall_time if wall_time > 0 else 0,
        "avg_latency": np.mean([r["time"] for r in ok_results]) if ok_results else 0,
        "p50_latency": np.median([r["time"] for r in ok_results]) if ok_results else 0,
        "p95_latency": np.percentile([r["time"] for r in ok_results], 95) if ok_results else 0,
        "successful": len(ok_results),
        "failed": len(results) - len(ok_results),
        "results": ok_results,
    }


def run_experiment():
    all_results = {}
    prompts = generate_workload(NUM_REQUESTS)
    # Fails fast with a clear message if CUDA_VISIBLE_DEVICES is unset.
    visible = get_visible_gpu_count(strict=True)

    # Single replica (TP=1, DP=1)
    print("\n--- Single replica (DP=1, TP=1) ---")
    port1 = DEFAULT_PORT
    env = os.environ.copy()
    cvd = gpu_string_for_subprocess(1)
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd
    proc1 = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
         "--model", SMALL_MODEL,
         "--host", "127.0.0.1",
         "--port", str(port1),
         "--gpu-memory-utilization", "0.7"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        wait_for_server("127.0.0.1", port1, proc1)
        bench1 = run_benchmark(port1, SMALL_MODEL, prompts)
        all_results["dp1"] = {"config": "DP=1, TP=1", "gpus": 1, **bench1}
        print(f"  Throughput: {bench1['throughput']:.1f} tok/s, "
              f"Wall: {bench1['wall_time']:.1f}s")
    finally:
        proc1.terminate()
        try:
            proc1.wait(timeout=10)
        except:
            proc1.kill()

    # Two replicas using data parallelism
    if visible < 2:
        print(f"\n  [skip] DP=2 needs 2 GPUs but only {visible} exposed "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}).")
        return all_results
    print("\n--- Two replicas (DP=2, TP=1) ---")
    port2 = DEFAULT_PORT + 1
    env2 = os.environ.copy()
    cvd2 = gpu_string_for_subprocess(2)
    if cvd2:
        env2["CUDA_VISIBLE_DEVICES"] = cvd2
    proc2 = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
         "--model", SMALL_MODEL,
         "--host", "127.0.0.1",
         "--port", str(port2),
         "--gpu-memory-utilization", "0.7",
         "--data-parallel-size", "2"],
        env=env2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        wait_for_server("127.0.0.1", port2, proc2, timeout=300)
        bench2 = run_benchmark(port2, SMALL_MODEL, prompts)
        all_results["dp2"] = {"config": "DP=2, TP=1", "gpus": 2, **bench2}
        print(f"  Throughput: {bench2['throughput']:.1f} tok/s, "
              f"Wall: {bench2['wall_time']:.1f}s")
    finally:
        proc2.terminate()
        try:
            proc2.wait(timeout=10)
        except:
            proc2.kill()

    # Compute scaling efficiency
    if all_results.get("dp1") and all_results.get("dp2"):
        dp1_thr = all_results["dp1"]["throughput"]
        dp2_thr = all_results["dp2"]["throughput"]
        if dp1_thr > 0:
            all_results["scaling"] = {
                "dp1_throughput": dp1_thr,
                "dp2_throughput": dp2_thr,
                "speedup": dp2_thr / dp1_thr,
                "efficiency": (dp2_thr / dp1_thr) / 2 * 100,  # ideal = 2x
            }

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Throughput: DP=1 vs DP=2", "Latency CDF", "Request Throughput"],
    )

    configs = ["dp1", "dp2"]
    labels = [all_results.get(c, {}).get("config", c) for c in configs]
    bar_colors = [COLORS[0], COLORS[2]]

    # Plot 1: Throughput comparison
    throughputs = [all_results.get(c, {}).get("throughput", 0) for c in configs]
    fig.add_trace(
        go.Bar(x=labels, y=throughputs, marker_color=bar_colors,
               text=[f"{v:.1f}" for v in throughputs], textposition="auto"),
        row=1, col=1,
    )
    if "scaling" in all_results:
        fig.add_annotation(
            text=f"Speedup: {all_results['scaling']['speedup']:.2f}x<br>"
                 f"Efficiency: {all_results['scaling']['efficiency']:.1f}%",
            x=labels[1], y=max(throughputs) * 0.95,
            showarrow=False, font=dict(size=10),
            bgcolor="wheat", opacity=0.8,
            xref="x1", yref="y1",
        )

    # Plot 2: Latency CDF
    for i, (c, label) in enumerate(zip(configs, labels)):
        data = all_results.get(c, {})
        if data.get("results"):
            latencies = sorted([r["time"] for r in data["results"]])
            percentiles = np.linspace(0, 100, len(latencies)).tolist()
            fig.add_trace(
                go.Scatter(x=percentiles, y=latencies, mode="lines",
                           name=label, line=dict(color=bar_colors[i])),
                row=1, col=2,
            )

    # Plot 3: Requests/sec
    rps = [all_results.get(c, {}).get("requests_per_sec", 0) for c in configs]
    fig.add_trace(
        go.Bar(x=labels, y=rps, marker_color=bar_colors,
               text=[f"{v:.1f}" for v in rps], textposition="auto",
               showlegend=False),
        row=1, col=3,
    )

    fig.update_yaxes(title_text="Throughput (tokens/sec)", row=1, col=1)
    fig.update_xaxes(title_text="Percentile", row=1, col=2)
    fig.update_yaxes(title_text="Latency (seconds)", row=1, col=2)
    fig.update_yaxes(title_text="Requests/sec", row=1, col=3)

    fig.update_layout(
        title=f"Exp 14: Data Parallelism — {SMALL_MODEL}",
        template="plotly_white",
        height=500, width=1400,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 14: Data Parallelism with Load Balancing")
    print("=" * 60)

    all_results = run_experiment()

    headers = ["Config", "Throughput", "Req/s", "Avg Lat(s)", "P95 Lat(s)", "Wall(s)"]
    rows = []
    for key in ["dp1", "dp2"]:
        d = all_results.get(key, {})
        rows.append([
            d.get("config", key),
            d.get("throughput", 0),
            d.get("requests_per_sec", 0),
            d.get("avg_latency", 0),
            d.get("p95_latency", 0),
            d.get("wall_time", 0),
        ])
    print_summary_table(headers, rows)

    if "scaling" in all_results:
        s = all_results["scaling"]
        print(f"\nScaling: {s['speedup']:.2f}x speedup, {s['efficiency']:.1f}% efficiency")

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

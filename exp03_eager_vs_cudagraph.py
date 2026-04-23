#!/usr/bin/env python3
"""Experiment 3: Eager Mode vs CUDA Graph Capture.

vLLM technique: CUDA graph capture, --enforce-eager flag.

Goal: Quantify the tradeoff between startup time and decode speed. CUDA graphs
pre-record kernel launch sequences, eliminating per-step dispatch overhead at
the cost of longer warmup. This experiment sweeps batch sizes to find where
the speedup is largest (small batches where launch overhead dominates) and
where it diminishes (large batches where compute dominates).

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.5
  - Uses `vllm bench latency` CLI with --num-iters 5 --num-iters-warmup 2.
  - Sweeps batch sizes [1, 2, 4, 8, 16, 32, 64].
  - Run 1: --enforce-eager (no CUDA graphs).
  - Run 2: default mode (CUDA graphs captured and replayed).
  - Outputs: wall time, decode latency, and speedup factor per batch size.
"""

import os
import sys
import subprocess
import re
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, gpu_string_for_subprocess
from common.utils import timer, save_results, save_plot, print_summary_table, vllm_cli, COLORS

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


EXPERIMENT_NAME = "exp03_eager_vs_cudagraph"
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]
OUTPUT_LEN = 128
INPUT_LEN = 32


def run_bench_latency(batch_size, enforce_eager=False):
    env = os.environ.copy()
    cvd = gpu_string_for_subprocess(1)
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd
    cmd = [
        vllm_cli(), "bench", "latency",
        "--model", SMALL_MODEL, "--batch-size", str(batch_size),
        "--output-len", str(OUTPUT_LEN), "--input-len", str(INPUT_LEN),
        "--num-iters", "5", "--num-iters-warmup", "2",
        "--gpu-memory-utilization", "0.5",
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")
    mode = "eager" if enforce_eager else "cudagraph"
    print(f"  Running: batch_size={batch_size}, mode={mode}")
    t0 = time.perf_counter()
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    total_wall_time = time.perf_counter() - t0
    output = result.stdout + "\n" + result.stderr
    avg_latency = None
    for line in output.split("\n"):
        if "avg latency" in line.lower() or "average" in line.lower():
            nums = re.findall(r"[\d.]+", line)
            if nums:
                avg_latency = float(nums[-1])
                break
    return {"batch_size": batch_size, "mode": mode, "wall_time_s": total_wall_time,
            "avg_latency_s": avg_latency, "raw_output": output[-1500:]}


def run_experiment():
    results = {"eager": [], "cudagraph": []}
    for batch_size in BATCH_SIZES:
        results["eager"].append(run_bench_latency(batch_size, enforce_eager=True))
        results["cudagraph"].append(run_bench_latency(batch_size, enforce_eager=False))
    return results


def plot_results(results):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Total Wall Time (incl. startup)", "Decode Latency per Batch", "CUDA Graph Speedup"],
    )

    for mode, color in [("eager", COLORS[1]), ("cudagraph", COLORS[0])]:
        bs = [r["batch_size"] for r in results[mode]]
        wall = [r["wall_time_s"] for r in results[mode]]
        fig.add_trace(go.Scatter(
            x=bs, y=wall, mode="lines+markers", name=f"{mode} (wall)",
            line=dict(color=color), marker=dict(size=7),
        ), row=1, col=1)
        lat = [r["avg_latency_s"] for r in results[mode] if r["avg_latency_s"]]
        bs_lat = [r["batch_size"] for r in results[mode] if r["avg_latency_s"]]
        fig.add_trace(go.Scatter(
            x=bs_lat, y=lat, mode="lines+markers", name=f"{mode} (latency)",
            line=dict(color=color), marker=dict(size=7),
        ), row=1, col=2)

    eager_lat = [r["avg_latency_s"] for r in results["eager"] if r["avg_latency_s"]]
    graph_lat = [r["avg_latency_s"] for r in results["cudagraph"] if r["avg_latency_s"]]
    bs_e = [r["batch_size"] for r in results["eager"] if r["avg_latency_s"]]
    if eager_lat and graph_lat:
        n = min(len(eager_lat), len(graph_lat))
        speedups = [e / g if g > 0 else 1 for e, g in zip(eager_lat[:n], graph_lat[:n])]
        fig.add_trace(go.Bar(
            x=[str(b) for b in bs_e[:n]], y=speedups,
            marker_color=COLORS[2],
            text=[f"{s:.2f}x" for s in speedups], textposition="auto",
        ), row=1, col=3)
        fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=3)

    tickvals = BATCH_SIZES
    ticktext = [str(b) for b in BATCH_SIZES]
    fig.update_xaxes(
        type="log", title_text="Batch Size",
        tickmode="array", tickvals=tickvals, ticktext=ticktext,
        row=1, col=1,
    )
    fig.update_xaxes(
        type="log", title_text="Batch Size",
        tickmode="array", tickvals=tickvals, ticktext=ticktext,
        row=1, col=2,
    )
    fig.update_xaxes(title_text="Batch Size", row=1, col=3)
    fig.update_yaxes(title_text="Time (s)", row=1, col=1)
    fig.update_yaxes(title_text="Latency (s)", row=1, col=2)
    fig.update_yaxes(title_text="Speedup", row=1, col=3)
    fig.update_layout(
        title=f"Exp 3: Eager vs CUDA Graph — {SMALL_MODEL}",
        template="plotly_white", height=500, width=1400,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 3: Eager Mode vs CUDA Graph Capture")
    print("=" * 60)
    results = run_experiment()
    headers = ["Batch", "Eager Wall(s)", "Graph Wall(s)", "Eager Lat(s)", "Graph Lat(s)", "Speedup"]
    rows = []
    for e, g in zip(results["eager"], results["cudagraph"]):
        elat = e["avg_latency_s"] or 0
        glat = g["avg_latency_s"] or 0
        speedup = elat / glat if glat > 0 else "N/A"
        rows.append([e["batch_size"], e["wall_time_s"], g["wall_time_s"], elat, glat, speedup])
    print_summary_table(headers, rows)
    save_results(EXPERIMENT_NAME, results)
    plot_results(results)
    print("Done!")


if __name__ == "__main__":
    main()

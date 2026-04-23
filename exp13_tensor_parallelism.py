#!/usr/bin/env python3
"""Experiment 13: Tensor Parallelism Scaling.

vLLM technique: Tensor parallelism (TP), MultiProcExecutor, NCCL all-reduce.

Goal: Measure TP scaling efficiency on Qwen3-32B. TP shards model weights
across GPUs, reducing per-GPU memory and enabling larger batch sizes. But
each forward step requires an all-reduce across GPUs (NCCL), adding latency.
This experiment tests TP=2 and TP=4, computes scaling efficiency
(actual throughput / ideal throughput), and shows where communication overhead
limits further scaling.

Setup:
  - Model: Qwen3-32B (requires multi-GPU), gpu_memory_utilization=0.85
  - Uses `vllm bench latency` CLI with input_len=64, output_len=128.
  - Tests TP=[2, 4] across batch sizes [1, 8, 32].
  - Computes scaling efficiency = actual_throughput / (tp_ratio * base_throughput).
  - Outputs: latency and throughput vs batch size per TP, scaling efficiency plot.
"""

import os
import sys
import subprocess
import re
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import MEDIUM_MODEL, gpu_string_for_subprocess, get_visible_gpu_count
from common.utils import timer, save_results, save_plot, print_summary_table, vllm_cli

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from common.utils import COLORS


EXPERIMENT_NAME = "exp13_tensor_parallelism"

# Qwen3-32B needs ~64GB in bf16, so TP=1 won't fit on single 80GB with headroom.
# TP=2 minimum, TP=4 and TP=8 to test scaling.
TP_DEGREES = [2, 4]
BATCH_SIZES = [1, 8, 32]
OUTPUT_LEN = 128
INPUT_LEN = 64


def run_bench(model, tp, batch_size):
    """Run vllm bench latency with given TP and batch size."""
    env = os.environ.copy()
    cvd = gpu_string_for_subprocess(tp)
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd

    cmd = [
        vllm_cli(), "bench", "latency",
        "--model", model,
        "--tensor-parallel-size", str(tp),
        "--batch-size", str(batch_size),
        "--output-len", str(OUTPUT_LEN),
        "--input-len", str(INPUT_LEN),
        "--num-iters", "3",
        "--num-iters-warmup", "1",
        "--gpu-memory-utilization", "0.85",
    ]

    print(f"  TP={tp}, batch={batch_size}...", end=" ", flush=True)

    try:
        result = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=600,
        )
        output = result.stdout + "\n" + result.stderr

        avg_latency = None
        for line in output.split("\n"):
            if "avg latency" in line.lower() or "average" in line.lower():
                nums = re.findall(r"[\d.]+", line)
                if nums:
                    avg_latency = float(nums[-1])
                    break

        if avg_latency:
            throughput = (batch_size * OUTPUT_LEN) / avg_latency
            print(f"latency={avg_latency:.3f}s, throughput={throughput:.1f} tok/s")
        else:
            throughput = 0
            print(f"FAILED (exit={result.returncode})")
            # Surface root cause. For pydantic ValidationError the header line
            # is followed by several indented lines (field name, reason) that
            # don't contain the word "Error" — print the 15 lines after the
            # first Error hit as well as the usual error-line hits.
            lines = output.split("\n")
            anchor = None
            for i, ln in enumerate(lines):
                if ("Error" in ln or "RuntimeError" in ln
                        or "CUDA out of memory" in ln) and "INFO" not in ln:
                    anchor = i
                    break
            if anchor is not None:
                for ln in lines[anchor:anchor + 15]:
                    if ln.strip():
                        print(f"    {ln.rstrip()}")
            else:
                # No obvious error anchor — dump last 20 non-empty lines.
                tail = [ln for ln in lines if ln.strip()][-20:]
                for ln in tail:
                    print(f"    {ln.rstrip()}")

        return {
            "tp": tp,
            "batch_size": batch_size,
            "avg_latency_s": avg_latency,
            "throughput_tok_s": throughput,
        }
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return {"tp": tp, "batch_size": batch_size, "avg_latency_s": None, "throughput_tok_s": 0}
    except Exception as e:
        print(f"ERROR: {e}")
        return {"tp": tp, "batch_size": batch_size, "avg_latency_s": None, "throughput_tok_s": 0}


def run_experiment():
    results = []
    # Fails fast with a clear message if CUDA_VISIBLE_DEVICES is unset.
    visible = get_visible_gpu_count(strict=True)

    for tp in TP_DEGREES:
        if tp > visible:
            print(f"\n  [skip] TP={tp} requires {tp} GPUs but only "
                  f"{visible} are visible (CUDA_VISIBLE_DEVICES="
                  f"{os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}).")
            for batch_size in BATCH_SIZES:
                results.append({
                    "tp": tp, "batch_size": batch_size,
                    "avg_latency_s": None, "throughput_tok_s": 0,
                    "skipped": True,
                })
            continue
        for batch_size in BATCH_SIZES:
            r = run_bench(MEDIUM_MODEL, tp, batch_size)
            results.append(r)

    return results


def plot_results(results):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Latency vs Batch Size", "Throughput vs Batch Size", "TP Scaling Efficiency"],
    )

    # Group by TP degree
    by_tp = {}
    for r in results:
        by_tp.setdefault(r["tp"], []).append(r)

    # Plot 1: Latency vs batch size for each TP
    for i, (tp, tp_results) in enumerate(sorted(by_tp.items())):
        bs = [r["batch_size"] for r in tp_results if r["avg_latency_s"]]
        lats = [r["avg_latency_s"] for r in tp_results if r["avg_latency_s"]]
        if bs:
            fig.add_trace(
                go.Scatter(x=bs, y=lats, mode="lines+markers", name=f"TP={tp}",
                           marker=dict(size=6), line=dict(color=COLORS[i % len(COLORS)])),
                row=1, col=1,
            )

    # Plot 2: Throughput vs batch size for each TP
    for i, (tp, tp_results) in enumerate(sorted(by_tp.items())):
        bs = [r["batch_size"] for r in tp_results if r["throughput_tok_s"] > 0]
        thr = [r["throughput_tok_s"] for r in tp_results if r["throughput_tok_s"] > 0]
        if bs:
            fig.add_trace(
                go.Scatter(x=bs, y=thr, mode="lines+markers", name=f"TP={tp} ",
                           marker=dict(size=6, symbol="square"),
                           line=dict(color=COLORS[i % len(COLORS)]),
                           showlegend=False),
                row=1, col=2,
            )

    # Plot 3: Scaling efficiency
    tp_vals = sorted(by_tp.keys())
    if len(tp_vals) >= 2:
        base_tp = tp_vals[0]
        base_results = {r["batch_size"]: r for r in by_tp[base_tp]}
        for j, bs in enumerate(BATCH_SIZES):
            efficiencies = []
            tps_for_plot = []
            base_thr = base_results.get(bs, {}).get("throughput_tok_s", 0)
            if base_thr <= 0:
                continue
            for tp in tp_vals:
                tp_data = {r["batch_size"]: r for r in by_tp[tp]}
                thr = tp_data.get(bs, {}).get("throughput_tok_s", 0)
                if thr > 0:
                    ideal = base_thr * (tp / base_tp)
                    efficiency = thr / ideal * 100
                    efficiencies.append(efficiency)
                    tps_for_plot.append(tp)
            if efficiencies:
                fig.add_trace(
                    go.Scatter(x=tps_for_plot, y=efficiencies, mode="lines+markers",
                               name=f"batch={bs}",
                               marker=dict(size=6),
                               line=dict(color=COLORS[(j + 2) % len(COLORS)])),
                    row=1, col=3,
                )

        fig.add_hline(y=100, line_dash="dash", line_color="gray", row=1, col=3)

    fig.update_xaxes(title_text="Batch Size", row=1, col=1)
    fig.update_yaxes(title_text="Latency (seconds)", row=1, col=1)
    fig.update_xaxes(title_text="Batch Size", row=1, col=2)
    fig.update_yaxes(title_text="Throughput (tokens/sec)", row=1, col=2)
    fig.update_xaxes(title_text="TP Degree", row=1, col=3)
    fig.update_yaxes(title_text="Scaling Efficiency (%)", row=1, col=3)

    fig.update_layout(
        title="Exp 13: Tensor Parallelism — Qwen3-32B",
        template="plotly_white",
        height=500, width=1400,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 13: Tensor Parallelism Scaling")
    print("=" * 60)
    print(f"Model: {MEDIUM_MODEL}")
    print(f"TP degrees: {TP_DEGREES}")
    print(f"Batch sizes: {BATCH_SIZES}")
    print()

    results = run_experiment()

    headers = ["TP", "Batch", "Latency(s)", "Throughput(tok/s)"]
    rows = [[r["tp"], r["batch_size"], r["avg_latency_s"] or "N/A", r["throughput_tok_s"]]
            for r in results]
    print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, results)
    plot_results(results)
    print("Done!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment 15: Pipeline Parallelism.

vLLM technique: Pipeline parallelism (PP), pipeline bubble overhead.

Goal: Compare TP=4 (all sharding) vs TP=2+PP=2 (mixed) on the same 4 GPUs.
PP splits model layers across GPU groups, enabling larger models but
introducing pipeline bubbles (idle time between stages). TP is preferred
within a node due to fast NVLink, while PP is typically used across nodes.
This experiment quantifies the latency and throughput penalty of PP bubbles.

Setup:
  - Model: Qwen3-32B, gpu_memory_utilization=0.85, 4 GPUs total.
  - Uses `vllm bench latency` CLI with input_len=64, output_len=128.
  - Config 1: TP=4, PP=1 (pure tensor parallelism).
  - Config 2: TP=2, PP=2 (mixed tensor + pipeline parallelism).
  - Sweeps batch sizes [1, 8, 32].
  - Outputs: latency and throughput comparison across configs.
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


EXPERIMENT_NAME = "exp15_pipeline_parallelism"
BATCH_SIZES = [1, 8, 32]
OUTPUT_LEN = 128
INPUT_LEN = 64

# Configurations to test
CONFIGS = [
    {"tp": 4, "pp": 1, "label": "TP=4, PP=1", "gpus": 4},
    {"tp": 2, "pp": 2, "label": "TP=2, PP=2", "gpus": 4},
]


def run_bench(model, tp, pp, batch_size):
    """Run vllm bench latency with given TP/PP and batch size."""
    n_gpus = tp * pp
    env = os.environ.copy()
    cvd = gpu_string_for_subprocess(n_gpus)
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd

    cmd = [
        vllm_cli(), "bench", "latency",
        "--model", model,
        "--tensor-parallel-size", str(tp),
        "--pipeline-parallel-size", str(pp),
        "--batch-size", str(batch_size),
        "--output-len", str(OUTPUT_LEN),
        "--input-len", str(INPUT_LEN),
        "--num-iters", "3",
        "--num-iters-warmup", "1",
        "--gpu-memory-utilization", "0.85",
    ]

    print(f"  TP={tp}, PP={pp}, batch={batch_size}...", end=" ", flush=True)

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
                tail = [ln for ln in lines if ln.strip()][-20:]
                for ln in tail:
                    print(f"    {ln.rstrip()}")

        return {
            "tp": tp, "pp": pp, "batch_size": batch_size,
            "avg_latency_s": avg_latency,
            "throughput_tok_s": throughput,
        }
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return {"tp": tp, "pp": pp, "batch_size": batch_size,
                "avg_latency_s": None, "throughput_tok_s": 0}


def run_experiment():
    all_results = {}
    # Fails fast with a clear message if CUDA_VISIBLE_DEVICES is unset.
    visible = get_visible_gpu_count(strict=True)

    for config in CONFIGS:
        label = config["label"]
        need = config["tp"] * config["pp"]
        print(f"\n--- {label} ---")
        if need > visible:
            print(f"  [skip] {label} needs {need} GPUs but only {visible} "
                  f"are visible (CUDA_VISIBLE_DEVICES="
                  f"{os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}).")
            all_results[label] = [
                {"tp": config["tp"], "pp": config["pp"], "batch_size": bs,
                 "avg_latency_s": None, "throughput_tok_s": 0, "skipped": True}
                for bs in BATCH_SIZES
            ]
            continue
        results = []
        for bs in BATCH_SIZES:
            r = run_bench(MEDIUM_MODEL, config["tp"], config["pp"], bs)
            results.append(r)
        all_results[label] = results

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Latency: TP-only vs TP+PP", "Throughput: TP-only vs TP+PP"],
    )

    color_map = {"TP=4, PP=1": COLORS[0], "TP=2, PP=2": COLORS[4]}

    # Plot 1: Latency comparison
    for label, results in all_results.items():
        bs = [r["batch_size"] for r in results if r["avg_latency_s"]]
        lats = [r["avg_latency_s"] for r in results if r["avg_latency_s"]]
        if bs:
            fig.add_trace(
                go.Scatter(x=bs, y=lats, mode="lines+markers", name=label,
                           marker=dict(size=6),
                           line=dict(color=color_map.get(label, "gray"))),
                row=1, col=1,
            )

    # Plot 2: Throughput comparison
    for label, results in all_results.items():
        bs = [r["batch_size"] for r in results if r["throughput_tok_s"] > 0]
        thr = [r["throughput_tok_s"] for r in results if r["throughput_tok_s"] > 0]
        if bs:
            fig.add_trace(
                go.Scatter(x=bs, y=thr, mode="lines+markers", name=label + " ",
                           marker=dict(size=6, symbol="square"),
                           line=dict(color=color_map.get(label, "gray")),
                           showlegend=False),
                row=1, col=2,
            )

    fig.update_xaxes(title_text="Batch Size", row=1, col=1)
    fig.update_yaxes(title_text="Latency (seconds)", row=1, col=1)
    fig.update_xaxes(title_text="Batch Size", row=1, col=2)
    fig.update_yaxes(title_text="Throughput (tokens/sec)", row=1, col=2)

    fig.update_layout(
        title="Exp 15: Pipeline Parallelism — Qwen3-32B",
        template="plotly_white",
        height=500, width=1100,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 15: Pipeline Parallelism")
    print("=" * 60)
    print(f"Model: {MEDIUM_MODEL}")
    print(f"Configs: {[c['label'] for c in CONFIGS]}")

    all_results = run_experiment()

    for label, results in all_results.items():
        print(f"\n--- {label} ---")
        headers = ["Batch", "Latency(s)", "Throughput(tok/s)"]
        rows = [[r["batch_size"], r["avg_latency_s"] or "N/A", r["throughput_tok_s"]]
                for r in results]
        print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

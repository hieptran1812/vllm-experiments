#!/usr/bin/env python3
"""Experiment 9: Batching Saturation Point (B_sat).

vLLM technique: Latency-throughput tradeoff, HBM bandwidth saturation.

Goal: Find B_sat — the critical batch size where decode step time transitions
from flat (HBM bandwidth-bound, weight I/O dominates) to linear growth
(compute-bound, FLOPs dominate). Below B_sat, adding more sequences to the
batch is essentially "free". Above B_sat, each additional sequence increases
per-step latency linearly. This knee point defines the optimal operating
region for maximizing throughput without degrading latency.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.85
  - Uses `vllm bench latency` CLI with input_len=32, output_len=128.
  - Sweeps batch sizes [1, 2, 4, 8, 16, 32, 64, 128, 256].
  - Derives per-step decode time = latency / output_len.
  - Heuristic B_sat detection: first batch size where step time > 1.2x minimum.
  - Outputs: step time and throughput vs batch size with B_sat marker.
"""

import os
import sys
import subprocess
import re
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, MEDIUM_MODEL, gpu_string_for_subprocess
from common.utils import timer, save_results, save_plot, print_summary_table, vllm_cli, COLORS

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


EXPERIMENT_NAME = "exp09_batch_saturation"
BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
OUTPUT_LEN = 128
INPUT_LEN = 32


def run_latency_bench(model, batch_size):
    """Run vllm bench latency for a single batch size and parse results."""
    env = os.environ.copy()
    cvd = gpu_string_for_subprocess(1)
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd

    cmd = [
        vllm_cli(), "bench", "latency",
        "--model", model,
        "--batch-size", str(batch_size),
        "--output-len", str(OUTPUT_LEN),
        "--input-len", str(INPUT_LEN),
        "--num-iters", "5",
        "--num-iters-warmup", "2",
        "--gpu-memory-utilization", "0.85",
    ]

    print(f"  batch_size={batch_size}...", end=" ", flush=True)
    try:
        result = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=600,
        )
        output = result.stdout + "\n" + result.stderr

        # Parse average latency
        avg_latency = None
        for line in output.split("\n"):
            if "avg latency" in line.lower() or "average" in line.lower():
                nums = re.findall(r"[\d.]+", line)
                if nums:
                    avg_latency = float(nums[-1])
                    break

        if avg_latency is not None:
            # Per-token decode time = total_latency / output_len
            per_token_time = avg_latency / OUTPUT_LEN
            # Tokens/sec for this batch = batch_size / per_token_time
            throughput = batch_size / per_token_time if per_token_time > 0 else 0
            # Step time = per_token_time (one step generates one token per sequence)
            step_time = per_token_time

            print(f"latency={avg_latency:.4f}s, step_time={step_time*1000:.2f}ms, "
                  f"throughput={throughput:.1f} tok/s")
        else:
            step_time = throughput = 0
            print(f"FAILED to parse (exit code {result.returncode})")

        return {
            "batch_size": batch_size,
            "avg_latency_s": avg_latency,
            "step_time_ms": step_time * 1000 if avg_latency else None,
            "throughput_tok_s": throughput,
        }

    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return {
            "batch_size": batch_size,
            "avg_latency_s": None,
            "step_time_ms": None,
            "throughput_tok_s": 0,
        }
    except Exception as e:
        print(f"ERROR: {e}")
        return {
            "batch_size": batch_size,
            "avg_latency_s": None,
            "step_time_ms": None,
            "throughput_tok_s": 0,
        }


def find_bsat(results):
    """Heuristic to find B_sat: the batch size where step_time starts growing significantly."""
    valid = [(r["batch_size"], r["step_time_ms"])
             for r in results if r["step_time_ms"] is not None]
    if len(valid) < 3:
        return None

    # Find where step time increases by >20% from the minimum
    min_step = min(st for _, st in valid)
    for bs, st in valid:
        if st > min_step * 1.2:
            return bs
    return valid[-1][0]  # all flat


def run_experiment():
    all_results = {}

    # Small model
    print(f"\n--- Small model: {SMALL_MODEL} ---")
    small_results = []
    for bs in BATCH_SIZES:
        r = run_latency_bench(SMALL_MODEL, bs)
        small_results.append(r)
    all_results["small"] = {
        "model": SMALL_MODEL,
        "results": small_results,
        "bsat": find_bsat(small_results),
    }

    # NOTE: Medium model (32B) may not fit on single GPU for large batches.
    # Uncomment below to test with TP=2+ if desired.
    # print(f"\n--- Medium model: {MEDIUM_MODEL} ---")
    # ... (would need TP=2 at minimum for Qwen3-32B)

    return all_results


def plot_results(all_results):
    """Generate B_sat visualization."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Decode Step Time vs Batch Size", "Throughput vs Batch Size"],
    )

    for color_idx, (model_key, data) in enumerate(all_results.items()):
        results = data["results"]
        bsat = data["bsat"]
        model_name = data["model"].split("/")[-1]

        valid = [(r["batch_size"], r["step_time_ms"], r["throughput_tok_s"])
                 for r in results if r["step_time_ms"] is not None]

        if not valid:
            continue

        batch_sizes, step_times, throughputs = zip(*valid)

        # Plot 1: Step time vs batch size
        fig.add_trace(
            go.Scatter(
                x=list(batch_sizes), y=list(step_times),
                mode="lines+markers", name=model_name,
                marker=dict(size=6, color=COLORS[color_idx % len(COLORS)]),
                line=dict(color=COLORS[color_idx % len(COLORS)]),
                legendgroup=model_name, showlegend=True,
            ),
            row=1, col=1,
        )
        if bsat:
            fig.add_vline(
                x=bsat, line_dash="dash", line_color=COLORS[(color_idx + 1) % len(COLORS)],
                opacity=0.5, row=1, col=1,
                annotation_text=f"B_sat={bsat}", annotation_position="top right",
            )

        # Plot 2: Throughput vs batch size
        fig.add_trace(
            go.Scatter(
                x=list(batch_sizes), y=list(throughputs),
                mode="lines+markers", name=model_name,
                marker=dict(size=6, symbol="square", color=COLORS[color_idx % len(COLORS)]),
                line=dict(color=COLORS[color_idx % len(COLORS)]),
                legendgroup=model_name, showlegend=False,
            ),
            row=1, col=2,
        )
        if bsat:
            fig.add_vline(
                x=bsat, line_dash="dash", line_color=COLORS[(color_idx + 1) % len(COLORS)],
                opacity=0.5, row=1, col=2,
                annotation_text=f"B_sat={bsat}", annotation_position="top right",
            )

    # Annotations
    fig.add_annotation(
        text=(
            "Below B_sat: HBM bandwidth-bound<br>"
            "(step time flat, GPU underutilized)<br><br>"
            "Above B_sat: Compute-bound<br>"
            "(step time grows linearly)"
        ),
        x=0.05, y=0.95, xref="x domain", yref="y domain",
        showarrow=False, font=dict(size=10),
        bgcolor="wheat", opacity=0.8,
        row=1, col=1,
    )
    fig.add_annotation(
        text="Throughput plateaus<br>when compute-bound",
        x=0.6, y=0.3, xref="x2 domain", yref="y2 domain",
        showarrow=False, font=dict(size=10),
        bgcolor="wheat", opacity=0.8,
    )

    tickvals = BATCH_SIZES
    ticktext = [str(b) for b in BATCH_SIZES]
    fig.update_xaxes(
        title_text="Batch Size", type="log",
        tickmode="array", tickvals=tickvals, ticktext=ticktext,
        row=1, col=1,
    )
    fig.update_xaxes(
        title_text="Batch Size", type="log",
        tickmode="array", tickvals=tickvals, ticktext=ticktext,
        row=1, col=2,
    )
    fig.update_yaxes(title_text="Step Time (ms)", row=1, col=1)
    fig.update_yaxes(title_text="Throughput (tokens/sec)", row=1, col=2)

    fig.update_layout(
        title="Exp 9: Batch Saturation Point (B_sat)",
        template="plotly_white",
        height=600, width=1400,
    )

    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 9: Batching Saturation Point (B_sat)")
    print("=" * 60)
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Output length: {OUTPUT_LEN} tokens")
    print()

    all_results = run_experiment()

    # Summary table
    for _, data in all_results.items():
        print(f"\n--- {data['model']} ---")
        print(f"Estimated B_sat: {data['bsat']}")
        headers = ["Batch", "Step Time (ms)", "Throughput (tok/s)", "Latency (s)"]
        rows = []
        for r in data["results"]:
            rows.append([
                r["batch_size"],
                r["step_time_ms"] or "N/A",
                r["throughput_tok_s"],
                r["avg_latency_s"] or "N/A",
            ])
        print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

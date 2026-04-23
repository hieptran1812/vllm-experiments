#!/usr/bin/env python3
"""Experiment 10: N-gram Speculative Decoding.

vLLM technique: N-gram draft model, prompt lookup speculation.

Goal: Measure how n-gram speculation speeds up generation by proposing k tokens
from repeating patterns in the already-generated text. The target model verifies
all k tokens in a single forward pass. This experiment compares speedup on
repetitive content (code — high acceptance) vs creative text (low acceptance),
and sweeps num_speculative_tokens and ngram_prompt_lookup_max to find the
optimal configuration.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7, temperature=0.0
  - Baseline: no speculation on 8 code prompts and 8 creative prompts.
  - Speculation: --speculative-model [ngram] --ngram-prompt-lookup-max 4.
  - Sweeps num_speculative_tokens [2, 3, 5, 8] on code prompts.
  - Sweeps ngram_prompt_lookup_max [2, 3, 4] on code prompts.
  - Tests k=3 and k=5 on creative prompts for comparison.
  - Outputs: speedup bars, code vs creative comparison, throughput, lookup window effect.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.prompts import CODE_PROMPTS, CREATIVE_PROMPTS
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client, COLORS,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


EXPERIMENT_NAME = "exp10_speculative_ngram"
MAX_TOKENS = 256
NUM_SPEC_TOKENS_SWEEP = [2, 3, 5, 8]
NGRAM_MAX_SWEEP = [2, 3, 4]


def run_benchmark(prompts, label, extra_args=None):
    """Run a set of prompts and collect timing data."""
    port = DEFAULT_PORT + abs(hash(label)) % 100

    args = ["--gpu-memory-utilization", "0.7"]
    if extra_args:
        args.extend(extra_args)

    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=args,
        num_gpus=1,
    )

    try:
        client = get_openai_client(port)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        results = []
        for i, prompt in enumerate(prompts):
            t0 = time.perf_counter()
            ttft = None
            tokens = []
            itls = []
            last_t = None

            stream = client.completions.create(
                model=SMALL_MODEL,
                prompt=prompt,
                max_tokens=MAX_TOKENS,
                stream=True,
                temperature=0.0,  # greedy for fair comparison
            )
            for chunk in stream:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                    last_t = now
                else:
                    itls.append(now - last_t)
                    last_t = now
                if chunk.choices and chunk.choices[0].text:
                    tokens.append(chunk.choices[0].text)

            total = time.perf_counter() - t0
            results.append({
                "idx": i,
                "ttft": ttft or total,
                "total_time": total,
                "num_tokens": len(tokens),
                "avg_itl": np.mean(itls) if itls else 0,
                "p50_itl": np.median(itls) if itls else 0,
            })

        avg_ttft = np.mean([r["ttft"] for r in results])
        avg_total = np.mean([r["total_time"] for r in results])
        avg_tokens = np.mean([r["num_tokens"] for r in results])
        total_tokens = sum(r["num_tokens"] for r in results)
        throughput = total_tokens / sum(r["total_time"] for r in results) if results else 0

        return {
            "label": label,
            "avg_ttft": avg_ttft,
            "avg_total_time": avg_total,
            "avg_tokens": avg_tokens,
            "throughput": throughput,
            "results": results,
        }
    finally:
        stop_server(proc)


def run_experiment():
    all_results = {}

    # Baseline: no speculation
    print("\n--- Baseline (no speculation) — Code prompts ---")
    all_results["baseline_code"] = run_benchmark(CODE_PROMPTS[:8], "baseline_code")

    print("\n--- Baseline (no speculation) — Creative prompts ---")
    all_results["baseline_creative"] = run_benchmark(CREATIVE_PROMPTS[:8], "baseline_creative")

    # N-gram speculation on code prompts (high repetition)
    print("\n--- N-gram speculation — Code prompts ---")
    for n_spec in NUM_SPEC_TOKENS_SWEEP:
        label = f"ngram_code_k{n_spec}"
        print(f"\n  num_speculative_tokens={n_spec}")
        all_results[label] = run_benchmark(
            CODE_PROMPTS[:8], label,
            extra_args=[
                "--speculative-config",
                f'{{"method": "ngram", "num_speculative_tokens": {n_spec}, "prompt_lookup_max": 4}}',
            ],
        )

    # N-gram speculation on creative prompts (low repetition)
    print("\n--- N-gram speculation — Creative prompts ---")
    for n_spec in [3, 5]:
        label = f"ngram_creative_k{n_spec}"
        print(f"\n  num_speculative_tokens={n_spec}")
        all_results[label] = run_benchmark(
            CREATIVE_PROMPTS[:8], label,
            extra_args=[
                "--speculative-config",
                f'{{"method": "ngram", "num_speculative_tokens": {n_spec}, "prompt_lookup_max": 4}}',
            ],
        )

    # Vary ngram_prompt_lookup_max
    print("\n--- Varying ngram_prompt_lookup_max ---")
    for ngram_max in NGRAM_MAX_SWEEP:
        label = f"ngram_code_max{ngram_max}"
        print(f"\n  ngram_prompt_lookup_max={ngram_max}")
        all_results[label] = run_benchmark(
            CODE_PROMPTS[:8], label,
            extra_args=[
                "--speculative-config",
                f'{{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": {ngram_max}}}',
            ],
        )

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Code Prompts: N-gram Speculation Speedup",
            "Code vs Creative: N-gram Effectiveness",
            "Code Prompts: Throughput",
            "Effect of Lookup Window Size",
        ],
    )

    # Plot 1: Code prompts -- speedup vs num_speculative_tokens
    baseline_code_time = all_results["baseline_code"]["avg_total_time"]
    k_values = NUM_SPEC_TOKENS_SWEEP
    speedups = []
    for k in k_values:
        key = f"ngram_code_k{k}"
        if key in all_results:
            speedups.append(baseline_code_time / all_results[key]["avg_total_time"])
        else:
            speedups.append(1.0)
    fig.add_trace(
        go.Bar(
            x=[str(k) for k in k_values], y=speedups,
            marker_color=COLORS[2], opacity=0.8,
            text=[f"{v:.2f}x" for v in speedups], textposition="auto",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=1)

    # Plot 2: Code vs Creative comparison
    categories = ["Code (k=3)", "Code (k=5)", "Creative (k=3)", "Creative (k=5)"]
    times = []
    baselines = []
    for key, bl_key in [
        ("ngram_code_k3", "baseline_code"),
        ("ngram_code_k5", "baseline_code"),
        ("ngram_creative_k3", "baseline_creative"),
        ("ngram_creative_k5", "baseline_creative"),
    ]:
        if key in all_results:
            times.append(all_results[key]["avg_total_time"])
            baselines.append(all_results[bl_key]["avg_total_time"])
        else:
            times.append(0)
            baselines.append(1)

    speedups_mixed = [b / t if t > 0 else 0 for b, t in zip(baselines, times)]
    bar_colors = [COLORS[2], COLORS[2], COLORS[4], COLORS[4]]
    fig.add_trace(
        go.Bar(
            x=categories, y=speedups_mixed,
            marker_color=bar_colors, opacity=0.8,
            text=[f"{v:.2f}x" for v in speedups_mixed], textposition="auto",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=2)

    # Plot 3: Throughput comparison
    labels = ["Baseline", "k=2", "k=3", "k=5", "k=8"]
    keys = ["baseline_code"] + [f"ngram_code_k{k}" for k in NUM_SPEC_TOKENS_SWEEP]
    throughputs = [all_results[k]["throughput"] for k in keys if k in all_results]
    valid_labels = [l for l, k in zip(labels, keys) if k in all_results]
    fig.add_trace(
        go.Bar(
            x=valid_labels, y=throughputs,
            marker_color=COLORS[0], opacity=0.8,
            showlegend=False,
        ),
        row=2, col=1,
    )

    # Plot 4: Varying ngram_prompt_lookup_max
    ngram_labels = [str(m) for m in NGRAM_MAX_SWEEP]
    ngram_times = []
    for m in NGRAM_MAX_SWEEP:
        key = f"ngram_code_max{m}"
        if key in all_results:
            ngram_times.append(all_results[key]["avg_total_time"])
        else:
            ngram_times.append(0)
    ngram_speedups = [baseline_code_time / t if t > 0 else 0 for t in ngram_times]
    fig.add_trace(
        go.Bar(
            x=ngram_labels, y=ngram_speedups,
            marker_color=COLORS[3], opacity=0.8,
            showlegend=False,
        ),
        row=2, col=2,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=2, col=2)

    fig.update_xaxes(title_text="num_speculative_tokens (k)", row=1, col=1)
    fig.update_yaxes(title_text="Speedup vs baseline", row=1, col=1)
    fig.update_yaxes(title_text="Speedup vs baseline", row=1, col=2)
    fig.update_yaxes(title_text="Throughput (tokens/sec)", row=2, col=1)
    fig.update_xaxes(title_text="ngram_prompt_lookup_max", row=2, col=2)
    fig.update_yaxes(title_text="Speedup vs baseline", row=2, col=2)

    fig.update_layout(
        title=f"Exp 10: N-gram Speculative Decoding -- {SMALL_MODEL}",
        template="plotly_white",
        height=1200, width=1400,
    )

    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 10: N-gram Speculative Decoding")
    print("=" * 60)

    all_results = run_experiment()

    # Summary
    print("\n--- Results Summary ---")
    headers = ["Config", "Avg Time(s)", "Throughput", "Avg TTFT(s)", "Avg Tokens"]
    rows = []
    for key, data in sorted(all_results.items()):
        rows.append([
            key, data["avg_total_time"], data["throughput"],
            data["avg_ttft"], data["avg_tokens"],
        ])
    print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

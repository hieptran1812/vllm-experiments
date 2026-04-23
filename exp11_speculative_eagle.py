#!/usr/bin/env python3
"""Experiment 11: EAGLE Speculative Decoding.

vLLM technique: EAGLE draft model (trained lightweight MLP).

Goal: Compare a trained draft model (EAGLE) against n-gram speculation.
EAGLE replaces the full transformer stack with a lightweight MLP trained to
predict the next tokens, achieving higher acceptance rates on diverse text
at the cost of additional model memory. If no EAGLE model is available,
this experiment falls back to comparing n-gram speculation across content
types to illustrate where trained drafters would help most.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7, temperature=0.0
  - Checks HuggingFace for EAGLE-compatible draft models.
  - If found: runs EAGLE speculation benchmarks.
  - Fallback: compares baseline vs n-gram k=3 and k=5 on 8 code and 8 creative
    prompts each, measuring avg time and speedup.
  - Outputs: speedup bars by content type.
"""

import os
import sys
import time
import subprocess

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


EXPERIMENT_NAME = "exp11_speculative_eagle"
MAX_TOKENS = 256

# EAGLE draft models -- check HuggingFace for availability
# Common pattern: yuhuili/EAGLE-{model_name}
# For Qwen models, you may need to search for compatible EAGLE checkpoints
EAGLE_CANDIDATES = [
    # Add EAGLE model paths here if available
]


def check_eagle_availability():
    """Check if any EAGLE models are available."""
    for model_path in EAGLE_CANDIDATES:
        if os.path.exists(model_path):
            return model_path
    # Try HuggingFace
    try:
        result = subprocess.run(
            [sys.executable, "-c",
             "from huggingface_hub import list_models; "
             "models = list(list_models(search='EAGLE-Qwen', limit=5)); "
             f"print([m.modelId for m in models])"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            print(f"  Available EAGLE models on HuggingFace: {result.stdout.strip()}")
    except Exception:
        pass
    return None


def run_small_draft_model_comparison(prompts, label_prefix):
    """Compare using a smaller model as draft vs no speculation."""
    all_results = {}

    # Baseline
    print(f"\n  [{label_prefix}] Baseline (no speculation)...")
    port = DEFAULT_PORT
    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=["--gpu-memory-utilization", "0.7"],
        num_gpus=1,
    )
    try:
        client = get_openai_client(port)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        results = []
        for prompt in prompts:
            t0 = time.perf_counter()
            resp = client.completions.create(
                model=SMALL_MODEL, prompt=prompt,
                max_tokens=MAX_TOKENS, temperature=0.0,
            )
            elapsed = time.perf_counter() - t0
            n_tok = resp.usage.completion_tokens if resp.usage else 0
            results.append({"time": elapsed, "tokens": n_tok})

        all_results["baseline"] = {
            "avg_time": np.mean([r["time"] for r in results]),
            "avg_tokens": np.mean([r["tokens"] for r in results]),
            "total_tokens": sum(r["tokens"] for r in results),
            "results": results,
        }
    finally:
        stop_server(proc)

    # N-gram speculation as comparison (since EAGLE may not be available)
    for k in [3, 5]:
        print(f"\n  [{label_prefix}] N-gram k={k}...")
        port_k = DEFAULT_PORT + k
        proc_k = start_vllm_server(
            SMALL_MODEL, port=port_k,
            extra_args=[
                "--gpu-memory-utilization", "0.7",
                "--speculative-config",
                f'{{"method": "ngram", "num_speculative_tokens": {k}, "prompt_lookup_max": 4}}',
            ],
            num_gpus=1,
        )
        try:
            client = get_openai_client(port_k)
            client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

            results = []
            for prompt in prompts:
                t0 = time.perf_counter()
                resp = client.completions.create(
                    model=SMALL_MODEL, prompt=prompt,
                    max_tokens=MAX_TOKENS, temperature=0.0,
                )
                elapsed = time.perf_counter() - t0
                n_tok = resp.usage.completion_tokens if resp.usage else 0
                results.append({"time": elapsed, "tokens": n_tok})

            all_results[f"ngram_k{k}"] = {
                "avg_time": np.mean([r["time"] for r in results]),
                "avg_tokens": np.mean([r["tokens"] for r in results]),
                "total_tokens": sum(r["tokens"] for r in results),
                "results": results,
            }
        finally:
            stop_server(proc_k)

    return all_results


def run_experiment():
    all_results = {}

    # Check for EAGLE models
    eagle_model = check_eagle_availability()

    if eagle_model:
        print(f"\nFound EAGLE model: {eagle_model}")
        # TODO: Run EAGLE-specific benchmarks
    else:
        print("\nNo EAGLE model found. Running draft model comparison instead.")
        print("To test EAGLE, download a compatible model:")
        print("  pip install huggingface_hub")
        print("  huggingface-cli download yuhuili/EAGLE-Qwen2-7B-Instruct")
        print()

    # Run comparison with code prompts
    print("--- Code prompts ---")
    all_results["code"] = run_small_draft_model_comparison(
        CODE_PROMPTS[:8], "code",
    )

    # Run comparison with creative prompts
    print("\n--- Creative prompts ---")
    all_results["creative"] = run_small_draft_model_comparison(
        CREATIVE_PROMPTS[:8], "creative",
    )

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            f"{cat.title()} Prompts" for cat in all_results.keys()
        ],
    )

    for col_idx, (category, data) in enumerate(all_results.items(), start=1):
        methods = list(data.keys())
        avg_times = [data[m]["avg_time"] for m in methods]
        baseline_time = data.get("baseline", {}).get("avg_time", 1)
        speedups = [baseline_time / t if t > 0 else 0 for t in avg_times]

        bar_colors = [
            "#9E9E9E" if m == "baseline" else COLORS[2]
            for m in methods
        ]
        fig.add_trace(
            go.Bar(
                x=methods, y=speedups,
                marker_color=bar_colors, opacity=0.8,
                text=[f"{v:.2f}x" for v in speedups], textposition="auto",
                showlegend=False,
            ),
            row=1, col=col_idx,
        )
        fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=col_idx)
        fig.update_yaxes(title_text="Speedup vs Baseline", row=1, col=col_idx)

    fig.update_layout(
        title=f"Exp 11: Speculative Decoding Comparison -- {SMALL_MODEL}",
        template="plotly_white",
        height=600, width=1400,
    )

    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 11: EAGLE Speculative Decoding")
    print("=" * 60)

    all_results = run_experiment()

    for category, data in all_results.items():
        print(f"\n--- {category.title()} Prompts ---")
        headers = ["Method", "Avg Time(s)", "Avg Tokens", "Speedup"]
        rows = []
        baseline_time = data.get("baseline", {}).get("avg_time", 1)
        for method, stats in data.items():
            speedup = baseline_time / stats["avg_time"] if stats["avg_time"] > 0 else 0
            rows.append([method, stats["avg_time"], stats["avg_tokens"], f"{speedup:.2f}x"])
        print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

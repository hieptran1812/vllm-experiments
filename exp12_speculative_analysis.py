#!/usr/bin/env python3
"""Experiment 12: Speculative Decoding Acceptance Analysis.

vLLM technique: Rejection sampling, acceptance probability.

Goal: Empirically verify that speculative decoding is provably lossless — the
output distribution is identical with or without speculation. This experiment
generates many samples under both modes, compares their word-frequency
distributions via KL divergence, and uses a self-KL baseline as reference.
The speedup comes purely from parallelizing draft verification, not from
changing the distribution.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7
  - Fixed prompt (binary search implementation), temperature=0.8, top_p=0.95.
  - Collects 50 completions without speculation (baseline).
  - Collects 50 completions with n-gram speculation (k=5).
  - Computes word-frequency distributions and KL divergence.
  - Self-KL: splits baseline in half as reference for expected divergence.
  - Outputs: latency histograms, token count distributions, KL comparison, speedup.
"""

import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client, COLORS,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


EXPERIMENT_NAME = "exp12_speculative_analysis"
MAX_TOKENS = 128
NUM_SAMPLES = 50  # Number of completions to compare distributions

FIXED_PROMPT = (
    "Write a Python function that implements binary search. "
    "Include docstring and type hints."
)


def collect_samples(port, model, prompt, n_samples, max_tokens, label):
    """Collect n_samples completions and return token-level statistics."""
    client = get_openai_client(port)

    # Warmup
    client.completions.create(model=model, prompt="Hello", max_tokens=5)

    all_texts = []
    all_times = []
    all_token_counts = []

    for i in range(n_samples):
        t0 = time.perf_counter()
        resp = client.completions.create(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.8,  # Non-zero to test distribution preservation
            top_p=0.95,
        )
        elapsed = time.perf_counter() - t0
        text = resp.choices[0].text
        n_tokens = resp.usage.completion_tokens if resp.usage else len(text.split())

        all_texts.append(text)
        all_times.append(elapsed)
        all_token_counts.append(n_tokens)

        if (i + 1) % 10 == 0:
            print(f"  [{label}] {i+1}/{n_samples} samples collected")

    return {
        "texts": all_texts,
        "times": all_times,
        "token_counts": all_token_counts,
    }


def compute_token_distribution(texts):
    """Compute word frequency distribution from a set of texts."""
    word_counter = Counter()
    for text in texts:
        words = text.lower().split()
        word_counter.update(words)
    total = sum(word_counter.values())
    # Normalize to probabilities
    dist = {w: c / total for w, c in word_counter.items()}
    return dist


def kl_divergence(p_dist, q_dist):
    """Compute KL divergence D(P || Q) for word distributions."""
    all_words = set(p_dist.keys()) | set(q_dist.keys())
    eps = 1e-10
    kl = 0.0
    for w in all_words:
        p = p_dist.get(w, eps)
        q = q_dist.get(w, eps)
        if p > eps:
            kl += p * np.log(p / q)
    return kl


def run_experiment():
    all_results = {}

    # Baseline: no speculation
    print("\n--- Collecting baseline samples (no speculation) ---")
    port_base = DEFAULT_PORT
    proc_base = start_vllm_server(
        SMALL_MODEL, port=port_base,
        extra_args=["--gpu-memory-utilization", "0.7"],
        num_gpus=1,
    )
    try:
        baseline_data = collect_samples(
            port_base, SMALL_MODEL, FIXED_PROMPT,
            NUM_SAMPLES, MAX_TOKENS, "baseline",
        )
        all_results["baseline"] = baseline_data
    finally:
        stop_server(proc_base)

    # N-gram speculation
    print("\n--- Collecting speculative samples (n-gram, k=5) ---")
    port_spec = DEFAULT_PORT + 1
    proc_spec = start_vllm_server(
        SMALL_MODEL, port=port_spec,
        extra_args=[
            "--gpu-memory-utilization", "0.7",
            "--speculative-config",
            '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_max": 4}',
        ],
        num_gpus=1,
    )
    try:
        spec_data = collect_samples(
            port_spec, SMALL_MODEL, FIXED_PROMPT,
            NUM_SAMPLES, MAX_TOKENS, "speculative",
        )
        all_results["speculative"] = spec_data
    finally:
        stop_server(proc_spec)

    # Compute distributions
    base_dist = compute_token_distribution(baseline_data["texts"])
    spec_dist = compute_token_distribution(spec_data["texts"])

    # KL divergence (should be very small if distributions match)
    kl_base_spec = kl_divergence(base_dist, spec_dist)
    kl_spec_base = kl_divergence(spec_dist, base_dist)

    # Self-KL: split baseline in half and compute KL between halves
    half = NUM_SAMPLES // 2
    base_half1_dist = compute_token_distribution(baseline_data["texts"][:half])
    base_half2_dist = compute_token_distribution(baseline_data["texts"][half:])
    kl_self = kl_divergence(base_half1_dist, base_half2_dist)

    all_results["analysis"] = {
        "kl_baseline_vs_spec": kl_base_spec,
        "kl_spec_vs_baseline": kl_spec_base,
        "kl_self_baseline": kl_self,
        "avg_time_baseline": np.mean(baseline_data["times"]),
        "avg_time_speculative": np.mean(spec_data["times"]),
        "speedup": np.mean(baseline_data["times"]) / np.mean(spec_data["times"]),
        "avg_tokens_baseline": np.mean(baseline_data["token_counts"]),
        "avg_tokens_speculative": np.mean(spec_data["token_counts"]),
    }

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Latency Distribution",
            "Token Count Distribution",
            "Distribution Similarity (lower = more similar)",
            f"Speed Comparison (Speedup: {all_results['analysis']['speedup']:.2f}x)",
        ],
    )
    analysis = all_results["analysis"]

    # Plot 1: Latency distribution comparison
    fig.add_trace(
        go.Histogram(
            x=all_results["baseline"]["times"],
            nbinsx=20, opacity=0.6,
            marker_color=COLORS[0], name="Baseline",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=all_results["speculative"]["times"],
            nbinsx=20, opacity=0.6,
            marker_color=COLORS[2], name="Speculative",
        ),
        row=1, col=1,
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Generation Time (seconds)", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    # Plot 2: Token count distribution
    fig.add_trace(
        go.Histogram(
            x=all_results["baseline"]["token_counts"],
            nbinsx=20, opacity=0.6,
            marker_color=COLORS[0], name="Baseline",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Histogram(
            x=all_results["speculative"]["token_counts"],
            nbinsx=20, opacity=0.6,
            marker_color=COLORS[2], name="Speculative",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig.update_xaxes(title_text="Number of Output Tokens", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=2)

    # Plot 3: KL divergence comparison
    kl_labels = ["Self-KL<br>(baseline halves)", "Baseline vs Spec", "Spec vs Baseline"]
    kl_values = [
        analysis["kl_self_baseline"],
        analysis["kl_baseline_vs_spec"],
        analysis["kl_spec_vs_baseline"],
    ]
    kl_colors = ["#9E9E9E", COLORS[4], COLORS[4]]
    fig.add_trace(
        go.Bar(
            x=kl_labels, y=kl_values,
            marker_color=kl_colors, opacity=0.8,
            text=[f"{v:.4f}" for v in kl_values], textposition="auto",
            showlegend=False,
        ),
        row=2, col=1,
    )
    fig.update_yaxes(title_text="KL Divergence", row=2, col=1)
    fig.add_annotation(
        text=(
            "If speculation is lossless,<br>"
            "Baseline-vs-Spec KL should be<br>"
            "similar to Self-KL"
        ),
        x=0.05, y=0.95, xref="x3 domain", yref="y3 domain",
        showarrow=False, font=dict(size=9),
        bgcolor="wheat", opacity=0.8,
    )

    # Plot 4: Speed comparison
    methods = ["Baseline", "Speculative"]
    avg_times = [analysis["avg_time_baseline"], analysis["avg_time_speculative"]]
    speed_colors = [COLORS[0], COLORS[2]]
    fig.add_trace(
        go.Bar(
            x=methods, y=avg_times,
            marker_color=speed_colors, opacity=0.8,
            text=[f"{v:.3f}" for v in avg_times], textposition="auto",
            showlegend=False,
        ),
        row=2, col=2,
    )
    fig.update_yaxes(title_text="Avg Generation Time (seconds)", row=2, col=2)

    fig.update_layout(
        title=f"Exp 12: Speculative Decoding Acceptance Analysis -- {SMALL_MODEL}",
        template="plotly_white",
        height=1200, width=1400,
    )

    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 12: Speculative Decoding Acceptance Analysis")
    print("=" * 60)

    all_results = run_experiment()
    analysis = all_results["analysis"]

    print_summary_table(
        ["Metric", "Baseline", "Speculative"],
        [
            ["Avg time (s)", analysis["avg_time_baseline"], analysis["avg_time_speculative"]],
            ["Avg tokens", analysis["avg_tokens_baseline"], analysis["avg_tokens_speculative"]],
            ["Speedup", "-", f"{analysis['speedup']:.2f}x"],
        ],
    )

    print(f"\nDistribution Analysis:")
    print(f"  KL(baseline || speculative) = {analysis['kl_baseline_vs_spec']:.6f}")
    print(f"  KL(speculative || baseline) = {analysis['kl_spec_vs_baseline']:.6f}")
    print(f"  KL(baseline_half1 || half2) = {analysis['kl_self_baseline']:.6f}  (self-KL reference)")
    print(f"\n  If spec KL ~ self KL, speculation is preserving the distribution.")

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

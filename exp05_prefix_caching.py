#!/usr/bin/env python3
"""Experiment 5: Prefix Caching — Shared System Prompts.

vLLM technique: Automatic Prefix Caching (APC), hash-based block reuse.

Goal: Demonstrate how APC eliminates redundant prefill computation when
multiple requests share the same prompt prefix (e.g., a system prompt).
vLLM hashes 16-token blocks and reuses cached KV vectors on cache hits.
This experiment compares TTFT with/without caching and sweeps prefix length
to show that longer shared prefixes yield proportionally larger savings.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7
  - Uses a ~3000-char system prompt shared across 20 unique user queries.
  - Run 1: vllm serve without prefix caching, 20 sequential streaming requests.
  - Run 2: vllm serve with --enable-prefix-caching, same 20 requests.
  - Run 3: prefix length sweep [64, 128, 256, 512 words] with caching enabled.
  - Outputs: TTFT per request, TTFT statistics, TTFT vs prefix length.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.prompts import LONG_SYSTEM_PROMPT, SYSTEM_PROMPT_QUERIES
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client, COLORS,
)

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

EXPERIMENT_NAME = "exp05_prefix_caching"
MAX_TOKENS = 128
NUM_QUERIES = 20


def build_prompts(system_prompt, queries):
    return [f"{system_prompt}\n\nUser: {q}\n\nAssistant:" for q in queries[:NUM_QUERIES]]


def run_with_config(enable_prefix_caching, label):
    port = DEFAULT_PORT + (1 if enable_prefix_caching else 0)
    extra_args = ["--gpu-memory-utilization", "0.7"]
    if enable_prefix_caching:
        extra_args.append("--enable-prefix-caching")
    proc = start_vllm_server(SMALL_MODEL, port=port, extra_args=extra_args, num_gpus=1)
    try:
        client = get_openai_client(port)
        prompts = build_prompts(LONG_SYSTEM_PROMPT, SYSTEM_PROMPT_QUERIES)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)
        results = []
        for i, prompt in enumerate(prompts):
            t0 = time.perf_counter()
            ttft = None
            stream = client.completions.create(model=SMALL_MODEL, prompt=prompt, max_tokens=MAX_TOKENS, stream=True)
            tokens = []
            for chunk in stream:
                if ttft is None: ttft = time.perf_counter() - t0
                if chunk.choices and chunk.choices[0].text: tokens.append(chunk.choices[0].text)
            total = time.perf_counter() - t0
            results.append({"request_idx": i, "ttft": ttft or total, "total_time": total, "num_tokens": len(tokens)})
            print(f"  [{label}] Request {i}: TTFT={results[-1]['ttft']:.4f}s")
        ttfts = [r["ttft"] for r in results]
        return {"label": label, "prefix_caching": enable_prefix_caching, "results": results,
                "avg_ttft": np.mean(ttfts), "p50_ttft": np.median(ttfts), "p95_ttft": np.percentile(ttfts, 95),
                "first_ttft": ttfts[0], "rest_avg_ttft": np.mean(ttfts[1:]) if len(ttfts) > 1 else ttfts[0],
                "total_generation_time": sum(r["total_time"] for r in results)}
    finally:
        stop_server(proc)


def run_prefix_length_sweep():
    base_tokens = LONG_SYSTEM_PROMPT.split()
    prefix_lengths = [64, 128, 256, 512]
    sweep_results = []
    for plen in prefix_lengths:
        prefix = " ".join(base_tokens[:min(plen, len(base_tokens))])
        prompts = [f"{prefix}\n\nUser: {q}\n\nAssistant:" for q in SYSTEM_PROMPT_QUERIES[:5]]
        port = DEFAULT_PORT + 10
        proc = start_vllm_server(SMALL_MODEL, port=port,
                                 extra_args=["--gpu-memory-utilization", "0.7", "--enable-prefix-caching"],
                                 num_gpus=1)
        try:
            client = get_openai_client(port)
            client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)
            ttfts = []
            for prompt in prompts:
                t0 = time.perf_counter()
                stream = client.completions.create(model=SMALL_MODEL, prompt=prompt, max_tokens=64, stream=True)
                ttft = None
                for chunk in stream:
                    if ttft is None: ttft = time.perf_counter() - t0
                ttfts.append(ttft or (time.perf_counter() - t0))
            sweep_results.append({"prefix_words": plen, "avg_ttft": np.mean(ttfts),
                                  "first_ttft": ttfts[0], "cached_avg_ttft": np.mean(ttfts[1:]) if len(ttfts) > 1 else ttfts[0]})
        finally:
            stop_server(proc)
    return sweep_results


def plot_results(no_cache, with_cache, sweep=None):
    titles = ["TTFT per Request", "TTFT Statistics"]
    if sweep: titles.append("TTFT vs Prefix Length")
    fig = make_subplots(rows=1, cols=len(titles), subplot_titles=titles)

    nc_ttfts = [r["ttft"] for r in no_cache["results"]]
    wc_ttfts = [r["ttft"] for r in with_cache["results"]]
    x = list(range(len(nc_ttfts)))
    fig.add_trace(go.Scatter(x=x, y=nc_ttfts, mode="lines+markers", name="No cache", line=dict(color=COLORS[1]), marker=dict(size=5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=wc_ttfts, mode="lines+markers", name="Prefix cache", line=dict(color=COLORS[2]), marker=dict(size=5)), row=1, col=1)
    fig.update_xaxes(title_text="Request Index", row=1, col=1)
    fig.update_yaxes(title_text="TTFT (s)", row=1, col=1)

    metrics = ["Avg TTFT", "P50 TTFT", "P95 TTFT", "First TTFT", "Rest Avg"]
    nc_vals = [no_cache["avg_ttft"], no_cache["p50_ttft"], no_cache["p95_ttft"], no_cache["first_ttft"], no_cache["rest_avg_ttft"]]
    wc_vals = [with_cache["avg_ttft"], with_cache["p50_ttft"], with_cache["p95_ttft"], with_cache["first_ttft"], with_cache["rest_avg_ttft"]]
    fig.add_trace(go.Bar(name="No cache", x=metrics, y=nc_vals, marker_color=COLORS[1]), row=1, col=2)
    fig.add_trace(go.Bar(name="Prefix cache", x=metrics, y=wc_vals, marker_color=COLORS[2]), row=1, col=2)

    if sweep and len(titles) > 2:
        plens = [s["prefix_words"] for s in sweep]
        fig.add_trace(go.Scatter(x=plens, y=[s["first_ttft"] for s in sweep], mode="lines+markers",
                                 name="Cold (first)", line=dict(color=COLORS[4])), row=1, col=3)
        fig.add_trace(go.Scatter(x=plens, y=[s["cached_avg_ttft"] for s in sweep], mode="lines+markers",
                                 name="Warm (cached)", line=dict(color=COLORS[2])), row=1, col=3)
        fig.update_xaxes(title_text="Prefix Length (words)", row=1, col=3)

    fig.update_layout(title=f"Exp 5: Prefix Caching — {SMALL_MODEL}", template="plotly_white",
                      height=500, width=500 * len(titles), barmode="group")
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 5: Prefix Caching — Shared System Prompts")
    print("=" * 60)
    print("\n--- Without prefix caching ---")
    no_cache = run_with_config(False, "no_cache")
    print("\n--- With prefix caching ---")
    with_cache = run_with_config(True, "with_cache")
    print("\n--- Prefix length sweep ---")
    sweep = run_prefix_length_sweep()

    speedup = no_cache["rest_avg_ttft"] / with_cache["rest_avg_ttft"] if with_cache["rest_avg_ttft"] > 0 else 0
    print_summary_table(
        ["Metric", "No Cache", "With Cache", "Speedup"],
        [["Avg TTFT (s)", no_cache["avg_ttft"], with_cache["avg_ttft"], f"{no_cache['avg_ttft']/with_cache['avg_ttft']:.2f}x"],
         ["First TTFT (s)", no_cache["first_ttft"], with_cache["first_ttft"], "~1.0x"],
         ["Rest Avg TTFT (s)", no_cache["rest_avg_ttft"], with_cache["rest_avg_ttft"], f"{speedup:.2f}x"],
         ["Total Time (s)", no_cache["total_generation_time"], with_cache["total_generation_time"],
          f"{no_cache['total_generation_time']/with_cache['total_generation_time']:.2f}x"]])

    save_results(EXPERIMENT_NAME, {"no_cache": no_cache, "with_cache": with_cache, "prefix_length_sweep": sweep})
    plot_results(no_cache, with_cache, sweep)
    print("Done!")


if __name__ == "__main__":
    main()

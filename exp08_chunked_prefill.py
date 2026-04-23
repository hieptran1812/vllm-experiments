#!/usr/bin/env python3
"""Experiment 8: Chunked Prefill — Taming Long Prompts.

vLLM technique: Chunked prefill, --long-prefill-token-threshold.

Goal: Demonstrate how chunked prefill prevents long prompts from monopolizing
engine steps. Without chunking, a single 8K-token prefill blocks all other
requests until it finishes. With chunking, long prefills are split into
smaller chunks interleaved with decode steps, dramatically reducing TTFT
for short requests that arrive alongside long ones.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7
  - Workload: 5 long prompts (~4000 words) + 20 short prompts, all concurrent.
  - Config 1: --max-num-batched-tokens 65536 (effectively no chunking).
  - Config 2: default chunked prefill.
  - Config 3: --long-prefill-token-threshold 256 (aggressive chunking).
  - Outputs: short/long request TTFT comparison, per-request scatter plot.
"""

import os
import sys
import time
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.prompts import SHORT_PROMPTS
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client,
    COLORS,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


EXPERIMENT_NAME = "exp08_chunked_prefill"
MAX_TOKENS = 64

# Number of long vs short requests
N_LONG = 5
N_SHORT = 20

# Long prompt length (in words — ~2x in tokens)
LONG_PROMPT_WORDS = 4000


def build_prompts():
    """Build a mix of long and short prompts.

    Each long prompt has a unique leading topic and per-request marker so that
    prefix caching cannot collapse the N_LONG prefills into a single cache hit
    — we want every long prompt to actually exercise the prefill path that
    chunked-prefill is supposed to tame.
    """
    long_topics = [
        "distributed consensus and the Raft protocol",
        "database query optimization and index structures",
        "TCP congestion control and modern network stacks",
        "compiler design and static single assignment form",
        "GPU architecture and memory hierarchy tradeoffs",
        "filesystem journaling and crash-consistency guarantees",
        "Kubernetes scheduling and resource quotas",
        "cryptographic hashing and Merkle tree applications",
    ]
    padding_variants = [
        ("In distributed systems, consensus algorithms like Paxos and Raft ensure "
         "nodes agree on a single value. The CAP theorem states that a system can "
         "only guarantee two of consistency, availability, and partition tolerance. "),
        ("Modern databases use B-trees, LSM-trees, and hash indexes for fast lookup. "
         "Query planners estimate cardinalities and pick join orders to minimize "
         "intermediate result size under memory and IO constraints. "),
        ("Network stacks layer congestion control, flow control, and retransmission "
         "over unreliable packet delivery. Algorithms like BBR and CUBIC respond to "
         "loss and RTT signals to maximize goodput without starving other flows. "),
        ("Compilers lower source code through progressively simpler intermediate "
         "representations. SSA form gives each variable a single definition site "
         "which enables precise dataflow analyses and aggressive optimizations. "),
    ]

    prompts = []
    for i in range(N_LONG):
        topic = long_topics[i % len(long_topics)]
        base = (
            f"[document {i}] The following is an extensive technical document "
            f"specifically about {topic}. "
        )
        padding = padding_variants[i % len(padding_variants)]
        body = padding * (LONG_PROMPT_WORDS // len(padding.split()))
        text = base + body + f"\n\nBased on the above, briefly summarize item {i}:"
        prompts.append({"text": text, "category": "long", "idx": i})

    # Short prompts drawn from a larger pool and uniquely tagged
    for i in range(N_SHORT):
        base = SHORT_PROMPTS[i % len(SHORT_PROMPTS)]
        prompts.append({
            "text": f"[q{i}] {base}",
            "category": "short",
            "idx": N_LONG + i,
        })

    return prompts


def run_benchmark(prompts, label, extra_server_args=None):
    """Run the benchmark with given server configuration."""
    port = DEFAULT_PORT + hash(label) % 100

    # Disable prefix caching so we isolate the effect of chunked prefill
    # (otherwise cache hits on repeated prefixes would mask the TTFT signal).
    args = ["--gpu-memory-utilization", "0.7", "--no-enable-prefix-caching"]
    if extra_server_args:
        args.extend(extra_server_args)

    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=args,
        num_gpus=1,
    )

    try:
        client = get_openai_client(port)
        # Warmup
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)
        time.sleep(1)

        results = []

        def send_request(prompt_info):
            t0 = time.perf_counter()
            ttft = None
            tokens = []
            try:
                stream = client.completions.create(
                    model=SMALL_MODEL,
                    prompt=prompt_info["text"],
                    max_tokens=MAX_TOKENS,
                    stream=True,
                )
                for chunk in stream:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    if chunk.choices and chunk.choices[0].text:
                        tokens.append(chunk.choices[0].text)
                total = time.perf_counter() - t0
                return {
                    "idx": prompt_info["idx"],
                    "category": prompt_info["category"],
                    "ttft": ttft or total,
                    "total_time": total,
                    "num_tokens": len(tokens),
                    "ok": True,
                }
            except Exception as e:
                return {
                    "idx": prompt_info["idx"],
                    "category": prompt_info["category"],
                    "ttft": 0, "total_time": time.perf_counter() - t0,
                    "num_tokens": 0, "ok": False, "error": str(e),
                }

        # Submit all simultaneously
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futures = [pool.submit(send_request, p) for p in prompts]
            results = [f.result() for f in futures]
        wall_time = time.perf_counter() - t_start

        ok = [r for r in results if r["ok"]]
        short_ok = [r for r in ok if r["category"] == "short"]
        long_ok = [r for r in ok if r["category"] == "long"]

        return {
            "label": label,
            "wall_time": wall_time,
            "short_avg_ttft": np.mean([r["ttft"] for r in short_ok]) if short_ok else 0,
            "short_p95_ttft": np.percentile([r["ttft"] for r in short_ok], 95) if short_ok else 0,
            "short_max_ttft": max([r["ttft"] for r in short_ok]) if short_ok else 0,
            "long_avg_ttft": np.mean([r["ttft"] for r in long_ok]) if long_ok else 0,
            "long_p95_ttft": np.percentile([r["ttft"] for r in long_ok], 95) if long_ok else 0,
            "results": results,
        }

    finally:
        stop_server(proc)


def run_experiment():
    prompts = build_prompts()
    print(f"Prompts: {N_LONG} long (~{LONG_PROMPT_WORDS} words), {N_SHORT} short")

    all_results = {}

    # Config 1: No chunking (very high max_num_batched_tokens)
    print("\n--- No chunked prefill (max_num_batched_tokens=65536) ---")
    all_results["no_chunk"] = run_benchmark(
        prompts, "no_chunk",
        extra_server_args=["--max-num-batched-tokens", "65536"],
    )

    # Config 2: Default chunked prefill
    print("\n--- Default chunked prefill ---")
    all_results["default_chunk"] = run_benchmark(
        prompts, "default_chunk",
    )

    # Config 3: Aggressive chunking
    print("\n--- Aggressive chunking (long-prefill-token-threshold=256) ---")
    all_results["aggressive_chunk"] = run_benchmark(
        prompts, "aggressive_chunk",
        extra_server_args=["--long-prefill-token-threshold", "256"],
    )

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            "Short Requests: TTFT",
            "Long Requests: TTFT",
            "All Requests: TTFT",
        ],
    )

    configs = list(all_results.keys())
    config_labels = ["No Chunking", "Default Chunk", "Aggressive Chunk"]

    # Plot 1: Short request TTFT comparison
    short_ttfts = [all_results[c]["short_avg_ttft"] for c in configs]
    short_p95 = [all_results[c]["short_p95_ttft"] for c in configs]
    fig.add_trace(go.Bar(
        x=config_labels, y=short_ttfts,
        name="Avg TTFT (short)", marker_color=COLORS[2],
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=config_labels, y=short_p95,
        name="P95 TTFT (short)", marker_color=COLORS[4],
    ), row=1, col=1)

    # Plot 2: Long request TTFT comparison
    long_ttfts = [all_results[c]["long_avg_ttft"] for c in configs]
    long_p95 = [all_results[c]["long_p95_ttft"] for c in configs]
    fig.add_trace(go.Bar(
        x=config_labels, y=long_ttfts,
        name="Avg TTFT (long)", marker_color=COLORS[0],
    ), row=1, col=2)
    fig.add_trace(go.Bar(
        x=config_labels, y=long_p95,
        name="P95 TTFT (long)", marker_color=COLORS[3],
    ), row=1, col=2)

    # Plot 3: TTFT scatter per request
    scatter_colors = [COLORS[1], COLORS[2], COLORS[0]]
    for cfg, label, color in zip(configs, config_labels, scatter_colors):
        data = all_results[cfg]
        short_r = [r for r in data["results"] if r["ok"] and r["category"] == "short"]
        long_r = [r for r in data["results"] if r["ok"] and r["category"] == "long"]
        fig.add_trace(go.Scatter(
            x=[r["idx"] for r in short_r], y=[r["ttft"] for r in short_r],
            mode="markers", name=f"{label} (short)",
            marker=dict(color=color, size=7, symbol="circle", opacity=0.6),
        ), row=1, col=3)
        fig.add_trace(go.Scatter(
            x=[r["idx"] for r in long_r], y=[r["ttft"] for r in long_r],
            mode="markers", name=f"{label} (long)",
            marker=dict(color=color, size=10, symbol="triangle-up", opacity=0.6),
        ), row=1, col=3)

    fig.update_yaxes(title_text="TTFT (seconds)", row=1, col=1)
    fig.update_yaxes(title_text="TTFT (seconds)", row=1, col=2)
    fig.update_xaxes(title_text="Request Index", row=1, col=3)
    fig.update_yaxes(title_text="TTFT (seconds)", row=1, col=3)

    fig.update_layout(
        title=f"Exp 8: Chunked Prefill — {SMALL_MODEL}",
        template="plotly_white",
        height=500,
        width=1500,
        barmode="group",
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 8: Chunked Prefill — Taming Long Prompts")
    print("=" * 60)

    all_results = run_experiment()

    # Summary
    headers = ["Config", "Short Avg TTFT", "Short P95 TTFT", "Long Avg TTFT", "Wall Time"]
    rows = []
    for key in all_results:
        d = all_results[key]
        rows.append([
            d["label"],
            d["short_avg_ttft"],
            d["short_p95_ttft"],
            d["long_avg_ttft"],
            d["wall_time"],
        ])
    print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

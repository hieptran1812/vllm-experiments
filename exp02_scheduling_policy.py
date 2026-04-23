#!/usr/bin/env python3
"""Experiment 2: Scheduling — FCFS vs Priority.

vLLM technique: Scheduler, FCFS queue vs priority heap.

Goal: Observe how the scheduling policy affects fairness across request classes.
FCFS processes requests in arrival order — long prompts block short ones
(head-of-line blocking). Priority scheduling uses a heap to serve
high-priority requests first, enabling per-class latency SLOs. This experiment
measures the TTFT distribution for short/medium/long/very_long prompts under
both policies.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7
  - Generates 50 prompts in 4 categories: short (~20 words), medium (~200),
    long (~1000), very_long (~3000).
  - Run 1: vllm serve with default FCFS scheduling, all 50 requests concurrent.
  - Run 2: vllm serve with --scheduling-policy priority, same requests.
  - Outputs: box plots of TTFT per category, CDF curves comparing policies.
"""

import os
import sys
import time
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client, COLORS,
)

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


EXPERIMENT_NAME = "exp02_scheduling_policy"
MAX_TOKENS = 64

PROMPT_CONFIGS = [
    {"length": "short", "prefix_words": 10, "count": 15},
    {"length": "medium", "prefix_words": 100, "count": 15},
    {"length": "long", "prefix_words": 500, "count": 10},
    {"length": "very_long", "prefix_words": 1500, "count": 10},
]


def generate_prompts():
    prompts = []
    for config in PROMPT_CONFIGS:
        for i in range(config["count"]):
            base = f"Explain topic {i} about {config['length']} subjects. "
            padding = "This is additional context. " * (config["prefix_words"] // 5)
            prompt = base + padding + "\n\nProvide a concise answer:"
            prompts.append({
                "text": prompt, "category": config["length"],
                "approx_tokens": config["prefix_words"] * 2,
            })
    return prompts


def run_with_scheduling(policy, prompts, port):
    client = get_openai_client(port)
    client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

    def send_request(idx, prompt_info):
        t0 = time.perf_counter()
        ttft = None
        try:
            stream = client.completions.create(
                model=SMALL_MODEL, prompt=prompt_info["text"],
                max_tokens=MAX_TOKENS, stream=True,
            )
            tokens = []
            for chunk in stream:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                if chunk.choices and chunk.choices[0].text:
                    tokens.append(chunk.choices[0].text)
            total = time.perf_counter() - t0
            return {"idx": idx, "category": prompt_info["category"],
                    "approx_input_tokens": prompt_info["approx_tokens"],
                    "ttft": ttft or total, "total_time": total,
                    "num_output_tokens": len(tokens), "ok": True}
        except Exception as e:
            return {"idx": idx, "category": prompt_info["category"],
                    "approx_input_tokens": prompt_info["approx_tokens"],
                    "ttft": 0, "total_time": time.perf_counter() - t0,
                    "num_output_tokens": 0, "ok": False, "error": str(e)}

    t_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [pool.submit(send_request, i, p) for i, p in enumerate(prompts)]
        results = [f.result() for f in futures]
    wall_time = time.perf_counter() - t_start
    return results, wall_time


def run_experiment():
    prompts = generate_prompts()
    all_results = {}

    print("\n--- FCFS Scheduling ---")
    port_fcfs = DEFAULT_PORT
    proc_fcfs = start_vllm_server(
        SMALL_MODEL, port=port_fcfs,
        extra_args=["--gpu-memory-utilization", "0.7"], num_gpus=1,
    )
    try:
        fcfs_results, fcfs_wall = run_with_scheduling("fcfs", prompts, port_fcfs)
        all_results["fcfs"] = {"policy": "fcfs", "results": fcfs_results, "wall_time": fcfs_wall}
    finally:
        stop_server(proc_fcfs)

    print("\n--- Priority Scheduling ---")
    port_prio = DEFAULT_PORT + 1
    proc_prio = start_vllm_server(
        SMALL_MODEL, port=port_prio,
        extra_args=["--gpu-memory-utilization", "0.7", "--scheduling-policy", "priority"],
        num_gpus=1,
    )
    try:
        prio_results, prio_wall = run_with_scheduling("priority", prompts, port_prio)
        all_results["priority"] = {"policy": "priority", "results": prio_results, "wall_time": prio_wall}
    finally:
        stop_server(proc_prio)

    return all_results


def plot_results(all_results):
    categories = ["short", "medium", "long", "very_long"]
    cat_colors = {"short": COLORS[2], "medium": COLORS[0], "long": COLORS[4], "very_long": COLORS[1]}

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["FCFS — TTFT by Category", "Priority — TTFT by Category",
                        "FCFS — Total Time", "Priority — Total Time"],
    )

    for col, policy_name in enumerate(["fcfs", "priority"], start=1):
        data = all_results[policy_name]
        results = [r for r in data["results"] if r["ok"]]
        for cat in categories:
            cat_r = [r for r in results if r["category"] == cat]
            if cat_r:
                ttfts = [r["ttft"] for r in cat_r]
                fig.add_trace(go.Box(
                    y=ttfts, name=cat, marker_color=cat_colors[cat],
                    legendgroup=cat, showlegend=(col == 1),
                ), row=1, col=col)
                totals = [r["total_time"] for r in cat_r]
                fig.add_trace(go.Box(
                    y=totals, name=cat, marker_color=cat_colors[cat],
                    legendgroup=cat, showlegend=False,
                ), row=2, col=col)

    fig.update_yaxes(title_text="TTFT (s)", row=1, col=1)
    fig.update_yaxes(title_text="Total Time (s)", row=2, col=1)
    fig.update_layout(
        title=f"Exp 2: FCFS vs Priority Scheduling — {SMALL_MODEL}",
        template="plotly_white", height=800, width=1200, boxmode="group",
    )
    save_plot(fig, EXPERIMENT_NAME)

    # CDF plot
    fig2 = go.Figure()
    for policy_name in ["fcfs", "priority"]:
        results = [r for r in all_results[policy_name]["results"] if r["ok"]]
        for cat in categories:
            ttfts = sorted([r["ttft"] for r in results if r["category"] == cat])
            if ttfts:
                pcts = np.linspace(0, 100, len(ttfts))
                dash = "solid" if policy_name == "fcfs" else "dash"
                fig2.add_trace(go.Scatter(
                    x=pcts, y=ttfts, mode="lines",
                    name=f"{policy_name}/{cat}",
                    line=dict(color=cat_colors[cat], dash=dash),
                ))
    fig2.update_layout(
        title="TTFT CDF by Policy and Category",
        xaxis_title="Percentile", yaxis_title="TTFT (s)",
        template="plotly_white", height=500, width=900,
    )
    save_plot(fig2, EXPERIMENT_NAME, "cdf")


def main():
    print("=" * 60)
    print("Experiment 2: Scheduling — FCFS vs Priority")
    print("=" * 60)

    all_results = run_experiment()

    categories = ["short", "medium", "long", "very_long"]
    for policy_name, data in all_results.items():
        results = [r for r in data["results"] if r["ok"]]
        print(f"\n--- {policy_name.upper()} (wall time: {data['wall_time']:.2f}s) ---")
        headers = ["Category", "Count", "Avg TTFT", "P50 TTFT", "P95 TTFT", "Avg Total"]
        rows = []
        for cat in categories:
            cat_results = [r for r in results if r["category"] == cat]
            if cat_results:
                ttfts = [r["ttft"] for r in cat_results]
                totals = [r["total_time"] for r in cat_results]
                rows.append([cat, len(cat_results), np.mean(ttfts), np.median(ttfts),
                             np.percentile(ttfts, 95), np.mean(totals)])
        print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

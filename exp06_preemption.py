#!/usr/bin/env python3
"""Experiment 6: KV Cache Pressure & Preemption.

vLLM technique: Preemption (recompute), free_block_queue, memory pressure.

Goal: Observe what happens when the KV cache runs out of blocks. The scheduler
preempts lower-priority requests and recomputes their KV from scratch, causing
TTFT spikes and ITL jitter. This experiment deliberately restricts memory
(low gpu_memory_utilization) and increases concurrency to trigger preemption,
then compares against a high-memory control to quantify the degradation.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, max_tokens=1024 (long outputs).
  - Config 1: gpu_memory_utilization=0.3 (low — induces preemption).
  - Config 2: gpu_memory_utilization=0.85 (high — control).
  - Sweeps concurrency [1, 2, 4, 8, 16, 32] with streaming requests.
  - Records per-request TTFT, ITL, ITL std (jitter).
  - Outputs: TTFT, P95 TTFT, avg ITL, ITL jitter vs concurrency for both configs.
"""

import os
import sys
import time
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client,
    COLORS,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


EXPERIMENT_NAME = "exp06_preemption"
MAX_TOKENS = 1024  # Long outputs to consume many KV blocks
CONCURRENCY_LEVELS = [1, 2, 4, 8, 16, 32]

# Low utilization to create pressure; high utilization as control
MEMORY_CONFIGS = [
    {"util": 0.3, "label": "Low (0.3)"},
    {"util": 0.85, "label": "High (0.85)"},
]


def run_concurrent_requests(port, model, num_concurrent, max_tokens):
    """Submit num_concurrent requests simultaneously and collect latencies."""
    client = get_openai_client(port)

    prompts = [
        f"Write a detailed essay about topic number {i}. "
        "Cover all aspects thoroughly with examples and explanations."
        for i in range(num_concurrent)
    ]

    results = []

    def send_request(idx, prompt):
        t0 = time.perf_counter()
        ttft = None
        tokens = []
        itls = []
        last_token_time = None

        try:
            stream = client.completions.create(
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                stream=True,
                temperature=0.7,
            )
            for chunk in stream:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                    last_token_time = now
                else:
                    itls.append(now - last_token_time)
                    last_token_time = now
                if chunk.choices and chunk.choices[0].text:
                    tokens.append(chunk.choices[0].text)

            total = time.perf_counter() - t0
            return {
                "idx": idx,
                "ttft": ttft or total,
                "total_time": total,
                "num_tokens": len(tokens),
                "avg_itl": np.mean(itls) if itls else 0,
                "p95_itl": np.percentile(itls, 95) if len(itls) > 1 else 0,
                "max_itl": max(itls) if itls else 0,
                "itl_std": np.std(itls) if len(itls) > 1 else 0,
                "ok": True,
            }
        except Exception as e:
            return {
                "idx": idx,
                "ttft": 0,
                "total_time": time.perf_counter() - t0,
                "num_tokens": 0,
                "avg_itl": 0,
                "p95_itl": 0,
                "max_itl": 0,
                "itl_std": 0,
                "ok": False,
                "error": str(e),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_concurrent) as pool:
        futures = [pool.submit(send_request, i, p) for i, p in enumerate(prompts)]
        results = [f.result() for f in futures]

    return results


def run_experiment():
    all_results = {}

    for config in MEMORY_CONFIGS:
        util = config["util"]
        label = config["label"]
        port = DEFAULT_PORT + int(util * 100)

        print(f"\n{'='*50}")
        print(f"Memory utilization: {label}")
        print(f"{'='*50}")

        proc = start_vllm_server(
            SMALL_MODEL, port=port,
            extra_args=["--gpu-memory-utilization", str(util)],
            num_gpus=1,
        )

        try:
            concurrency_results = []

            for n_conc in CONCURRENCY_LEVELS:
                print(f"\n  Concurrency={n_conc}...")
                results = run_concurrent_requests(port, SMALL_MODEL, n_conc, MAX_TOKENS)

                ok_results = [r for r in results if r["ok"]]
                failed = len(results) - len(ok_results)

                if ok_results:
                    ttfts = [r["ttft"] for r in ok_results]
                    itls = [r["avg_itl"] for r in ok_results]
                    itl_stds = [r["itl_std"] for r in ok_results]

                    summary = {
                        "concurrency": n_conc,
                        "successful": len(ok_results),
                        "failed": failed,
                        "avg_ttft": np.mean(ttfts),
                        "p95_ttft": np.percentile(ttfts, 95),
                        "max_ttft": max(ttfts),
                        "avg_itl": np.mean(itls),
                        "avg_itl_std": np.mean(itl_stds),
                        "avg_total_time": np.mean([r["total_time"] for r in ok_results]),
                        "avg_tokens": np.mean([r["num_tokens"] for r in ok_results]),
                    }
                else:
                    summary = {
                        "concurrency": n_conc,
                        "successful": 0,
                        "failed": failed,
                        "avg_ttft": 0, "p95_ttft": 0, "max_ttft": 0,
                        "avg_itl": 0, "avg_itl_std": 0,
                        "avg_total_time": 0, "avg_tokens": 0,
                    }

                concurrency_results.append(summary)
                print(f"    OK={summary['successful']}, Failed={summary['failed']}, "
                      f"TTFT={summary['avg_ttft']:.3f}s, ITL={summary['avg_itl']*1000:.1f}ms, "
                      f"ITL_std={summary['avg_itl_std']*1000:.1f}ms")

            all_results[label] = {
                "gpu_memory_utilization": util,
                "concurrency_results": concurrency_results,
            }

        finally:
            stop_server(proc)

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "TTFT vs Concurrency",
            "P95 TTFT vs Concurrency (preemption indicator)",
            "Inter-Token Latency vs Concurrency",
            "ITL Jitter (preemption = higher variance)",
        ],
    )

    for label, data in all_results.items():
        results = data["concurrency_results"]
        concs = [r["concurrency"] for r in results]
        color = COLORS[1] if "Low" in label else COLORS[2]

        # TTFT vs concurrency
        fig.add_trace(go.Scatter(
            x=concs, y=[r["avg_ttft"] for r in results],
            mode="lines+markers", name=f"{label}", legendgroup=label,
            line=dict(color=color), marker=dict(color=color),
        ), row=1, col=1)

        # P95 TTFT
        fig.add_trace(go.Scatter(
            x=concs, y=[r["p95_ttft"] for r in results],
            mode="lines+markers", name=f"{label}", legendgroup=label,
            showlegend=False,
            line=dict(color=color), marker=dict(color=color),
        ), row=1, col=2)

        # Average ITL
        fig.add_trace(go.Scatter(
            x=concs, y=[r["avg_itl"] * 1000 for r in results],
            mode="lines+markers", name=f"{label}", legendgroup=label,
            showlegend=False,
            line=dict(color=color), marker=dict(color=color),
        ), row=2, col=1)

        # ITL variance (jitter from preemption)
        fig.add_trace(go.Scatter(
            x=concs, y=[r["avg_itl_std"] * 1000 for r in results],
            mode="lines+markers", name=f"{label}", legendgroup=label,
            showlegend=False,
            line=dict(color=color), marker=dict(color=color),
        ), row=2, col=2)

    fig.update_xaxes(title_text="Concurrency", row=1, col=1)
    fig.update_xaxes(title_text="Concurrency", row=1, col=2)
    fig.update_xaxes(title_text="Concurrency", row=2, col=1)
    fig.update_xaxes(title_text="Concurrency", row=2, col=2)
    fig.update_yaxes(title_text="Avg TTFT (seconds)", row=1, col=1)
    fig.update_yaxes(title_text="P95 TTFT (seconds)", row=1, col=2)
    fig.update_yaxes(title_text="Avg ITL (ms)", row=2, col=1)
    fig.update_yaxes(title_text="ITL Std Dev (ms)", row=2, col=2)

    fig.update_layout(
        title=f"Exp 6: KV Cache Pressure & Preemption — {SMALL_MODEL}",
        template="plotly_white",
        height=800,
        width=1200,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 6: KV Cache Pressure & Preemption")
    print("=" * 60)

    all_results = run_experiment()

    # Summary tables
    for label, data in all_results.items():
        print(f"\n--- {label} ---")
        headers = ["Concurrency", "OK", "Failed", "Avg TTFT", "P95 TTFT", "Avg ITL(ms)", "ITL Jitter(ms)"]
        rows = [[
            r["concurrency"], r["successful"], r["failed"],
            r["avg_ttft"], r["p95_ttft"],
            r["avg_itl"] * 1000, r["avg_itl_std"] * 1000,
        ] for r in data["concurrency_results"]]
        print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

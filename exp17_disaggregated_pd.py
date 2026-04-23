#!/usr/bin/env python3
"""Experiment 17: Disaggregated Prefill/Decode.

vLLM technique: Prefill-decode disaggregation, KV transfer.

Goal: Reveal the interference between compute-bound prefill and
memory-bandwidth-bound decode when they share the same engine. Long prefills
cause ITL spikes for in-flight decode requests. This experiment sends a burst
of prefill-heavy requests while background requests are decoding, then
compares the ITL jitter against an isolated decode-only workload.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7, max_tokens=256.
  - Mixed workload: 5 background decode requests start first; after 2 seconds,
    10 prefill-heavy requests (long prompts ~200 repeated sentences) burst in.
  - Records per-token ITL timeseries for background requests.
  - Isolated workload: same 5 decode requests alone (no prefill interference).
  - Outputs: ITL timeseries, ITL histograms, summary stats (avg/p95/max/std).
"""

import os
import sys
import time
import concurrent.futures
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from common.utils import COLORS


EXPERIMENT_NAME = "exp17_disaggregated_pd"
MAX_TOKENS = 256


def create_bursty_workload():
    """Create a workload that alternates between bursts and silence."""
    # Background: long-running decode requests
    background_prompts = [
        f"Write a comprehensive guide about topic {i}. "
        "Cover all aspects in great detail with examples, code snippets, "
        "and practical advice. Make it at least 200 words."
        for i in range(5)
    ]

    # Burst: sudden arrival of prefill-heavy requests.
    # Each burst prompt gets a unique preamble so they do not collapse into a
    # single prefix-cache hit (that would turn the "burst of prefill" into
    # "burst of decode" and erase the interference signal we want to measure).
    burst_preamble_seeds = [
        "You are a senior distributed systems engineer.",
        "You are a compiler researcher with expertise in type theory.",
        "You are a kernel developer focused on IO and scheduling.",
        "You are a cryptographer reviewing protocol implementations.",
        "You are a database internals author and query-planner expert.",
        "You are a networking specialist working on congestion control.",
        "You are a GPU architect familiar with tensor-core pipelines.",
        "You are a site reliability engineer investigating tail latency.",
        "You are a programming-language designer focused on effects systems.",
        "You are a machine-learning systems engineer tuning inference stacks.",
    ]
    burst_questions = [
        "Summarize your top three priorities when designing such a system.",
        "Describe the single most common failure mode you encounter in practice.",
        "Explain how you would detect regressions in a production deployment.",
        "Outline the tradeoffs you weigh when choosing between two alternatives.",
        "Describe the metrics you would collect to diagnose a performance drop.",
        "Explain how you would onboard a new engineer to the subsystem.",
        "Summarize the single most surprising lesson from your career so far.",
        "Describe the tooling you cannot work without and why.",
        "Explain the most expensive mistake you have seen teams make here.",
        "Outline how you would evolve the architecture over the next two years.",
    ]
    burst_prompts = []
    for i in range(10):
        preamble = burst_preamble_seeds[i] + " " + (
            f"The following notes pertain specifically to burst request {i}. "
            f"Context {i}: please treat each of the numbered observations below "
            f"as independent. "
        )
        # Pad to prefill-heavy length with per-request filler text
        filler = (
            f"Observation {i}.{j}: this is a unique contextual note tied to "
            f"request {i} and line {j} for the purposes of this benchmark. "
            for j in range(200)
        )
        body = "".join(filler)
        burst_prompts.append(
            preamble + body + "\n\n" + burst_questions[i]
        )

    return background_prompts, burst_prompts


def run_mixed_workload():
    """Run mixed prefill+decode workload and measure ITL jitter."""
    port = DEFAULT_PORT
    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=["--gpu-memory-utilization", "0.7",
                    "--no-enable-prefix-caching"],
        num_gpus=1,
    )

    try:
        client = get_openai_client(port)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        background_prompts, burst_prompts = create_bursty_workload()

        background_results = []
        burst_results = []

        def send_streaming_request(prompt, result_list, label):
            """Send a request and record per-token ITLs."""
            t0 = time.perf_counter()
            ttft = None
            itls = []
            last_t = None
            tokens = []

            try:
                stream = client.completions.create(
                    model=SMALL_MODEL,
                    prompt=prompt,
                    max_tokens=MAX_TOKENS,
                    stream=True,
                    temperature=0.7,
                )
                for chunk in stream:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                        last_t = now
                    else:
                        itl = now - last_t
                        itls.append(itl)
                        last_t = now
                    if chunk.choices and chunk.choices[0].text:
                        tokens.append(chunk.choices[0].text)

                total = time.perf_counter() - t0
                result_list.append({
                    "label": label,
                    "ttft": ttft or total,
                    "total_time": total,
                    "num_tokens": len(tokens),
                    "itls": itls,
                    "avg_itl": np.mean(itls) if itls else 0,
                    "p95_itl": np.percentile(itls, 95) if len(itls) > 1 else 0,
                    "max_itl": max(itls) if itls else 0,
                    "itl_std": np.std(itls) if len(itls) > 1 else 0,
                    "ok": True,
                })
            except Exception as e:
                result_list.append({
                    "label": label,
                    "ttft": 0, "total_time": time.perf_counter() - t0,
                    "num_tokens": 0, "itls": [],
                    "avg_itl": 0, "p95_itl": 0, "max_itl": 0, "itl_std": 0,
                    "ok": False, "error": str(e),
                })

        # Phase 1: Start background (decode-heavy) requests
        print("  Starting background requests...")
        bg_threads = []
        for i, prompt in enumerate(background_prompts):
            t = threading.Thread(
                target=send_streaming_request,
                args=(prompt, background_results, f"bg_{i}"),
            )
            t.start()
            bg_threads.append(t)

        # Phase 2: Wait a bit, then burst prefill-heavy requests
        time.sleep(2)  # Let background start decoding
        print("  Sending burst of prefill-heavy requests...")
        burst_threads = []
        for i, prompt in enumerate(burst_prompts):
            t = threading.Thread(
                target=send_streaming_request,
                args=(prompt, burst_results, f"burst_{i}"),
            )
            t.start()
            burst_threads.append(t)

        # Wait for all to complete
        for t in bg_threads + burst_threads:
            t.join(timeout=120)

        return {
            "background_results": [r for r in background_results if r["ok"]],
            "burst_results": [r for r in burst_results if r["ok"]],
        }

    finally:
        stop_server(proc)


def run_isolated_decode():
    """Run decode-only workload (no concurrent prefills) for comparison."""
    port = DEFAULT_PORT + 1
    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=["--gpu-memory-utilization", "0.7",
                    "--no-enable-prefix-caching"],
        num_gpus=1,
    )

    try:
        client = get_openai_client(port)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        background_prompts, _ = create_bursty_workload()

        results = []
        threads = []
        for i, prompt in enumerate(background_prompts):
            t = threading.Thread(
                target=lambda p, idx: results.append({
                    "label": f"isolated_{idx}",
                    **_send_request(client, p),
                }),
                args=(prompt, i),
            )
            t.start()
            threads.append(t)

        for t in threads:
            t.join(timeout=120)

        return [r for r in results if r.get("ok", False)]

    finally:
        stop_server(proc)


def _send_request(client, prompt):
    t0 = time.perf_counter()
    ttft = None
    itls = []
    last_t = None
    tokens = []
    try:
        stream = client.completions.create(
            model=SMALL_MODEL, prompt=prompt,
            max_tokens=MAX_TOKENS, stream=True, temperature=0.7,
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
        return {
            "ttft": ttft or total, "total_time": total,
            "num_tokens": len(tokens), "itls": itls,
            "avg_itl": np.mean(itls) if itls else 0,
            "p95_itl": np.percentile(itls, 95) if len(itls) > 1 else 0,
            "max_itl": max(itls) if itls else 0,
            "itl_std": np.std(itls) if len(itls) > 1 else 0,
            "ok": True,
        }
    except Exception as e:
        return {"ttft": 0, "total_time": time.perf_counter() - t0,
                "num_tokens": 0, "itls": [], "avg_itl": 0, "p95_itl": 0,
                "max_itl": 0, "itl_std": 0, "ok": False, "error": str(e)}


def run_experiment():
    print("\n--- Mixed workload (background decode + burst prefill) ---")
    mixed = run_mixed_workload()

    print("\n--- Isolated decode workload (no prefill interference) ---")
    isolated = run_isolated_decode()

    return {"mixed": mixed, "isolated": isolated}


def plot_results(all_results):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "Mixed Mode: Background Request ITL (spikes = prefill interference)",
            "Isolated Decode: ITL (no prefill interference)",
            "ITL Distribution",
            "ITL Summary: Mixed vs Isolated",
        ],
    )

    mixed_bg = all_results["mixed"]["background_results"]
    isolated = all_results["isolated"]

    # Plot 1: ITL timeseries for one background request (mixed)
    if mixed_bg:
        best = max(mixed_bg, key=lambda r: len(r["itls"]))
        itls_ms = [itl * 1000 for itl in best["itls"]]
        fig.add_trace(
            go.Scatter(x=list(range(len(itls_ms))), y=itls_ms, mode="lines",
                       line=dict(color=COLORS[1], width=0.8),
                       opacity=0.7, name="Mixed ITL"),
            row=1, col=1,
        )
        median_val = float(np.median(itls_ms))
        fig.add_hline(y=median_val, line_dash="dash", line_color="gray", row=1, col=1)
        fig.add_annotation(text=f"Median={median_val:.1f}ms", x=len(itls_ms)//2,
                           y=median_val, showarrow=False, row=1, col=1)

    # Plot 2: ITL timeseries for isolated decode
    if isolated:
        best_iso = max(isolated, key=lambda r: len(r.get("itls", [])))
        itls_iso_ms = [itl * 1000 for itl in best_iso.get("itls", [])]
        if itls_iso_ms:
            fig.add_trace(
                go.Scatter(x=list(range(len(itls_iso_ms))), y=itls_iso_ms, mode="lines",
                           line=dict(color=COLORS[2], width=0.8),
                           opacity=0.7, name="Isolated ITL"),
                row=1, col=2,
            )
            median_iso = float(np.median(itls_iso_ms))
            fig.add_hline(y=median_iso, line_dash="dash", line_color="gray", row=1, col=2)
            fig.add_annotation(text=f"Median={median_iso:.1f}ms", x=len(itls_iso_ms)//2,
                               y=median_iso, showarrow=False, row=1, col=2)

    # Plot 3: ITL distribution comparison
    all_mixed_itls = []
    for r in mixed_bg:
        all_mixed_itls.extend([itl * 1000 for itl in r["itls"]])
    all_iso_itls = []
    for r in isolated:
        all_iso_itls.extend([itl * 1000 for itl in r.get("itls", [])])

    if all_mixed_itls:
        fig.add_trace(
            go.Histogram(x=all_mixed_itls, nbinsx=50, opacity=0.6,
                         name="Mixed (with prefill)", marker_color=COLORS[1]),
            row=2, col=1,
        )
    if all_iso_itls:
        fig.add_trace(
            go.Histogram(x=all_iso_itls, nbinsx=50, opacity=0.6,
                         name="Isolated decode", marker_color=COLORS[2]),
            row=2, col=1,
        )
    fig.update_layout(barmode="overlay")

    # Plot 4: Summary stats
    metrics = ["Avg ITL", "P95 ITL", "Max ITL", "ITL Std"]
    mixed_vals = [
        np.mean([r["avg_itl"] for r in mixed_bg]) * 1000 if mixed_bg else 0,
        np.mean([r["p95_itl"] for r in mixed_bg]) * 1000 if mixed_bg else 0,
        np.mean([r["max_itl"] for r in mixed_bg]) * 1000 if mixed_bg else 0,
        np.mean([r["itl_std"] for r in mixed_bg]) * 1000 if mixed_bg else 0,
    ]
    iso_vals = [
        np.mean([r["avg_itl"] for r in isolated]) * 1000 if isolated else 0,
        np.mean([r["p95_itl"] for r in isolated]) * 1000 if isolated else 0,
        np.mean([r["max_itl"] for r in isolated]) * 1000 if isolated else 0,
        np.mean([r["itl_std"] for r in isolated]) * 1000 if isolated else 0,
    ]

    fig.add_trace(
        go.Bar(x=metrics, y=mixed_vals, name="Mixed", marker_color=COLORS[1], opacity=0.8),
        row=2, col=2,
    )
    fig.add_trace(
        go.Bar(x=metrics, y=iso_vals, name="Isolated", marker_color=COLORS[2], opacity=0.8),
        row=2, col=2,
    )

    fig.update_xaxes(title_text="Token Index", row=1, col=1)
    fig.update_yaxes(title_text="ITL (ms)", row=1, col=1)
    fig.update_xaxes(title_text="Token Index", row=1, col=2)
    fig.update_yaxes(title_text="ITL (ms)", row=1, col=2)
    fig.update_xaxes(title_text="ITL (ms)", row=2, col=1)
    fig.update_yaxes(title_text="Count", row=2, col=1)
    fig.update_yaxes(title_text="Time (ms)", row=2, col=2)

    fig.update_layout(
        title=f"Exp 17: Prefill/Decode Interference — {SMALL_MODEL}",
        template="plotly_white",
        height=900, width=1100,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 17: Disaggregated Prefill/Decode")
    print("=" * 60)

    all_results = run_experiment()

    mixed_bg = all_results["mixed"]["background_results"]
    isolated = all_results["isolated"]

    print_summary_table(
        ["Condition", "Requests", "Avg ITL(ms)", "P95 ITL(ms)", "Max ITL(ms)", "ITL Std(ms)"],
        [
            ["Mixed (bg)", len(mixed_bg),
             np.mean([r["avg_itl"] for r in mixed_bg]) * 1000 if mixed_bg else 0,
             np.mean([r["p95_itl"] for r in mixed_bg]) * 1000 if mixed_bg else 0,
             np.mean([r["max_itl"] for r in mixed_bg]) * 1000 if mixed_bg else 0,
             np.mean([r["itl_std"] for r in mixed_bg]) * 1000 if mixed_bg else 0],
            ["Isolated", len(isolated),
             np.mean([r["avg_itl"] for r in isolated]) * 1000 if isolated else 0,
             np.mean([r["p95_itl"] for r in isolated]) * 1000 if isolated else 0,
             np.mean([r["max_itl"] for r in isolated]) * 1000 if isolated else 0,
             np.mean([r["itl_std"] for r in isolated]) * 1000 if isolated else 0],
        ],
    )

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

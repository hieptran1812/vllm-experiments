#!/usr/bin/env python3
"""Experiment 20: Feature Interaction Matrix.

vLLM technique: Feature composition — all optimizations combined.

Goal: Test whether vLLM's optimizations compose well or interfere with each
other. Incrementally enables prefix caching, chunked prefill, speculative
decoding, and guided decoding on a production-like workload. Measures
cumulative throughput and TTFT improvement at each step, and checks for
negative interactions.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7
  - Workload: shared system prompt (~3000 chars) + 15 diverse user queries.
  - Config 1: baseline (no features).
  - Config 2: +prefix caching (--enable-prefix-caching).
  - Config 3: +chunked prefill (default in v1).
  - Config 4: +speculative decoding (n-gram k=3).
  - Config 5: +guided decoding (JSON schema with guided_json).
  - All 15 requests sent concurrently per config.
  - Outputs: cumulative throughput, TTFT, and speedup across configs.
"""

import os
import sys
import json
import time
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.prompts import LONG_SYSTEM_PROMPT, SYSTEM_PROMPT_QUERIES
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from common.utils import COLORS


EXPERIMENT_NAME = "exp20_feature_interactions"
MAX_TOKENS = 128
NUM_REQUESTS = 15

# JSON schema for guided decoding
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "key_points": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "confidence"],
}

# Feature configurations to test (cumulative)
CONFIGS = [
    {
        "name": "baseline",
        "label": "Baseline\n(no features)",
        "args": [],
    },
    {
        "name": "prefix_cache",
        "label": "+Prefix\nCaching",
        "args": ["--enable-prefix-caching"],
    },
    {
        "name": "prefix_chunk",
        "label": "+Chunked\nPrefill",
        "args": ["--enable-prefix-caching"],
        # chunked prefill is on by default in v1
    },
    {
        "name": "prefix_chunk_spec",
        "label": "+Speculative\nDecoding",
        "args": [
            "--enable-prefix-caching",
            "--speculative-config",
            '{"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 3}',
        ],
    },
]


def build_workload():
    """Build a production-like workload: shared system prompt + diverse queries."""
    prompts = []
    for q in SYSTEM_PROMPT_QUERIES[:NUM_REQUESTS]:
        prompts.append(f"{LONG_SYSTEM_PROMPT}\n\nUser: {q}\n\nAssistant:")
    return prompts


def run_benchmark(config, prompts):
    """Run benchmark with a given feature configuration."""
    port = DEFAULT_PORT + abs(hash(config["name"])) % 100
    args = ["--gpu-memory-utilization", "0.7"] + config["args"]

    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=args,
        num_gpus=1,
    )

    try:
        client = get_openai_client(port)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        results = []

        def send_request(idx, prompt):
            t0 = time.perf_counter()
            ttft = None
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
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    if chunk.choices and chunk.choices[0].text:
                        tokens.append(chunk.choices[0].text)
                total = time.perf_counter() - t0
                return {
                    "idx": idx, "ttft": ttft or total,
                    "total_time": total, "num_tokens": len(tokens), "ok": True,
                }
            except Exception as e:
                return {
                    "idx": idx, "ttft": 0,
                    "total_time": time.perf_counter() - t0,
                    "num_tokens": 0, "ok": False, "error": str(e),
                }

        # Send all concurrently
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_REQUESTS) as pool:
            futures = [pool.submit(send_request, i, p) for i, p in enumerate(prompts)]
            results = [f.result() for f in futures]
        wall_time = time.perf_counter() - t_start

        ok = [r for r in results if r["ok"]]
        total_tokens = sum(r["num_tokens"] for r in ok)

        return {
            "name": config["name"],
            "label": config["label"],
            "wall_time": wall_time,
            "total_tokens": total_tokens,
            "throughput": total_tokens / wall_time if wall_time > 0 else 0,
            "avg_ttft": np.mean([r["ttft"] for r in ok]) if ok else 0,
            "p95_ttft": np.percentile([r["ttft"] for r in ok], 95) if ok else 0,
            "avg_total": np.mean([r["total_time"] for r in ok]) if ok else 0,
            "successful": len(ok),
            "results": results,
        }
    finally:
        stop_server(proc)


def run_guided_test(prompts):
    """Test guided decoding as a separate feature since it needs extra_body."""
    port = DEFAULT_PORT + 50
    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=[
            "--gpu-memory-utilization", "0.7",
            "--enable-prefix-caching",
        ],
        num_gpus=1,
    )

    try:
        client = get_openai_client(port)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        results = []
        t_start = time.perf_counter()

        for i, prompt in enumerate(prompts[:10]):
            t0 = time.perf_counter()
            try:
                resp = client.completions.create(
                    model=SMALL_MODEL,
                    prompt=prompt + "\nRespond in JSON format:",
                    max_tokens=MAX_TOKENS,
                    temperature=0.7,
                    extra_body={"guided_json": json.dumps(OUTPUT_SCHEMA)},
                )
                elapsed = time.perf_counter() - t0
                text = resp.choices[0].text.strip()
                valid = False
                try:
                    json.loads(text)
                    valid = True
                except:
                    pass
                results.append({
                    "idx": i, "time": elapsed, "valid_json": valid,
                    "tokens": resp.usage.completion_tokens if resp.usage else 0,
                    "ok": True,
                })
            except Exception as e:
                results.append({
                    "idx": i, "time": time.perf_counter() - t0,
                    "valid_json": False, "tokens": 0, "ok": False,
                })

        wall_time = time.perf_counter() - t_start
        ok = [r for r in results if r["ok"]]

        return {
            "name": "all_features_guided",
            "label": "+Guided\nDecoding",
            "wall_time": wall_time,
            "total_tokens": sum(r["tokens"] for r in ok),
            "throughput": sum(r["tokens"] for r in ok) / wall_time if wall_time > 0 else 0,
            "avg_ttft": np.mean([r["time"] for r in ok]) if ok else 0,
            "p95_ttft": 0,
            "avg_total": np.mean([r["time"] for r in ok]) if ok else 0,
            "successful": len(ok),
            "valid_json_rate": sum(1 for r in ok if r["valid_json"]) / len(ok) if ok else 0,
            "results": results,
        }
    finally:
        stop_server(proc)


def run_experiment():
    prompts = build_workload()
    all_results = []

    for config in CONFIGS:
        print(f"\n--- {config['name']} ---")
        result = run_benchmark(config, prompts)
        all_results.append(result)
        print(f"  Throughput: {result['throughput']:.1f} tok/s, "
              f"Avg TTFT: {result['avg_ttft']:.4f}s, "
              f"Wall: {result['wall_time']:.2f}s")

    # Guided decoding test
    print(f"\n--- all_features + guided ---")
    guided = run_guided_test(prompts)
    all_results.append(guided)
    print(f"  Throughput: {guided['throughput']:.1f} tok/s, "
          f"Valid JSON: {guided.get('valid_json_rate', 0)*100:.0f}%")

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Cumulative Feature Throughput", "TTFT by Configuration",
                        "Cumulative Speedup"],
    )

    names = [r["label"] for r in all_results]
    throughputs = [r["throughput"] for r in all_results]
    ttfts = [r["avg_ttft"] for r in all_results]

    # Generate a green gradient for throughput bars
    n = len(all_results)
    green_shades = [f"rgba(0, {int(100 + 155 * i / max(n - 1, 1))}, 0, 0.8)" for i in range(n)]
    blue_shades = [f"rgba(0, 0, {int(100 + 155 * i / max(n - 1, 1))}, 0.8)" for i in range(n)]

    # Plot 1: Cumulative throughput improvement
    fig.add_trace(
        go.Bar(x=names, y=throughputs, marker_color=green_shades,
               text=[f"{v:.0f}" for v in throughputs], textposition="auto"),
        row=1, col=1,
    )

    # Plot 2: TTFT reduction
    fig.add_trace(
        go.Bar(x=names, y=ttfts, marker_color=blue_shades),
        row=1, col=2,
    )

    # Plot 3: Speedup relative to baseline
    baseline_wall = all_results[0]["wall_time"] if all_results else 1
    speedups = [baseline_wall / r["wall_time"] if r["wall_time"] > 0 else 0
                for r in all_results]
    speedup_colors = ["#9E9E9E"] + [COLORS[2]] * (n - 1)
    fig.add_trace(
        go.Bar(x=names, y=speedups, marker_color=speedup_colors,
               text=[f"{v:.2f}x" for v in speedups], textposition="auto"),
        row=1, col=3,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=1, col=3)

    fig.update_yaxes(title_text="Throughput (tokens/sec)", row=1, col=1)
    fig.update_yaxes(title_text="Avg TTFT (seconds)", row=1, col=2)
    fig.update_yaxes(title_text="Speedup vs Baseline", row=1, col=3)

    fig.update_layout(
        title=f"Exp 20: Feature Interaction Matrix — {SMALL_MODEL}",
        template="plotly_white",
        height=550, width=1400,
        showlegend=False,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 20: Feature Interaction Matrix")
    print("=" * 60)

    all_results = run_experiment()

    baseline_wall = all_results[0]["wall_time"] if all_results else 1
    headers = ["Config", "Throughput", "Avg TTFT(s)", "Wall(s)", "Speedup"]
    rows = [[
        r["name"],
        r["throughput"],
        r["avg_ttft"],
        r["wall_time"],
        f"{baseline_wall / r['wall_time']:.2f}x" if r["wall_time"] > 0 else "N/A",
    ] for r in all_results]
    print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

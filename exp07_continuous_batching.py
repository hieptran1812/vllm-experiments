#!/usr/bin/env python3
"""Experiment 7: Continuous Batching vs Static Batching.

vLLM technique: Continuous batching, padding-free forward pass.

Goal: Show why continuous batching is the foundation of vLLM's throughput.
Static batching (HuggingFace generate()) pads all sequences to the longest
and waits for the entire batch to finish. Continuous batching flattens all
sequences into a padding-free "super sequence" and lets individual requests
join/leave the batch independently. This experiment measures the throughput
gap on mixed-length workloads.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, max_tokens=128.
  - Builds 50 mixed prompts (1/3 long from MEDIUM_PROMPTS, 2/3 short).
  - Run 1: vllm serve with all 50 requests concurrent (continuous batching).
  - Run 2: HuggingFace AutoModelForCausalLM.generate() with static batch=8,
    left-padding, sequential batches.
  - Outputs: throughput comparison, wall time, latency CDF.
"""

import os
import sys
import time
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT, gpu_string_for_subprocess
from common.prompts import SHORT_PROMPTS, MEDIUM_PROMPTS
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client,
    COLORS,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


EXPERIMENT_NAME = "exp07_continuous_batching"
MAX_TOKENS = 128


def build_mixed_prompts(n=50):
    """Build a mix of short and long prompts."""
    prompts = []
    for i in range(n):
        if i % 3 == 0:
            # Long prompt
            prompts.append({
                "text": MEDIUM_PROMPTS[i % len(MEDIUM_PROMPTS)],
                "category": "long",
            })
        else:
            # Short prompt
            prompts.append({
                "text": SHORT_PROMPTS[i % len(SHORT_PROMPTS)],
                "category": "short",
            })
    return prompts


def run_vllm_continuous_batching(prompts):
    """Run with vLLM (continuous batching)."""
    port = DEFAULT_PORT
    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=["--gpu-memory-utilization", "0.7"],
        num_gpus=1,
    )

    try:
        client = get_openai_client(port)
        # Warmup
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        results = []

        def send_request(idx, prompt_info):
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
                    "idx": idx,
                    "category": prompt_info["category"],
                    "ttft": ttft or total,
                    "total_time": total,
                    "num_tokens": len(tokens),
                    "ok": True,
                }
            except Exception as e:
                return {"idx": idx, "category": prompt_info["category"],
                        "ttft": 0, "total_time": time.perf_counter() - t0,
                        "num_tokens": 0, "ok": False, "error": str(e)}

        # Submit all concurrently (simulates real serving)
        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            futures = [pool.submit(send_request, i, p) for i, p in enumerate(prompts)]
            results = [f.result() for f in futures]
        wall_time = time.perf_counter() - t_start

        ok_results = [r for r in results if r["ok"]]
        total_tokens = sum(r["num_tokens"] for r in ok_results)

        return {
            "method": "vLLM (continuous batching)",
            "wall_time": wall_time,
            "total_tokens": total_tokens,
            "throughput": total_tokens / wall_time,
            "avg_ttft": np.mean([r["ttft"] for r in ok_results]),
            "avg_latency": np.mean([r["total_time"] for r in ok_results]),
            "results": ok_results,
        }
    finally:
        stop_server(proc)


def run_hf_static_batching(prompts, batch_size=8):
    """Run with HuggingFace generate() in fixed batches (static batching)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    cvd = gpu_string_for_subprocess(1)
    if cvd:
        os.environ["CUDA_VISIBLE_DEVICES"] = cvd

    print(f"  Loading HF model {SMALL_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(SMALL_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        SMALL_MODEL, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    texts = [p["text"] for p in prompts]
    categories = [p["category"] for p in prompts]

    results = []
    total_tokens = 0

    t_start = time.perf_counter()

    for batch_idx in range(0, len(texts), batch_size):
        batch_texts = texts[batch_idx:batch_idx + batch_size]
        batch_cats = categories[batch_idx:batch_idx + batch_size]

        t_batch_start = time.perf_counter()

        # Tokenize with LEFT padding for generation
        tokenizer.padding_side = "left"
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True,
                           truncation=True, max_length=2048).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_TOKENS,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.pad_token_id,
            )

        t_batch_end = time.perf_counter()
        batch_time = t_batch_end - t_batch_start

        # Count output tokens per sequence
        for i, (inp, out) in enumerate(zip(inputs.input_ids, outputs)):
            n_new = len(out) - len(inp)
            total_tokens += n_new
            results.append({
                "idx": batch_idx + i,
                "category": batch_cats[i],
                "total_time": batch_time,  # all requests in batch have same latency
                "num_tokens": n_new,
                "ok": True,
            })
            print(f"    Batch {batch_idx//batch_size}, seq {i}: "
                  f"{n_new} tokens in {batch_time:.2f}s")

    wall_time = time.perf_counter() - t_start

    # Cleanup
    del model
    torch.cuda.empty_cache()

    return {
        "method": f"HuggingFace (static batch={batch_size})",
        "wall_time": wall_time,
        "total_tokens": total_tokens,
        "throughput": total_tokens / wall_time,
        "avg_latency": np.mean([r["total_time"] for r in results]),
        "results": results,
    }


def plot_results(vllm_data, hf_data):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            "Throughput: Continuous vs Static Batching",
            "Total Wall Time",
            "Latency CDF",
        ],
    )

    methods = [vllm_data["method"][:20], hf_data["method"][:20]]
    bar_colors = [COLORS[2], COLORS[4]]

    # Plot 1: Throughput comparison
    throughputs = [vllm_data["throughput"], hf_data["throughput"]]
    fig.add_trace(go.Bar(
        x=methods, y=throughputs,
        marker_color=bar_colors,
        text=[f"{v:.1f}" for v in throughputs],
        textposition="auto",
        showlegend=False,
    ), row=1, col=1)

    # Plot 2: Wall time
    wall_times = [vllm_data["wall_time"], hf_data["wall_time"]]
    fig.add_trace(go.Bar(
        x=methods, y=wall_times,
        marker_color=bar_colors,
        text=[f"{v:.1f}" for v in wall_times],
        textposition="auto",
        showlegend=False,
    ), row=1, col=2)

    # Plot 3: Per-request latency CDF
    if "avg_ttft" in vllm_data:
        vllm_latencies = sorted([r["total_time"] for r in vllm_data["results"]])
        percentiles = np.linspace(0, 100, len(vllm_latencies))
        fig.add_trace(go.Scatter(
            x=percentiles, y=vllm_latencies,
            mode="lines", name="vLLM total time",
            line=dict(color=COLORS[2]),
        ), row=1, col=3)

        vllm_ttfts = sorted([r["ttft"] for r in vllm_data["results"] if "ttft" in r])
        if vllm_ttfts:
            percentiles_ttft = np.linspace(0, 100, len(vllm_ttfts))
            fig.add_trace(go.Scatter(
                x=percentiles_ttft, y=vllm_ttfts,
                mode="lines", name="vLLM TTFT",
                line=dict(color=COLORS[0], dash="dash"),
            ), row=1, col=3)

    hf_latencies = sorted([r["total_time"] for r in hf_data["results"]])
    percentiles = np.linspace(0, 100, len(hf_latencies))
    fig.add_trace(go.Scatter(
        x=percentiles, y=hf_latencies,
        mode="lines", name="HF batch time",
        line=dict(color=COLORS[4]),
    ), row=1, col=3)

    fig.update_yaxes(title_text="Throughput (tokens/sec)", row=1, col=1)
    fig.update_yaxes(title_text="Wall Time (seconds)", row=1, col=2)
    fig.update_xaxes(title_text="Percentile", row=1, col=3)
    fig.update_yaxes(title_text="Latency (seconds)", row=1, col=3)

    fig.update_layout(
        title=f"Exp 7: Continuous vs Static Batching — {SMALL_MODEL}",
        template="plotly_white",
        height=500,
        width=1500,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 7: Continuous Batching vs Static Batching")
    print("=" * 60)

    prompts = build_mixed_prompts(50)
    print(f"Prompts: {len(prompts)} ({sum(1 for p in prompts if p['category']=='short')} short, "
          f"{sum(1 for p in prompts if p['category']=='long')} long)")

    print("\n--- vLLM (continuous batching) ---")
    vllm_data = run_vllm_continuous_batching(prompts)

    print("\n--- HuggingFace (static batching) ---")
    hf_data = run_hf_static_batching(prompts, batch_size=8)

    speedup = vllm_data["throughput"] / hf_data["throughput"] if hf_data["throughput"] > 0 else float("inf")

    print_summary_table(
        ["Metric", "vLLM", "HuggingFace", "Speedup"],
        [
            ["Wall time (s)", vllm_data["wall_time"], hf_data["wall_time"],
             f"{hf_data['wall_time']/vllm_data['wall_time']:.2f}x"],
            ["Throughput (tok/s)", vllm_data["throughput"], hf_data["throughput"],
             f"{speedup:.2f}x"],
            ["Total tokens", vllm_data["total_tokens"], hf_data["total_tokens"], "-"],
        ],
    )

    results = {"vllm": vllm_data, "hf": hf_data}
    save_results(EXPERIMENT_NAME, results)
    plot_results(vllm_data, hf_data)
    print("Done!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Experiment 19: Comprehensive Benchmarking Suite.

vLLM technique: vllm bench CLI (latency, throughput, serve), production metrics.

Goal: Systematically characterize a vLLM deployment using its built-in
benchmarking tools. Collects TTFT (p50/p95/p99), ITL, TPOT, throughput,
and goodput across varying batch sizes and request rates. Produces the
latency-throughput "hockey stick" curve to identify the saturation QPS —
the maximum request rate the deployment can handle before latency degrades.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.85
  - Stage 1: `vllm bench latency` at batch sizes [1, 4, 8, 16, 32, 64].
  - Stage 2: `vllm bench throughput` with 200 prompts (input=64, output=128).
  - Stage 3: `vllm bench serve` at QPS [1, 2, 5, 10, 20, 50] with Poisson arrivals.
  - Outputs: latency vs batch, throughput vs batch, hockey-stick curve, TTFT percentiles.
"""

import os
import sys
import subprocess
import re
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT, DEFAULT_HOST, gpu_string_for_subprocess
from common.utils import (
    timer, save_results, save_plot, print_summary_table, vllm_cli,
    start_vllm_server, stop_server,
)
import tempfile

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from common.utils import COLORS


EXPERIMENT_NAME = "exp19_benchmarking"

# QPS values for serve benchmark
QPS_VALUES = [1, 2, 5, 10, 20, 50]
BATCH_SIZES_LATENCY = [1, 4, 8, 16, 32, 64]


def run_vllm_bench(subcommand, extra_args, label, timeout=600):
    """Run vllm bench and capture output."""
    env = os.environ.copy()
    cvd = gpu_string_for_subprocess(1)
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd

    cmd = [
        vllm_cli(), "bench", subcommand,
        "--model", SMALL_MODEL,
        "--gpu-memory-utilization", "0.85",
    ] + extra_args

    print(f"  [{label}] Running: {' '.join(cmd[-6:])}")

    try:
        result = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=timeout,
        )
        output = result.stdout + "\n" + result.stderr
        return {"label": label, "output": output, "returncode": result.returncode}
    except subprocess.TimeoutExpired:
        return {"label": label, "output": "TIMEOUT", "returncode": -1}


def parse_latency_output(output):
    """Parse vllm bench latency output."""
    avg_latency = None
    for line in output.split("\n"):
        if "avg latency" in line.lower() or "average" in line.lower():
            nums = re.findall(r"[\d.]+", line)
            if nums:
                avg_latency = float(nums[-1])
    return {"avg_latency_s": avg_latency}


def parse_throughput_output(output):
    """Parse vllm bench throughput output."""
    metrics = {}
    for line in output.split("\n"):
        line_lower = line.lower()
        if "throughput" in line_lower and "tok" in line_lower:
            nums = re.findall(r"[\d.]+", line)
            if nums:
                metrics["throughput_tok_s"] = float(nums[-1])
        if "request" in line_lower and "/s" in line_lower:
            nums = re.findall(r"[\d.]+", line)
            if nums:
                metrics["requests_per_s"] = float(nums[-1])
    return metrics


def parse_serve_result_json(path):
    """Load the JSON file written by `vllm bench serve --save-result`."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    metrics = {}
    # Field names follow vllm.benchmarks.serve's BenchmarkResult schema.
    for src, dst in [
        ("mean_ttft_ms", "ttft_avg_ms"),
        ("median_ttft_ms", "ttft_p50_ms"),
        ("p95_ttft_ms", "ttft_p95_ms"),
        ("p99_ttft_ms", "ttft_p99_ms"),
        ("mean_itl_ms", "itl_avg_ms"),
        ("median_itl_ms", "itl_p50_ms"),
        ("p95_itl_ms", "itl_p95_ms"),
        ("mean_tpot_ms", "tpot_avg_ms"),
        ("median_tpot_ms", "tpot_p50_ms"),
        ("output_throughput", "throughput_tok_s"),
        ("request_throughput", "requests_per_s"),
    ]:
        if src in data and data[src] is not None:
            metrics[dst] = data[src]
    return metrics


def run_serve_bench(host, port, extra_args, label, timeout=600):
    """Run `vllm bench serve` against a running server and return parsed JSON."""
    env = os.environ.copy()
    # The client doesn't need a GPU; just inherit env.
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix=f"{label}_", delete=False
    ) as tf:
        result_path = tf.name
    result_dir = os.path.dirname(result_path)
    result_name = os.path.basename(result_path)
    cmd = [
        vllm_cli(), "bench", "serve",
        "--model", SMALL_MODEL,
        "--host", host, "--port", str(port),
        "--backend", "vllm",
        "--endpoint", "/v1/completions",
        "--dataset-name", "random",
        "--percentile-metrics", "ttft,itl,tpot",
        "--metric-percentiles", "50,95,99",
        "--save-result",
        "--result-dir", result_dir,
        "--result-filename", result_name,
    ] + extra_args
    print(f"  [{label}] Running: {' '.join(cmd[-8:])}")
    try:
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=timeout,
        )
        output = proc.stdout + "\n" + proc.stderr
        parsed = parse_serve_result_json(result_path)
        if not parsed and proc.returncode != 0:
            err_tail = "\n".join(output.split("\n")[-8:])
            print(f"    serve bench failed (exit={proc.returncode}): {err_tail}")
        return parsed
    except subprocess.TimeoutExpired:
        print(f"    [{label}] TIMEOUT")
        return {}
    finally:
        try:
            os.unlink(result_path)
        except OSError:
            pass


def run_experiment():
    all_results = {}

    # 1. Latency benchmark at various batch sizes
    print("\n--- Latency Benchmark ---")
    latency_results = []
    for bs in BATCH_SIZES_LATENCY:
        result = run_vllm_bench(
            "latency",
            ["--batch-size", str(bs), "--output-len", "128",
             "--input-len", "32", "--num-iters", "5", "--num-iters-warmup", "2"],
            f"latency_bs{bs}",
        )
        parsed = parse_latency_output(result["output"])
        latency_results.append({"batch_size": bs, **parsed})
        if parsed.get("avg_latency_s"):
            print(f"    batch={bs}: {parsed['avg_latency_s']:.4f}s")
    all_results["latency"] = latency_results

    # 2. Throughput benchmark
    print("\n--- Throughput Benchmark ---")
    thr_result = run_vllm_bench(
        "throughput",
        ["--num-prompts", "200", "--output-len", "128", "--input-len", "64"],
        "throughput",
        timeout=300,
    )
    all_results["throughput"] = parse_throughput_output(thr_result["output"])
    print(f"    {all_results['throughput']}")

    # 3. Serve benchmark at various QPS — needs a running vLLM server.
    print("\n--- Serve Benchmark (latency-throughput curve) ---")
    serve_results = []
    proc = start_vllm_server(
        SMALL_MODEL, port=DEFAULT_PORT,
        extra_args=["--gpu-memory-utilization", "0.85"],
        num_gpus=1,
    )
    try:
        for qps in QPS_VALUES:
            parsed = run_serve_bench(
                DEFAULT_HOST, DEFAULT_PORT,
                extra_args=[
                    "--request-rate", str(qps),
                    "--num-prompts", "100",
                    "--random-input-len", "64",
                    "--random-output-len", "128",
                ],
                label=f"serve_qps{qps}",
                timeout=300,
            )
            serve_results.append({"qps": qps, **parsed})
            print(f"    QPS={qps}: {parsed}")
    finally:
        stop_server(proc)
    all_results["serve"] = serve_results

    return all_results


def plot_results(all_results):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            "<b>Latency vs Batch Size</b>",
            "<b>Throughput vs Batch Size</b>",
            "<b>Hockey-Stick: TTFT vs Achieved Throughput</b>",
            "<b>TTFT Tail Latency (P50 / P95 / P99)</b>",
        ],
        specs=[[{}, {}], [{}, {}]],
        horizontal_spacing=0.11,
        vertical_spacing=0.18,
    )

    marker_sz = 10
    line_w = 2.5

    # ── Plot 1: Latency vs batch size ─────────────────────
    lat_results = all_results.get("latency", [])
    valid_lat = [(r["batch_size"], r["avg_latency_s"])
                 for r in lat_results if r.get("avg_latency_s")]
    if valid_lat:
        bs, lats = zip(*valid_lat)
        fig.add_trace(
            go.Scatter(
                x=list(bs), y=list(lats), mode="lines+markers+text",
                text=[f"{v:.3f}s" for v in lats],
                textposition="top center",
                textfont=dict(size=10),
                marker=dict(size=marker_sz, color=COLORS[0],
                            line=dict(width=1.5, color="white")),
                line=dict(color=COLORS[0], width=line_w),
                name="Latency", legendgroup="lat",
                hovertemplate="batch=%{x}<br>latency=%{y:.3f}s<extra></extra>",
            ),
            row=1, col=1,
        )

    # ── Plot 2: Throughput vs batch size ───────────────────
    if valid_lat:
        throughputs = [(b, (b * 128) / l) for b, l in valid_lat]
        bs_t, thr = zip(*throughputs)
        fig.add_trace(
            go.Scatter(
                x=list(bs_t), y=list(thr), mode="lines+markers+text",
                text=[f"{v:.0f}" for v in thr],
                textposition="top center",
                textfont=dict(size=10),
                marker=dict(size=marker_sz, symbol="square",
                            color=COLORS[2],
                            line=dict(width=1.5, color="white")),
                line=dict(color=COLORS[2], width=line_w),
                name="Throughput", legendgroup="thr",
                hovertemplate="batch=%{x}<br>tput=%{y:.0f} tok/s<extra></extra>",
            ),
            row=1, col=2,
        )

    # ── Plot 3: Hockey-stick (achieved throughput vs TTFT) ─
    serve_results = all_results.get("serve", [])
    hockey = [
        (r["qps"], r.get("throughput_tok_s"),
         r.get("ttft_p50_ms") or r.get("ttft_avg_ms"))
        for r in serve_results
        if (r.get("throughput_tok_s")
            and (r.get("ttft_p50_ms") or r.get("ttft_avg_ms")))
    ]
    if hockey:
        qps_vals, thr_vals, ttft_vals = zip(*hockey)
        fig.add_trace(
            go.Scatter(
                x=list(thr_vals), y=list(ttft_vals),
                mode="lines+markers+text",
                text=[f"QPS={q}" for q in qps_vals],
                textposition="top right",
                textfont=dict(size=10, color="#444"),
                marker=dict(size=marker_sz + 2, color=COLORS[1],
                            line=dict(width=1.5, color="white")),
                line=dict(color=COLORS[1], width=line_w),
                name="Hockey-stick", legendgroup="hockey",
                hovertemplate=(
                    "QPS=%{text}<br>throughput=%{x:.0f} tok/s"
                    "<br>TTFT p50=%{y:.1f} ms<extra></extra>"
                ),
                showlegend=False,
            ),
            row=2, col=1,
        )

    # ── Plot 4: TTFT percentiles (log-y to show tail blow-up) ─
    qps_list = [r["qps"] for r in serve_results]
    pct_specs = [
        ("ttft_p50_ms", "P50", COLORS[2], "circle"),
        ("ttft_p95_ms", "P95", COLORS[4], "diamond"),
        ("ttft_p99_ms", "P99", COLORS[1], "x"),
    ]
    for metric, label, color, symbol in pct_specs:
        vals = [r.get(metric) for r in serve_results]
        valid_pairs = [(q, v) for q, v in zip(qps_list, vals) if v is not None]
        if valid_pairs:
            qs, vs = zip(*valid_pairs)
            fig.add_trace(
                go.Scatter(
                    x=list(qs), y=list(vs),
                    mode="lines+markers", name=label,
                    legendgroup=f"pct-{label}",
                    marker=dict(size=marker_sz, symbol=symbol, color=color,
                                line=dict(width=1.5, color="white")),
                    line=dict(color=color, width=line_w),
                    hovertemplate=(
                        f"{label}"
                        "<br>QPS=%{x}<br>TTFT=%{y:.1f} ms<extra></extra>"
                    ),
                ),
                row=2, col=2,
            )

    # ── Axes ───────────────────────────────────────────────
    fig.update_xaxes(title_text="Batch Size", type="log",
                     dtick="D1", row=1, col=1, gridcolor="#eee")
    fig.update_yaxes(title_text="Avg Latency (s)", row=1, col=1,
                     gridcolor="#eee", rangemode="tozero")
    fig.update_xaxes(title_text="Batch Size", type="log",
                     dtick="D1", row=1, col=2, gridcolor="#eee")
    fig.update_yaxes(title_text="Throughput (tok/s)", row=1, col=2,
                     gridcolor="#eee", rangemode="tozero")
    fig.update_xaxes(title_text="Achieved Throughput (tok/s)",
                     row=2, col=1, gridcolor="#eee", rangemode="tozero")
    fig.update_yaxes(title_text="TTFT p50 (ms)", row=2, col=1,
                     gridcolor="#eee", rangemode="tozero")
    fig.update_xaxes(title_text="Request Rate (QPS)", row=2, col=2,
                     gridcolor="#eee")
    fig.update_yaxes(title_text="TTFT (ms, log scale)",
                     row=2, col=2, type="log", gridcolor="#eee")

    fig.update_layout(
        title=dict(
            text=f"<b>Exp 19: Comprehensive Benchmarking</b> — {SMALL_MODEL}",
            x=0.5, xanchor="center",
            font=dict(size=18),
        ),
        template="plotly_white",
        height=900, width=1500,
        margin=dict(l=70, r=40, t=100, b=70),
        font=dict(size=12),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.06,
            xanchor="center", x=0.5,
            bgcolor="rgba(255,255,255,0.7)",
            bordercolor="#ddd", borderwidth=1,
        ),
        plot_bgcolor="white",
    )
    # Subplot title size
    for ann in fig.layout.annotations:
        ann.font = dict(size=13)

    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 19: Comprehensive Benchmarking Suite")
    print("=" * 60)

    all_results = run_experiment()

    print("\n--- Latency Results ---")
    headers = ["Batch", "Avg Latency(s)", "Throughput(tok/s)"]
    rows = []
    for r in all_results.get("latency", []):
        lat = r.get("avg_latency_s")
        thr = (r["batch_size"] * 128) / lat if lat else 0
        rows.append([r["batch_size"], lat or "N/A", thr])
    print_summary_table(headers, rows)

    print("\n--- Throughput Results ---")
    print(f"  {all_results.get('throughput', {})}")

    print("\n--- Serve Results (per QPS) ---")
    headers = ["QPS", "TTFT p50(ms)", "TTFT p95(ms)", "Throughput"]
    rows = [[
        r["qps"],
        r.get("ttft_p50_ms", "N/A"),
        r.get("ttft_p95_ms", "N/A"),
        r.get("throughput_tok_s", "N/A"),
    ] for r in all_results.get("serve", [])]
    print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

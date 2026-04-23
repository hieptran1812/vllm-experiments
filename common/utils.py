"""Shared utilities for vLLM experiments."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import shutil

from common.config import RESULTS_DIR, PLOTS_DIR


def vllm_cli():
    """Return the path to the vllm CLI executable.

    vllm 0.12+ ships a standalone `vllm` command (not python -m vllm).
    """
    path = shutil.which("vllm")
    if path:
        return path
    # Fallback: look next to sys.executable
    candidate = os.path.join(os.path.dirname(sys.executable), "vllm")
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError("Cannot find `vllm` CLI. Is vllm installed?")

# Consistent color palette across all experiments
COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]


# ---------- Timing ----------

@contextmanager
def timer(label=""):
    """Context manager that prints and returns elapsed time."""
    t0 = time.perf_counter()
    result = {"elapsed": 0.0}
    try:
        yield result
    finally:
        result["elapsed"] = time.perf_counter() - t0
        if label:
            print(f"  [{label}] {result['elapsed']:.3f}s")


# ---------- Result I/O ----------

def save_results(experiment_name: str, data: dict):
    """Save experiment results to JSON."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RESULTS_DIR, f"{experiment_name}_{ts}.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"Results saved to {path}")
    return path


def load_latest_results(experiment_name: str) -> dict:
    """Load most recent results for an experiment."""
    import glob
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, f"{experiment_name}_*.json")))
    if not files:
        raise FileNotFoundError(f"No results for {experiment_name}")
    with open(files[-1]) as f:
        return json.load(f)


# ---------- Plotting (Plotly) ----------

def save_plot(fig, experiment_name: str, suffix: str = ""):
    """Save a Plotly figure as an interactive HTML file."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fname = f"{experiment_name}{('_' + suffix) if suffix else ''}.html"
    path = os.path.join(PLOTS_DIR, fname)
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"Plot saved to {path}")
    return path


def new_fig(rows=1, cols=1, subplot_titles=None, title="", height=None, width=None):
    """Create a Plotly subplot figure with sensible defaults."""
    h = height or (500 if rows == 1 else 400 * rows)
    w = width or (900 if cols == 1 else 450 * cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=subplot_titles)
    fig.update_layout(
        title_text=title,
        template="plotly_white",
        height=h,
        width=w,
        hovermode="x unified",
    )
    return fig


def plot_bar_comparison(labels, values_dict, title, ylabel, experiment_name, suffix=""):
    """Create a grouped bar chart comparing multiple conditions."""
    fig = go.Figure()
    for i, (name, values) in enumerate(values_dict.items()):
        fig.add_trace(go.Bar(
            name=name, x=labels, y=values,
            marker_color=COLORS[i % len(COLORS)],
            text=[f"{v:.3f}" for v in values], textposition="auto",
        ))
    fig.update_layout(
        title=title, yaxis_title=ylabel,
        barmode="group", template="plotly_white",
        height=500, width=900,
    )
    return save_plot(fig, experiment_name, suffix)


def plot_line(x, y_dict, title, xlabel, ylabel, experiment_name, suffix="", logx=False):
    """Create a line chart with multiple series."""
    fig = go.Figure()
    for i, (name, y) in enumerate(y_dict.items()):
        fig.add_trace(go.Scatter(
            x=list(x[:len(y)]), y=list(y),
            mode="lines+markers", name=name,
            marker=dict(size=7), line=dict(color=COLORS[i % len(COLORS)]),
        ))
    fig.update_layout(
        title=title, xaxis_title=xlabel, yaxis_title=ylabel,
        template="plotly_white", height=500, width=900,
    )
    if logx:
        fig.update_xaxes(type="log")
    return save_plot(fig, experiment_name, suffix)


# ---------- Server management ----------

def start_vllm_server(model, port=8100, extra_args=None, num_gpus=None, wait=True,
                      gpu_ids=None):
    """Start a vLLM server as a subprocess. Returns the Popen object.

    Pass num_gpus=N to restrict to the first N GPUs from the parent's
    CUDA_VISIBLE_DEVICES (preserving physical IDs for the child process).
    """
    from common.config import DEFAULT_HOST, gpu_string_for_subprocess
    env = os.environ.copy()
    cvd = gpu_string_for_subprocess(num_gpus)
    if cvd is not None:
        env["CUDA_VISIBLE_DEVICES"] = cvd
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--host", DEFAULT_HOST,
        "--port", str(port),
    ]
    if extra_args:
        cmd.extend(extra_args)
    print(f"Starting vLLM server: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )
    if wait:
        wait_for_server(DEFAULT_HOST, port, proc)
    return proc


def wait_for_server(host, port, proc=None, timeout=300):
    """Wait for the vLLM server to become ready."""
    import urllib.request
    url = f"http://{host}:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc and proc.poll() is not None:
            stdout = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Server exited with code {proc.returncode}. Output:\n{stdout[-2000:]}")
        try:
            resp = urllib.request.urlopen(url, timeout=2)
            if resp.status == 200:
                print(f"Server ready on {host}:{port}")
                return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f"Server did not start within {timeout}s")


def stop_server(proc):
    """Gracefully stop a vLLM server process."""
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    print("Server stopped.")


# ---------- OpenAI client helpers ----------

def get_openai_client(port=8100):
    """Get an OpenAI client pointed at a local vLLM server."""
    from openai import OpenAI
    from common.config import DEFAULT_HOST
    return OpenAI(
        base_url=f"http://{DEFAULT_HOST}:{port}/v1",
        api_key="dummy",
    )


def timed_completion(client, model, prompt, max_tokens=128, **kwargs):
    """Send a completion request and return (response, ttft, total_time)."""
    t0 = time.perf_counter()
    ttft = None
    tokens = []

    stream = client.completions.create(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        stream=True,
        **kwargs,
    )
    for chunk in stream:
        if ttft is None:
            ttft = time.perf_counter() - t0
        if chunk.choices and chunk.choices[0].text:
            tokens.append(chunk.choices[0].text)

    total = time.perf_counter() - t0
    text = "".join(tokens)
    return {
        "text": text,
        "ttft": ttft or total,
        "total_time": total,
        "num_tokens": len(tokens),
    }


def print_summary_table(headers, rows):
    """Print a simple aligned table."""
    col_widths = [max(len(str(h)), max(len(str(r[i])) for r in rows))
                  for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_widths)
    print()
    print(fmt.format(*headers))
    print(fmt.format(*["-" * w for w in col_widths]))
    for row in rows:
        print(fmt.format(*[f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]))
    print()

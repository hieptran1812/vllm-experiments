#!/usr/bin/env python3
"""Experiment 16: Guided Decoding (Structured Output).

vLLM technique: FSM-based constrained decoding, grammar bitmasks, xgrammar.

Goal: Show how guided decoding guarantees valid structured output (JSON, regex,
choices) by applying grammar bitmasks at each decode step. The FSM sets
disallowed tokens to -inf logits. This experiment measures validity rate
improvement (should reach 100%), latency overhead of bitmask application,
and effect of schema complexity on FSM compilation time.

Setup:
  - Model: Qwen3-0.6B, GPU: 1x, gpu_memory_utilization=0.7
  - Test 1: 20 JSON generations without guidance (measure invalid JSON rate).
  - Test 2: 20 JSON generations with guided_json (simple flat schema).
  - Test 3: 20 JSON generations with guided_json (nested schema with arrays).
  - Test 4: 10 regex-guided generations (email pattern).
  - Test 5: 5 choice-guided classifications (sentiment: positive/negative/neutral).
  - Outputs: validity rate, latency per method, overhead of guidance.
"""

import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import SMALL_MODEL, DEFAULT_PORT
from common.prompts import JSON_PROMPTS
from common.utils import (
    timer, save_results, save_plot, print_summary_table,
    start_vllm_server, stop_server, get_openai_client,
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

from common.utils import COLORS


EXPERIMENT_NAME = "exp16_guided_decoding"
MAX_TOKENS = 256
NUM_SAMPLES = 20

# JSON schema for guided decoding
USER_PROFILE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "email": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "city": {"type": "string"},
        "occupation": {"type": "string"},
    },
    "required": ["name", "email", "age"],
}

NESTED_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "integer"},
        "product": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "price": {"type": "number"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "price"],
        },
        "quantity": {"type": "integer"},
    },
    "required": ["id", "product", "quantity"],
}


def validate_json(text):
    """Try to parse text as JSON, return (success, parsed_or_error)."""
    try:
        parsed = json.loads(text.strip())
        return True, parsed
    except json.JSONDecodeError as e:
        return False, str(e)


def run_unguided(port, prompts, n_each):
    """Generate JSON without guidance — measure validity rate."""
    client = get_openai_client(port)
    results = []

    for prompt in prompts[:n_each]:
        full_prompt = f"{prompt} Output only valid JSON, nothing else."
        t0 = time.perf_counter()
        resp = client.completions.create(
            model=SMALL_MODEL,
            prompt=full_prompt,
            max_tokens=MAX_TOKENS,
            temperature=0.7,
        )
        elapsed = time.perf_counter() - t0
        text = resp.choices[0].text.strip()
        valid, parsed = validate_json(text)
        results.append({
            "prompt": prompt[:60],
            "text": text[:200],
            "valid_json": valid,
            "time": elapsed,
        })

    valid_count = sum(1 for r in results if r["valid_json"])
    return {
        "method": "unguided",
        "results": results,
        "valid_rate": valid_count / len(results) if results else 0,
        "avg_time": np.mean([r["time"] for r in results]),
    }


def run_guided_json(port, prompts, schema, schema_label, n_each):
    """Generate JSON with guided decoding — measure validity and latency."""
    client = get_openai_client(port)
    results = []

    for prompt in prompts[:n_each]:
        t0 = time.perf_counter()
        try:
            resp = client.completions.create(
                model=SMALL_MODEL,
                prompt=prompt,
                max_tokens=MAX_TOKENS,
                temperature=0.7,
                extra_body={"guided_json": json.dumps(schema)},
            )
            elapsed = time.perf_counter() - t0
            text = resp.choices[0].text.strip()
            valid, parsed = validate_json(text)
            results.append({
                "prompt": prompt[:60],
                "text": text[:200],
                "valid_json": valid,
                "time": elapsed,
                "schema": schema_label,
            })
        except Exception as e:
            elapsed = time.perf_counter() - t0
            results.append({
                "prompt": prompt[:60],
                "text": str(e)[:200],
                "valid_json": False,
                "time": elapsed,
                "schema": schema_label,
                "error": str(e),
            })

    valid_count = sum(1 for r in results if r["valid_json"])
    return {
        "method": f"guided_json ({schema_label})",
        "results": results,
        "valid_rate": valid_count / len(results) if results else 0,
        "avg_time": np.mean([r["time"] for r in results]),
    }


def run_guided_regex(port, n_each):
    """Test regex-guided decoding for structured formats."""
    client = get_openai_client(port)

    # Email-like pattern
    email_pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    prompts = [f"Generate an email address for person {i}." for i in range(n_each)]

    results = []
    for prompt in prompts:
        t0 = time.perf_counter()
        try:
            resp = client.completions.create(
                model=SMALL_MODEL,
                prompt=prompt,
                max_tokens=64,
                temperature=0.7,
                extra_body={"guided_regex": email_pattern},
            )
            elapsed = time.perf_counter() - t0
            text = resp.choices[0].text.strip()
            import re
            matches = bool(re.fullmatch(email_pattern, text))
            results.append({"text": text, "matches_regex": matches, "time": elapsed})
        except Exception as e:
            results.append({"text": str(e), "matches_regex": False,
                            "time": time.perf_counter() - t0, "error": str(e)})

    match_count = sum(1 for r in results if r["matches_regex"])
    return {
        "method": "guided_regex (email)",
        "results": results,
        "valid_rate": match_count / len(results) if results else 0,
        "avg_time": np.mean([r["time"] for r in results]),
    }


def run_guided_choice(port, n_each):
    """Test choice-guided decoding for classification."""
    client = get_openai_client(port)
    choices = ["positive", "negative", "neutral"]
    prompts = [
        "Classify the sentiment: 'I love this product!' ->",
        "Classify the sentiment: 'This is terrible.' ->",
        "Classify the sentiment: 'It's okay I guess.' ->",
        "Classify the sentiment: 'Best purchase ever!' ->",
        "Classify the sentiment: 'Worst experience of my life.' ->",
    ]

    results = []
    for prompt in prompts[:n_each]:
        t0 = time.perf_counter()
        try:
            resp = client.completions.create(
                model=SMALL_MODEL,
                prompt=prompt,
                max_tokens=10,
                temperature=0.0,
                extra_body={"guided_choice": choices},
            )
            elapsed = time.perf_counter() - t0
            text = resp.choices[0].text.strip()
            results.append({
                "prompt": prompt,
                "text": text,
                "valid_choice": text.lower() in choices,
                "time": elapsed,
            })
        except Exception as e:
            results.append({
                "prompt": prompt,
                "text": str(e),
                "valid_choice": False,
                "time": time.perf_counter() - t0,
            })

    return {
        "method": "guided_choice",
        "results": results,
        "valid_rate": sum(1 for r in results if r["valid_choice"]) / len(results) if results else 0,
        "avg_time": np.mean([r["time"] for r in results]),
    }


def run_experiment():
    port = DEFAULT_PORT
    proc = start_vllm_server(
        SMALL_MODEL, port=port,
        extra_args=["--gpu-memory-utilization", "0.7"],
        num_gpus=1,
    )

    try:
        # Warmup
        client = get_openai_client(port)
        client.completions.create(model=SMALL_MODEL, prompt="Hello", max_tokens=5)

        all_results = {}

        print("\n--- Unguided JSON generation ---")
        all_results["unguided"] = run_unguided(port, JSON_PROMPTS * 4, NUM_SAMPLES)

        print("\n--- Guided JSON (simple schema) ---")
        all_results["guided_simple"] = run_guided_json(
            port, JSON_PROMPTS * 4, USER_PROFILE_SCHEMA, "simple", NUM_SAMPLES,
        )

        print("\n--- Guided JSON (nested schema) ---")
        all_results["guided_nested"] = run_guided_json(
            port, JSON_PROMPTS * 4, NESTED_SCHEMA, "nested", NUM_SAMPLES,
        )

        print("\n--- Guided regex (email) ---")
        all_results["guided_regex"] = run_guided_regex(port, 10)

        print("\n--- Guided choice (sentiment) ---")
        all_results["guided_choice"] = run_guided_choice(port, 5)

        return all_results

    finally:
        stop_server(proc)


def plot_results(all_results):
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Output Validity Rate", "Generation Latency",
                        "Guided Decoding Overhead vs Unguided"],
    )

    methods = []
    validity = []
    for key, data in all_results.items():
        methods.append(data["method"][:20])
        validity.append(data["valid_rate"] * 100)

    # Plot 1: Validity rate comparison
    bar_colors = [COLORS[1] if v < 100 else COLORS[2] for v in validity]
    fig.add_trace(
        go.Bar(x=methods, y=validity, marker_color=bar_colors),
        row=1, col=1,
    )
    fig.add_hline(y=100, line_dash="dash", line_color="gray", row=1, col=1)
    fig.update_yaxes(title_text="Validity Rate (%)", range=[0, 110], row=1, col=1)

    # Plot 2: Latency comparison
    times = [all_results[k]["avg_time"] for k in all_results]
    fig.add_trace(
        go.Bar(x=methods, y=times, marker_color=COLORS[0]),
        row=1, col=2,
    )
    fig.update_yaxes(title_text="Avg Time (seconds)", row=1, col=2)

    # Plot 3: Latency overhead of guidance
    if "unguided" in all_results and "guided_simple" in all_results:
        base_time = all_results["unguided"]["avg_time"]
        guided_times = {
            "Simple JSON": all_results.get("guided_simple", {}).get("avg_time", 0),
            "Nested JSON": all_results.get("guided_nested", {}).get("avg_time", 0),
        }
        overheads = {k: ((v / base_time) - 1) * 100 for k, v in guided_times.items() if v > 0}
        if overheads:
            fig.add_trace(
                go.Bar(x=list(overheads.keys()), y=list(overheads.values()),
                       marker_color=COLORS[4]),
                row=1, col=3,
            )
            fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=3)
    fig.update_yaxes(title_text="Overhead (%)", row=1, col=3)

    fig.update_layout(
        title=f"Exp 16: Guided Decoding — {SMALL_MODEL}",
        template="plotly_white",
        height=500, width=1400,
        showlegend=False,
    )
    save_plot(fig, EXPERIMENT_NAME)


def main():
    print("=" * 60)
    print("Experiment 16: Guided Decoding (Structured Output)")
    print("=" * 60)

    all_results = run_experiment()

    headers = ["Method", "Validity %", "Avg Time (s)", "Samples"]
    rows = []
    for key, data in all_results.items():
        rows.append([
            data["method"],
            f"{data['valid_rate']*100:.1f}%",
            data["avg_time"],
            len(data["results"]),
        ])
    print_summary_table(headers, rows)

    save_results(EXPERIMENT_NAME, all_results)
    plot_results(all_results)
    print("Done!")


if __name__ == "__main__":
    main()

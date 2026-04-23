#!/usr/bin/env bash
# Run all vLLM experiments sequentially inside a tmux session.
# Usage: bash run_all.sh [--gpu 4,5,6,7] [--phase N] [--skip-setup]
#
# By default uses GPUs 4-7. Override with --gpu flag.
# Use --phase to start from a specific phase (1-7).
# Use --skip-setup to skip uv environment setup.
#
# The script re-execs itself inside a tmux session named "vllm-experiments".
# The tmux session is left running after completion so you can review output.
# Attach with: tmux attach -t vllm-experiments
# Kill with:   tmux kill-session -t vllm-experiments

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

TMUX_SESSION="vllm-experiments"

# ── tmux wrapper: re-exec inside tmux if not already ──────
if [ -z "${RUN_ALL_IN_TMUX:-}" ]; then
    if ! command -v tmux &>/dev/null; then
        echo "tmux not found. Please install tmux." >&2
        exit 1
    fi

    if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
        echo "tmux session '$TMUX_SESSION' already exists."
        echo "Attach with: tmux attach -t $TMUX_SESSION"
        echo "Or kill it:  tmux kill-session -t $TMUX_SESSION"
        exit 1
    fi

    # Build a safely-quoted argv for re-execution inside tmux
    QUOTED_ARGS=""
    for a in "$@"; do
        QUOTED_ARGS+=" $(printf '%q' "$a")"
    done

    tmux new-session -d -s "$TMUX_SESSION" \
        "RUN_ALL_IN_TMUX=1 bash $(printf '%q' "$0")$QUOTED_ARGS"
    echo "Experiments launched (detached) in tmux session '$TMUX_SESSION'."
    echo "Attach with: tmux attach -t $TMUX_SESSION"
    echo "Kill with:   tmux kill-session -t $TMUX_SESSION"
    exit 0
fi
# ──────────────────────────────────────────────────────────

# Defaults
GPUS="4,5,6,7"
START_PHASE=1
SKIP_SETUP=0

# Parse args
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu) GPUS="$2"; shift 2;;
        --phase) START_PHASE="$2"; shift 2;;
        --skip-setup) SKIP_SETUP=1; shift;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

# ── Environment setup via uv ──────────────────────────────
if [ "$SKIP_SETUP" -eq 0 ]; then
    if ! command -v uv &>/dev/null; then
        echo "uv not found. Installing..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi

    echo "Setting up environment with uv..."
    uv sync
    # Activate the venv so subprocesses (vllm serve, bench) also use it
    source .venv/bin/activate
    echo "Environment ready: $(which python)"
fi
# ──────────────────────────────────────────────────────────

export CUDA_VISIBLE_DEVICES="$GPUS"
echo "============================================"
echo "vLLM Experiment Suite"
echo "============================================"
echo "GPUs: $GPUS"
echo "Starting from phase: $START_PHASE"
echo "Python: $(python --version)"
echo "vLLM: $(python -c 'import vllm; print(vllm.__version__)')"
echo "============================================"
echo ""

run_exp() {
    local name="$1"
    local script="$2"
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Running: $name"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    if python "$script"; then
        echo "✓ $name completed successfully"
    else
        echo "✗ $name FAILED (exit code $?)"
        echo "  Continuing to next experiment..."
    fi
}

# Phase 1: Engine Fundamentals
if [ "$START_PHASE" -le 1 ]; then
    echo ""
    echo "═══════ PHASE 1: Engine Fundamentals ═══════"
    run_exp "Exp 01: Offline vs Online"       exp01_offline_vs_online.py
    run_exp "Exp 03: Eager vs CUDA Graph"     exp03_eager_vs_cudagraph.py
    run_exp "Exp 09: Batch Saturation"        exp09_batch_saturation.py
fi

# Phase 2: KV Cache
if [ "$START_PHASE" -le 2 ]; then
    echo ""
    echo "═══════ PHASE 2: KV Cache & Memory ═══════"
    run_exp "Exp 04: PagedAttention Blocks"   exp04_paged_attention_blocks.py
    run_exp "Exp 05: Prefix Caching"          exp05_prefix_caching.py
    run_exp "Exp 06: Preemption"              exp06_preemption.py
fi

# Phase 3: Batching
if [ "$START_PHASE" -le 3 ]; then
    echo ""
    echo "═══════ PHASE 3: Batching & Prefill ═══════"
    run_exp "Exp 02: Scheduling Policy"       exp02_scheduling_policy.py
    run_exp "Exp 07: Continuous Batching"     exp07_continuous_batching.py
    run_exp "Exp 08: Chunked Prefill"         exp08_chunked_prefill.py
fi

# Phase 4: Speculative Decoding
if [ "$START_PHASE" -le 4 ]; then
    echo ""
    echo "═══════ PHASE 4: Speculative Decoding ═══════"
    run_exp "Exp 10: N-gram Speculation"      exp10_speculative_ngram.py
    run_exp "Exp 11: EAGLE Speculation"       exp11_speculative_eagle.py
    run_exp "Exp 12: Spec Analysis"           exp12_speculative_analysis.py
fi

# Phase 5: Parallelism (uses larger models)
if [ "$START_PHASE" -le 5 ]; then
    echo ""
    echo "═══════ PHASE 5: Parallelism & Scaling ═══════"
    run_exp "Exp 13: Tensor Parallelism"      exp13_tensor_parallelism.py
    run_exp "Exp 14: Data Parallelism"        exp14_data_parallelism.py
    run_exp "Exp 15: Pipeline Parallelism"    exp15_pipeline_parallelism.py
fi

# Phase 6: Advanced Features
if [ "$START_PHASE" -le 6 ]; then
    echo ""
    echo "═══════ PHASE 6: Advanced Features ═══════"
    run_exp "Exp 16: Guided Decoding"         exp16_guided_decoding.py
    run_exp "Exp 17: Disaggregated P/D"       exp17_disaggregated_pd.py
    run_exp "Exp 18: MoE Expert Parallel"     exp18_moe_expert_parallel.py
fi

# Phase 7: Synthesis
if [ "$START_PHASE" -le 7 ]; then
    echo ""
    echo "═══════ PHASE 7: Benchmarking & Synthesis ═══════"
    run_exp "Exp 19: Benchmarking Suite"      exp19_benchmarking.py
    run_exp "Exp 20: Feature Interactions"    exp20_feature_interactions.py
fi

echo ""
echo "============================================"
echo "All experiments complete!"
echo "Results: $SCRIPT_DIR/results/"
echo "Plots:   $SCRIPT_DIR/plots/"
echo "============================================"

if [ -n "${RUN_ALL_IN_TMUX:-}" ]; then
    echo "tmux session '$TMUX_SESSION' is still alive."
    echo "Kill with: tmux kill-session -t $TMUX_SESSION"
fi

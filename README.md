# vLLM Deep-Dive Experiment Suite

A systematic set of 20 experiments that explore every major technique in vLLM's architecture, based on the [Anatomy of vLLM](https://vllm.ai/blog/anatomy-of-vllm) article. Each experiment isolates a specific component, measures its behavior empirically, and produces visualizations.

## Environment

- **Hardware**: 8x NVIDIA H100 80GB HBM3
- **Software**: vLLM 0.12.0, Python 3.13.5
- **Models**: Qwen3-0.6B (fast iteration), Qwen3-32B (scaling tests), Qwen3-30B-A3B (MoE tests)

## Quick Start

```bash
# Run a single experiment
CUDA_VISIBLE_DEVICES=4,5,6,7 python exp01_offline_vs_online.py

# Run all experiments sequentially
bash run_all.sh

# Start from a specific phase
bash run_all.sh --phase 3

# Use specific GPUs
bash run_all.sh --gpu 6,7
```

Results are saved to `results/` (JSON) and `plots/` (PNG).

## Experiments

### Phase 1: Engine Fundamentals

| # | Script | Technique | What It Measures |
|---|--------|-----------|------------------|
| 01 | `exp01_offline_vs_online.py` | LLM engine constructor | Constructor cost breakdown (model load, KV cache init, CUDA graph capture); offline vs server overhead |
| 03 | `exp03_eager_vs_cudagraph.py` | CUDA graph capture | Startup time vs decode latency tradeoff; speedup at different batch sizes |
| 09 | `exp09_batch_saturation.py` | Latency-throughput tradeoff | Finds B_sat — the batch size where step time transitions from flat (HBM-bound) to linear (compute-bound) |

### Phase 2: KV Cache & Memory Management

| # | Script | Technique | What It Measures |
|---|--------|-----------|------------------|
| 04 | `exp04_paged_attention_blocks.py` | PagedAttention | Effect of `gpu_memory_utilization` and block size on num_blocks, throughput, and max concurrency |
| 05 | `exp05_prefix_caching.py` | Automatic prefix caching | TTFT savings from hash-based KV block reuse with shared system prompts; prefix length sweep |
| 06 | `exp06_preemption.py` | KV cache preemption | Latency degradation under memory pressure; ITL jitter from recompute events |

### Phase 3: Batching & Prefill Optimization

| # | Script | Technique | What It Measures |
|---|--------|-----------|------------------|
| 02 | `exp02_scheduling_policy.py` | FCFS vs priority scheduling | TTFT distribution fairness across request classes with varying prompt lengths |
| 07 | `exp07_continuous_batching.py` | Continuous batching | Throughput comparison vs HuggingFace static batching with padding |
| 08 | `exp08_chunked_prefill.py` | Chunked prefill | How `long_prefill_token_threshold` prevents long prompts from starving short requests |

### Phase 4: Speculative Decoding

| # | Script | Technique | What It Measures |
|---|--------|-----------|------------------|
| 10 | `exp10_speculative_ngram.py` | N-gram speculation | Speedup on repetitive (code) vs diverse (creative) text; sweep of k and lookup window |
| 11 | `exp11_speculative_eagle.py` | EAGLE draft model | Trained draft model vs n-gram acceptance rates (falls back to n-gram comparison if no EAGLE model available) |
| 12 | `exp12_speculative_analysis.py` | Acceptance analysis | Verifies speculation is lossless via KL divergence; measures acceptance rate over generation length |

### Phase 5: Parallelism & Scaling

| # | Script | Technique | What It Measures |
|---|--------|-----------|------------------|
| 13 | `exp13_tensor_parallelism.py` | Tensor parallelism (TP) | Throughput scaling efficiency across TP=2,4 with Qwen3-32B; NCCL communication overhead |
| 14 | `exp14_data_parallelism.py` | Data parallelism (DP) | DP=1 vs DP=2 throughput scaling; load balancer behavior under skewed workloads |
| 15 | `exp15_pipeline_parallelism.py` | Pipeline parallelism (PP) | TP=4 vs TP=2+PP=2 latency and throughput tradeoff; pipeline bubble overhead |

### Phase 6: Advanced Features

| # | Script | Technique | What It Measures |
|---|--------|-----------|------------------|
| 16 | `exp16_guided_decoding.py` | FSM-based structured output | JSON validity rate with/without guidance; regex and choice constraints; latency overhead of grammar bitmasks |
| 17 | `exp17_disaggregated_pd.py` | Prefill/decode interference | ITL jitter when prefill bursts interrupt ongoing decode; isolated vs mixed workload comparison |
| 18 | `exp18_moe_expert_parallel.py` | Mixture-of-Experts | Qwen3-30B-A3B (MoE) vs Qwen3-32B (dense) throughput and latency comparison |

### Phase 7: Benchmarking & Synthesis

| # | Script | Technique | What It Measures |
|---|--------|-----------|------------------|
| 19 | `exp19_benchmarking.py` | `vllm bench` suite | Latency, throughput, and serve benchmarks; latency-throughput "hockey stick" curve; saturation QPS |
| 20 | `exp20_feature_interactions.py` | Feature composition | Cumulative benefit of prefix caching + chunked prefill + speculation + guided decoding; negative interaction detection |

## Project Structure

```
.
├── common/
│   ├── config.py       # Model paths, GPU IDs, defaults
│   ├── prompts.py      # Standard prompt sets (short, medium, code, creative, JSON)
│   └── utils.py        # Timing, result I/O, plotting, server management
├── exp01_offline_vs_online.py
├── ...
├── exp20_feature_interactions.py
├── run_all.sh          # Sequential runner with --phase and --gpu flags
├── results/            # JSON outputs (created on first run)
└── plots/              # PNG visualizations (created on first run)
```

## Key Concepts from the Article

| Concept | Where Tested | Core Insight |
|---------|-------------|--------------|
| **PagedAttention** | Exp 4, 5, 6 | Flexible KV cache management via fixed-size blocks eliminates memory fragmentation |
| **Continuous batching** | Exp 7 | Flattens all sequences into a padding-free "super sequence" for GPU efficiency |
| **Chunked prefill** | Exp 8 | Caps tokens per step to prevent long prefills from monopolizing the engine |
| **Prefix caching** | Exp 5 | Hash-based 16-token block reuse skips redundant prefill for shared prompts |
| **Speculative decoding** | Exp 10-12 | Draft model proposes k tokens; target model verifies in one pass — provably lossless |
| **Tensor parallelism** | Exp 13 | Shards model weights across GPUs; all-reduce communication limits scaling |
| **CUDA graphs** | Exp 3 | Pre-recorded kernel launches eliminate per-step dispatch overhead |
| **B_sat** | Exp 9 | Below saturation batch size, adding sequences is "free" (HBM-bound) |
| **Guided decoding** | Exp 16 | FSM bitmasks constrain logits to guarantee valid structured output |

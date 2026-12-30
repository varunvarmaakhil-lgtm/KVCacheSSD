# SSD-backed KV cache and cache-aware routing for agentic LLM serving

Measured experiments on a small LLM, extending my PCDS 2026 paper *Growing Prefixes Meet Finite Caches: When Does Eviction-Aware Routing Pay Off for Agentic LLM Serving?* from a calibrated simulator to real model work.

**Question:** when an agent session's KV cache is evicted while it waits on a tool call, does saving it to the SSD (and loading it back) beat recomputing it, and how does that interact with routing across replicas?

**Short answer:** on an Apple M5 MacBook Air with Qwen2.5-1.5B, loading a saved prefix from the SSD is 6.5–37× faster than recomputing it. Under a tight memory cap it cuts agentic time to first token (TTFT) by 67–86%. Across three replicas, the SSD tier pays off only when the router keeps each session on the replica that holds its cache. Repeated on Qwen3-8B (a 5× larger model), the SSD speed-up grows to 12.6–34.9× and the same conclusions hold.

## Results

### Experiment 1: what a KV cache costs (`experiments/exp1_calibration`)

TTFT after a 32-token turn, median of 20 trials per cell, mains power, drift between rounds under 1%.

| Prefix | Recompute | Memory hit | SSD load (cold) | Speed-up | Cold SSD read | Break-even read speed |
|---|---|---|---|---|---|---|
| 1,024 | 323.8 ms | 19.0 ms | 49.5 ms | 6.5× | 2.01 GB/s | 0.094 GB/s |
| 2,048 | 542.0 ms | 21.0 ms | 62.9 ms | 8.6× | 2.80 GB/s | 0.110 GB/s |
| 4,096 | 1,144.2 ms | 26.5 ms | 68.8 ms | 16.6× | 4.65 GB/s | 0.103 GB/s |
| 8,192 | 2,544.8 ms | 37.3 ms | 97.1 ms | 26.2× | 5.78 GB/s | 0.093 GB/s |
| 16,384 | 6,149.6 ms | 59.1 ms | 166.5 ms | 36.9× | 5.97 GB/s | 0.077 GB/s |

Break-even = KV bytes per token (28,672) ÷ recompute time per token. The measured SSD clears it by 20–78×.

### Experiment 2: one replica under a KV memory cap (`experiments/exp2_single_replica`)

24 agent sessions, LRU eviction of idle sessions. Median TTFT of later turns; all 15 configurations passed the health check.

| Mean tool latency τ | Unlimited memory | Drop, 12k cap | SSD tier, 12k cap | Drop, 24k cap | SSD tier, 24k cap |
|---|---|---|---|---|---|
| 2 s | 642 ms | 3,697 ms | 550 ms (−85%) | 619 ms | 647 ms (+5%) |
| 10 s | 552 ms | 2,339 ms | 339 ms (−86%) | 446 ms | 384 ms (−14%) |
| 30 s | 346 ms | 935 ms | 310 ms (−67%) | 456 ms | 320 ms (−30%) |

At the 12k cap, dropping forced 56–72% of later turns to rebuild; the SSD tier rebuilt none. Paired by request, the median difference (SSD minus drop) at τ = 10 s and 12k is −1,787 ms [95% CI −2,459, −1,090].

**Experiment 2b** (`experiments/exp2b_anomaly`): the unlimited-memory baseline did about 13% more work per request than expected. Cache layout and the number of resident caches were tested in isolation and ruled out (both within 0.3%). The cause is still open.

### Experiment 3: three replicas, four routers (`experiments/exp3_routing`)

Each replica has its own queue, a 12k-token cap and its own SSD folder. 36 sessions. Median TTFT of later turns; share of turns rebuilt in brackets.

| τ | Router | Drop | SSD tier | Change |
|---|---|---|---|---|
| 10 s | Round robin | 1,252 ms (84%) | 1,188 ms (68%) | −5% |
| 10 s | Least loaded | 1,307 ms (82%) | 1,179 ms (70%) | −10% |
| 10 s | Cache affinity | 825 ms (43%) | 503 ms (0%) | −39% |
| 10 s | Estimated TTFT | 954 ms (50%) | 442 ms (9%) | −54% |
| 30 s | Round robin | 925 ms (84%) | 827 ms (65%) | −11% |
| 30 s | Least loaded | 938 ms (83%) | 882 ms (65%) | −6% |
| 30 s | Cache affinity | 718 ms (45%) | 323 ms (0%) | −55% |
| 30 s | Estimated TTFT | 649 ms (48%) | 357 ms (4%) | −45% |

With round robin or least loaded, the SSD tier worsened p95 TTFT by 8–18% at τ = 30 s. Queue-aware placement (estimated TTFT) beat plain cache affinity on p95 only when queues formed (τ = 10 s: 1,313 vs 1,738 ms; τ = 30 s: a tie), consistent with the PCDS finding.

### Repeat on Qwen3-8B (`experiments/qwen3_8b`)

The same experiments on `mlx-community/Qwen3-8B-4bit`, the model behind my TransferLens agent. KV cache 147,457 bytes per token (5.1× the 1.5B model, as predicted from its shape). The scripts are the 1.5B ones with the health-check reference and the router's cost model as options.

**Experiment 1** (median TTFT, 20 trials per cell, drift under 1%):

| Prefix | Recompute | SSD cold | SSD speed-up (8B) | SSD speed-up (1.5B) | Break-even |
|---|---|---|---|---|---|
| 1,024 | 1,513 ms | 120 ms | 12.6× | 6.5× | 0.103 GB/s |
| 2,048 | 2,708 ms | 150 ms | 18.1× | 8.6× | 0.113 GB/s |
| 4,096 | 5,604 ms | 208 ms | 27.0× | 16.6× | 0.109 GB/s |
| 8,192 | 12,301 ms | 353 ms | 34.9× | 26.2× | 0.099 GB/s |

Recompute per token is also about 5× slower, so the break-even stays near 0.1 GB/s. Stopped at 8k tokens: at 8k, memory pressure widened the tails of the memory and SSD cases.

**Experiment 2** (one replica, 12k-token cap). With the 1.5B arrival rate (a session every 10 s) the 8B server is overloaded (queueing about 90% of TTFT); the SSD tier cut median TTFT by 51–75% and rebuilt nothing, against 90–92% of turns for drop. With arrivals 5× slower (every 50 s):

| τ | Drop p50 / p95 | SSD p50 / p95 | Turns evicted |
|---|---|---|---|
| 2 s | 1.66 / 4.90 s | 1.52 / 5.45 s | none |
| 10 s | 1.30 / 5.32 s | 1.43 / 4.40 s | about 2% |
| 30 s | 2.24 / 12.44 s | 1.85 / 5.92 s | 24% |

At τ = 2 and 10 s the cap held almost every session, so differences are run-to-run noise (about ±10%). At τ = 30 s the SSD tier halved p95 TTFT. This run was split across two result folders after `sudo purge` lost its permission mid-run; `combine8b.py` merges them, taking each configuration from one complete run.

**Experiment 3** (three replicas, τ = 30 s, a session every 16.7 s; p50 / p95, share of turns rebuilt):

| Router | Drop | SSD tier | SSD change, p50 / p95 |
|---|---|---|---|
| Round robin | 4.09 / 7.63 s (72%) | 4.86 / 10.88 s (69%) | +19% / +43% |
| Cache affinity | 2.15 / 6.16 s (6.5%) | 1.33 / 5.24 s (0%) | −38% / −15% |
| Estimated TTFT | 1.54 / 6.12 s (11%) | 1.32 / 4.71 s (5%) | −15% / −23% |

Same lesson as the 1.5B model: with round robin, each 8B save (about 1 s, synchronous) is rarely used, so the SSD tier hurts the tail. The estimate/drop row is a healthy rerun; the first run was flagged slowed and looked twice as slow.

## Method

- **Hardware:** MacBook Air (Apple M5, fanless), 16 GB unified memory, internal NVMe SSD. Unified memory has no separate CPU-RAM tier, so the hierarchy is memory ↔ SSD.
- **Software:** Python 3.14, mlx 0.33.0, mlx-lm 0.32.2. Models: `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (KV cache 28,672 bytes per token) and `mlx-community/Qwen3-8B-4bit` (147,457 bytes per token), both with a 16-bit KV cache.
- **Hardware-in-the-loop:** every prefill, decode, SSD write (with `fsync`) and cold SSD read (after `purge` empties the macOS file cache) runs on the Mac and is timed. In Experiments 2 and 3, tool waits, arrivals and FIFO queueing run on a virtual clock that advances by the measured service times. This models independent replicas on one GPU. It is measured service times composed by a queueing model, **not** a live multi-GPU deployment.
- **Workload:** each session sends a 1,000–2,000-token prompt, then 6 tool turns of 200–800 tokens with exponential tool latency (mean τ) and 32-token replies. Token IDs are random. The same trace runs under every policy, so comparisons are paired.
- **Controls:** mains power only; rests after heavy work; a gate that waits for Nominal thermal pressure before each configuration; and a fixed health check (a 1,056-token prefill, about 322 ms on a cool Mac) before and after every configuration, flagging anything more than 10% slower.

## Running it

Requires an Apple Silicon Mac. Plug in the charger: on battery, timings were distorted by up to 9×.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo -v                                   # purge and powermetrics need admin rights

# Experiment 1 (about 15 min)
caffeinate -i python experiments/exp1_calibration/kv_tier_sweep.py

# Experiment 2 (about 2 h; --quick for a smoke test), then the analysis
caffeinate -i python experiments/exp2_single_replica/exp2_cool.py
python experiments/exp2_single_replica/analyze_exp2.py results/exp2_<timestamp>

# Experiment 2b (about 6 min)
caffeinate -i python experiments/exp2b_anomaly/exp2b_layout_fix.py

# Experiment 3 (about 3 h; --quick for a smoke test)
caffeinate -i python experiments/exp3_routing/exp3_routing.py

# Qwen3-8B repeat (results in the text above)
M=mlx-community/Qwen3-8B-4bit
caffeinate -i python experiments/exp1_calibration/kv_tier_sweep.py --model $M --lengths 1024,2048,4096,8192 --out results_qwen3_8b
caffeinate -dis python experiments/qwen3_8b/exp2_qwen8b.py --model $M --ref-probe-ms 1513 --budgets 12000 --policies drop,ssd --arrival-gap 50 --out results_qwen3_8b
python experiments/qwen3_8b/combine8b.py results_qwen3_8b/exp2_<first> results_qwen3_8b/exp2_<rerun>   # only if a run was split
caffeinate -dis python experiments/qwen3_8b/exp3_qwen8b.py --model $M --ref-probe-ms 1513 --kv-bytes 147456 --est-us-base 1250 --est-us-ctx 0.03 --est-decode-ms 1070 --routers rr,cache,estimate --tiers drop,ssd --taus 30 --arrival-gap 16.7 --out results_qwen3_8b
```

Run from the repository root; results go to `results/`. Each run writes every request or trial to a CSV, plus an environment file (machine, versions, power, thermal state, health checks) and a summary.

## Testing without a Mac

`tests/stub/` is a tiny fake of `mlx` and `mlx_lm` used to check the experiments' logic (eviction, routing, SSD bookkeeping, file cleanup) on any machine. See `tests/README.md`. Timings from the stub are meaningless.

## Repository layout

| Path | Contents |
|---|---|
| `experiments/` | The final version of each experiment script |
| `archive/` | Earlier versions, kept for the record of how the method evolved |
| `tests/stub/` | Fake MLX for logic tests |
| `results/` | Where runs write their output |

## Limitations

Not a live cluster (no batching, no I/O overlap); synchronous saves (conservative for the SSD tier); one fanless laptop and two models (1.5B and 8B) (on fast GPU servers, recompute is cheaper and the break-even moves); a synthetic workload; one run per configuration in Experiment 3 (about ±15% run-to-run); the estimated-TTFT router reads true cache state, so it is an upper bound for an eviction-aware router with a shadow cache directory.

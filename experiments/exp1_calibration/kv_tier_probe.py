"""
kv_tier_probe.py - First calibration experiment (single prompt length).

Question: for an agent session whose prefix was evicted, what does it cost to
get going again if we (A) recompute the prefix, (B) still have it in memory,
or (C) load it back from the SSD?

Usage:
    sudo -v                              # cache your sudo password (needed for `purge`)
    python kv_tier_probe.py 4096         # prefix length in tokens

Every number printed is measured on this machine; nothing is estimated.
"""
import os
import subprocess
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import (
    load_prompt_cache,
    make_prompt_cache,
    save_prompt_cache,
    trim_prompt_cache,
)

MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
PREFIX_LEN = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
SUFFIX_LEN = 32          # the "new turn" after a tool call returns
REPEATS = 5
CHUNK = 2048             # chunked prefill, like real serving engines
CACHE_FILE = os.path.expanduser("~/kvssd/kv_prefix.safetensors")


def run(tokens, cache):
    """Feed tokens through the model in chunks; return the first new token.
    mx.eval forces MLX (which is lazy) to actually do the work before we stop the clock."""
    for i in range(0, tokens.size, CHUNK):
        logits = model(tokens[i:i + CHUNK][None], cache=cache)
    nxt = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(nxt, [c.state for c in cache])
    return nxt


def purge_page_cache():
    """Drop macOS's in-RAM copy of files, so a 'disk' read really hits the SSD."""
    r = subprocess.run(["sudo", "-n", "purge"], capture_output=True)
    if r.returncode != 0:
        sys.exit("`sudo purge` failed - run `sudo -v` first, then rerun the script.")


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


model, _ = load(MODEL)
mx.random.seed(0)
# Random token IDs: attention cost depends on length, not on what the text says.
prefix = mx.random.randint(100, 30000, (PREFIX_LEN,))
suffix = mx.random.randint(100, 30000, (SUFFIX_LEN,))
full = mx.concatenate([prefix, suffix])

# Warm-up: the first run compiles GPU kernels; never time it.
run(full, make_prompt_cache(model))

# (A) Recompute: no cache at all, prefill prefix + suffix.
recompute = []
for _ in range(REPEATS):
    c = make_prompt_cache(model)
    t0 = time.perf_counter()
    run(full, c)
    recompute.append(time.perf_counter() - t0)

# Build the prefix cache once, and save it to the SSD.
prefix_cache = make_prompt_cache(model)
run(prefix, prefix_cache)
save_prompt_cache(CACHE_FILE, prefix_cache)
file_mb = os.path.getsize(CACHE_FILE) / 1e6

# (B) Memory hit: prefix already cached, only the suffix is new.
memory = []
for _ in range(REPEATS):
    t0 = time.perf_counter()
    run(suffix, prefix_cache)
    memory.append(time.perf_counter() - t0)
    trim_prompt_cache(prefix_cache, SUFFIX_LEN)   # undo, so every trial starts the same

# (C) SSD hit, cold: purge first, then load from disk + process the suffix.
ssd_cold, load_cold = [], []
for _ in range(REPEATS):
    purge_page_cache()
    t0 = time.perf_counter()
    c = load_prompt_cache(CACHE_FILE)
    mx.eval([x.state for x in c])
    t1 = time.perf_counter()
    run(suffix, c)
    t2 = time.perf_counter()
    load_cold.append(t1 - t0)
    ssd_cold.append(t2 - t0)

# (D) SSD hit, warm: same, but without purge (shows the page-cache trap).
ssd_warm = []
for _ in range(REPEATS):
    t0 = time.perf_counter()
    c = load_prompt_cache(CACHE_FILE)
    run(suffix, c)
    ssd_warm.append(time.perf_counter() - t0)

ms = lambda xs: f"{median(xs) * 1000:8.1f} ms"
print(f"\nmodel={MODEL}  prefix={PREFIX_LEN}  suffix={SUFFIX_LEN}  repeats={REPEATS} (medians)")
print(f"KV file size            : {file_mb:8.1f} MB  ({file_mb * 1e6 / PREFIX_LEN:,.0f} bytes/token)")
print(f"(A) recompute           : {ms(recompute)}")
print(f"(B) memory hit          : {ms(memory)}")
print(f"(C) SSD hit, cold       : {ms(ssd_cold)}   of which load: {ms(load_cold)}")
print(f"(D) SSD hit, page-cached: {ms(ssd_warm)}")
print(f"Effective cold read     : {file_mb / median(load_cold) / 1000:8.2f} GB/s")
print(f"Recompute cost per token: {median(recompute) / (PREFIX_LEN + SUFFIX_LEN) * 1e6:8.1f} us")

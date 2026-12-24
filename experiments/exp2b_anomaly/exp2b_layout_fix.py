"""
exp2b_layout.py - Why are memory-resident KV caches slower to extend than freshly loaded ones?

Experiment 2 found: extending a session's KV cache that stayed in memory for many turns
cost ~480-626 us per new token, but only ~416-446 us right after loading it from the SSD.
Two hypotheses:
  (a) LAYOUT    - a cache grown turn by turn (in-place appends) is laid out less
                  efficiently than an exact-size cache loaded from a file.
  (b) FOOTPRINT - having many other sessions' caches resident slows everything down.

Design: one session's KV cache (1,500-token prompt + 5 tool turns of 500 tokens, each followed
by a 32-token reply, as in Exp 2). Then we time prefilling the SAME 500 new tokens on
four versions of that same context:
  grown     - the cache as it grew in memory (trimmed back after every trial)
  reloaded  - saved to a file and loaded back (page-cached; NO purge - we test layout, not I/O)
  copied    - an in-memory copy with exact-size arrays (no file involved)
  rebuilt   - the whole context prefilled from scratch into a new cache
Each with 0 or 20 OTHER idle session caches resident (footprint).
All trials shuffled; 15 trials per cell; rest after each trial; health probe start and end.

Usage:  caffeinate -i python exp2b_layout.py
"""
import os
import random
import statistics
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
PROMPT, TURNS, TOOL, REPLY, NEW = 1500, 5, 500, 32, 500
FOOTPRINTS = [0, 20]
VARIANTS = ["grown", "reloaded", "copied", "rebuilt"]
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 15
CHUNK = 2048
OUT = "results/exp2b"
os.makedirs(OUT, exist_ok=True)

model, _ = load(MODEL)
rng = random.Random(0)


def toks(n):
    return [rng.randint(100, 30000) for _ in range(n)]


def run(tokens, cache):
    t = mx.array(tokens)
    for i in range(0, t.size, CHUNK):
        logits = model(t[i:i + CHUNK][None], cache=cache)
    tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(tok, [c.state for c in cache])
    return tok


def decode(first, cache, n):
    out, tok = [int(first.item())], first
    for _ in range(n - 1):
        logits = model(tok.reshape(1, 1), cache=cache)
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(tok)
        out.append(int(tok.item()))
    return out


def grow_session():
    """Build a cache the way Exp 2 does: prompt, then tool turns with real replies."""
    cache, context = make_prompt_cache(model), []
    pending = toks(PROMPT)
    for turn in range(TURNS + 1):
        context += pending
        out = decode(run(pending, cache), cache, REPLY)
        context += out[:-1]            # last reply token not fed yet (as in Exp 2)
        pending = [out[-1]] + (toks(TOOL) if turn < TURNS else [])
    context += [pending[0]]
    run(pending[:1], cache)            # feed the last reply token so cache == context
    return cache, context


def exact_copy(cache):
    c2 = make_prompt_cache(model)
    for src, dst in zip(cache, c2):
        # state may hold 2 or more items depending on the mlx-lm version: copy every array
        st = src.state
        new = tuple(x * 1 if isinstance(x, mx.array) else x for x in st)  # fresh exact-size arrays
        mx.eval([x for x in new if isinstance(x, mx.array)])
        dst.state = new
        if hasattr(src, "meta_state"):
            dst.meta_state = src.meta_state
    return c2


def probe():
    ts = []
    for _ in range(3):
        c = make_prompt_cache(model)
        t0 = time.perf_counter()
        run(list(range(100, 1156)), c)
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


print("Warming up and building caches...")
for _ in range(2):
    run(toks(2000), make_prompt_cache(model))
start_probe = probe()

session, context = grow_session()
new_tokens = toks(NEW)
path = os.path.join(OUT, "session.safetensors")
save_prompt_cache(path, session)
print(f"Session context: {len(context)} tokens.  Health probe at start: {start_probe:.1f} ms")

results = {(v, f): [] for v in VARIANTS for f in FOOTPRINTS}
others = []
for f in sorted(FOOTPRINTS):
    while len(others) < f:
        others.append(grow_session()[0])            # idle caches that stay resident
    sched = [v for v in VARIANTS for _ in range(REPEATS)]
    rng.shuffle(sched)
    for i, v in enumerate(sched):
        if v == "grown":
            c = session
        elif v == "reloaded":
            c = load_prompt_cache(path)
            mx.eval([x.state for x in c])
        elif v == "copied":
            c = exact_copy(session)
        else:
            c = make_prompt_cache(model)
            run(context, c)
        t0 = time.perf_counter()
        run(new_tokens, c)
        dt = time.perf_counter() - t0
        results[(v, f)].append(dt * 1e6 / NEW)
        if v == "grown":
            trim_prompt_cache(session, NEW)          # back to the same state
        del c
        print(f"\r  footprint {f:>2} other caches: {i + 1}/{len(sched)} ", end="", flush=True)
        time.sleep(2 * dt)
    print()
end_probe = probe()

lines = [f"\nExp 2b - prefill cost of {NEW} new tokens on a {len(context)}-token context, "
         f"{REPEATS} trials per cell (us per new token)",
         f"Health probe: start {start_probe:.1f} ms, end {end_probe:.1f} ms (Exp 1 reference ~324)\n",
         f"{'variant':<9} {'others':>6} {'median':>8} {'25th':>8} {'75th':>8} {'vs reloaded':>12}"]
for f in sorted(FOOTPRINTS):
    ref = statistics.median(results[("reloaded", f)])
    for v in VARIANTS:
        xs = sorted(results[(v, f)])
        q = statistics.quantiles(xs, n=4, method="inclusive")
        lines.append(f"{v:<9} {f:>6} {statistics.median(xs):>8.1f} {q[0]:>8.1f} {q[2]:>8.1f} "
                     f"{100 * (statistics.median(xs) / ref - 1):>+11.1f}%")
    lines.append("")
lines.append("Reading it: if 'grown' is slower than 'reloaded'/'copied' at 0 others -> LAYOUT.")
lines.append("            if everything is slower with 20 others than with 0      -> FOOTPRINT.")
text = "\n".join(lines)
print(text)
with open(os.path.join(OUT, f"summary_{time.strftime('%Y%m%d_%H%M%S')}.txt"), "w") as fh:
    fh.write(text + "\n")
os.remove(path)

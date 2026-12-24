"""
kv_tier_sweep.py - Experiment 1, reliable version.

Question: after an agent's prefix KV cache has been evicted, what is the time to
first token (TTFT) if we
    recompute  - rebuild it from scratch,
    memory     - it is still in memory (upper bound),
    ssd_cold   - load it from the SSD with the macOS file cache purged first,
    ssd_warm   - load it from a file that macOS still holds in RAM (the trap)?

Reliability measures
  * Model loaded once; GPU kernels warmed up before any timing.
  * Every (length, case) cell gets ROUNDS x REPEATS trials (default 4 x 5 = 20).
  * Order of lengths is shuffled every round, and the order of cases is shuffled
    within each length, so slow drift (heat, background apps) cannot favour
    any single case or length.
  * Every trial is written to a CSV as it happens (raw data, nothing lost on a crash).
  * Machine, software versions, power source and thermal state are recorded.
  * Drift check at the end: recompute time per round, per length.

v2 adds: rest after every recompute trial (--cooldown x its duration), rest
between rounds (--round-pause), and macOS thermal pressure logged per block.

Usage
    sudo -v
    caffeinate -i python kv_tier_sweep.py
Options: --rounds 4 --repeats 5 --lengths 1024,2048,4096,8192,16384
"""
import argparse
import csv
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime

import mlx.core as mx
import mlx_lm
from mlx_lm import load
from mlx_lm.models.cache import (
    load_prompt_cache,
    make_prompt_cache,
    save_prompt_cache,
    trim_prompt_cache,
)

p = argparse.ArgumentParser()
p.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
p.add_argument("--lengths", default="1024,2048,4096,8192,16384")
p.add_argument("--rounds", type=int, default=4)
p.add_argument("--repeats", type=int, default=5, help="trials per case, per length, per round")
p.add_argument("--suffix", type=int, default=32, help="new tokens after the tool call returns")
p.add_argument("--chunk", type=int, default=2048, help="prefill chunk size")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results")
p.add_argument("--cooldown", type=float, default=2.0,
               help="after each recompute trial, rest this many times its duration")
p.add_argument("--round-pause", type=int, default=60, help="seconds of rest between rounds")
args = p.parse_args()

CASES = ["recompute", "memory", "ssd_cold", "ssd_warm"]
LENGTHS = [int(x) for x in args.lengths.split(",")]
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
os.makedirs(os.path.join(args.out, "kv_files"), exist_ok=True)
csv_path = os.path.join(args.out, f"trials_{stamp}.csv")
env_path = os.path.join(args.out, f"env_{stamp}.json")
summary_path = os.path.join(args.out, f"summary_{stamp}.txt")


# ---------- helpers ----------
def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def purge():
    """Drop macOS's in-RAM copy of files so the next read really hits the SSD."""
    rc, _ = sh(["sudo", "-n", "purge"])
    if rc != 0:
        sys.exit(f"\n`sudo purge` failed (sudo password expired?). "
                 f"Trials so far are saved in {csv_path}")


def thermal_state():
    _, out = sh(["pmset", "-g", "therm"])
    return " | ".join(l.strip() for l in out.splitlines() if l.strip())[:200]


def thermal_pressure():
    """macOS thermal pressure level (Nominal / Moderate / Heavy / ...), via powermetrics."""
    rc, out = sh(["sudo", "-n", "powermetrics", "-n", "1", "-i", "200", "--samplers", "thermal"])
    for line in out.splitlines():
        if "pressure level" in line.lower():
            return line.split(":")[-1].strip()
    return "unknown"


def clear_mlx_buffers():
    """Free MLX's reusable GPU buffers so every trial starts from the same state."""
    fn = getattr(mx, "clear_cache", None)
    if fn is None:
        fn = getattr(getattr(mx, "metal", None), "clear_cache", None)
    if fn is not None:
        fn()


def run(tokens, cache):
    """Process tokens in chunks and return the first new token.
    mx.eval forces MLX (lazy) to finish the work before the clock stops."""
    for i in range(0, tokens.size, args.chunk):
        logits = model(tokens[i:i + args.chunk][None], cache=cache)
    nxt = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(nxt, [c.state for c in cache])
    return nxt


def q(xs):
    """median, 25th and 75th percentile, min, max"""
    xs = sorted(xs)
    if len(xs) >= 2:
        p25, _, p75 = statistics.quantiles(xs, n=4, method="inclusive")
    else:
        p25 = p75 = xs[0]
    return statistics.median(xs), p25, p75, xs[0], xs[-1]


# ---------- pre-flight checks ----------
if sh(["sudo", "-n", "true"])[0] != 0:
    sys.exit("Run `sudo -v` first (needed for `purge`), then rerun.")
_, batt = sh(["pmset", "-g", "batt"])
on_ac = "AC Power" in batt
if not on_ac:
    print("WARNING: running on battery. Plug in for consistent performance.\n")

env = {
    "date": datetime.now().isoformat(timespec="seconds"),
    "model": args.model,
    "args": vars(args),
    "machine": sh(["sysctl", "-n", "hw.model"])[1],
    "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"])[1],
    "memory_bytes": sh(["sysctl", "-n", "hw.memsize"])[1],
    "macos": platform.mac_ver()[0],
    "python": platform.python_version(),
    "mlx": getattr(mx, "__version__", "?"),
    "mlx_lm": getattr(mlx_lm, "__version__", "?"),
    "on_ac_power": on_ac,
    "thermal_at_start": thermal_state(),
}

# ---------- setup ----------
model, _ = load(args.model)
mx.random.seed(args.seed)
# Random token IDs: attention cost depends on length, not on the words.
base = mx.random.randint(100, 30000, (max(LENGTHS),))
suffix = mx.random.randint(100, 30000, (args.suffix,))
mx.eval(base, suffix)

print("Warming up GPU kernels...")
for _ in range(2):
    run(mx.concatenate([base[:2048], suffix]), make_prompt_cache(model))

rng = random.Random(args.seed)
total = args.rounds * len(LENGTHS) * len(CASES) * args.repeats
done = 0
rows = []
kv_bytes = {}
t_start = time.time()

f = open(csv_path, "w", newline="")
w = csv.writer(f)
w.writerow(["round", "length", "case", "ttft_ms", "load_ms", "suffix_ms",
            "kv_bytes", "elapsed_s", "thermal_pressure"])
pressure_log = []

# ---------- main loop ----------
for rnd in range(1, args.rounds + 1):
    if rnd > 1:
        for s_left in range(args.round_pause, 0, -1):
            print(f"\r  resting between rounds: {s_left:3d}s ", end="", flush=True)
            time.sleep(1)
    env[f"thermal_round_{rnd}"] = thermal_state()
    order = LENGTHS[:]
    rng.shuffle(order)
    for n in order:
        prefix = base[:n]
        full = mx.concatenate([prefix, suffix])
        kv_file = os.path.join(args.out, "kv_files", f"prefix_{n}.safetensors")

        # Build this length's prefix cache and save it to the SSD.
        clear_mlx_buffers()
        prefix_cache = make_prompt_cache(model)
        run(prefix, prefix_cache)
        save_prompt_cache(kv_file, prefix_cache)
        kv_bytes[n] = os.path.getsize(kv_file)
        pressure = thermal_pressure()
        pressure_log.append((rnd, n, pressure))
        c = load_prompt_cache(kv_file)          # prime the file cache for ssd_warm
        mx.eval([x.state for x in c])
        del c

        schedule = CASES * args.repeats
        rng.shuffle(schedule)
        for case in schedule:
            clear_mlx_buffers()
            load_ms = suffix_ms = ""
            if case == "recompute":
                c = make_prompt_cache(model)
                t0 = time.perf_counter()
                run(full, c)
                t2 = time.perf_counter()
                del c
                time.sleep(args.cooldown * (t2 - t0))   # let the chip cool after heavy work
            elif case == "memory":
                t0 = time.perf_counter()
                run(suffix, prefix_cache)
                t2 = time.perf_counter()
                suffix_ms = (t2 - t0) * 1000
                trim_prompt_cache(prefix_cache, args.suffix)  # back to the same start state
            else:
                if case == "ssd_cold":
                    purge()
                t0 = time.perf_counter()
                c = load_prompt_cache(kv_file)
                mx.eval([x.state for x in c])
                t1 = time.perf_counter()
                run(suffix, c)
                t2 = time.perf_counter()
                load_ms = (t1 - t0) * 1000
                suffix_ms = (t2 - t1) * 1000
            ttft = (t2 - t0) * 1000
            row = [rnd, n, case, round(ttft, 3),
                   round(load_ms, 3) if load_ms != "" else "",
                   round(suffix_ms, 3) if suffix_ms != "" else "",
                   kv_bytes[n], round(time.time() - t_start, 1), pressure]
            w.writerow(row)
            f.flush()
            rows.append(dict(round=rnd, length=n, case=case, ttft=ttft,
                             load=load_ms, suffix=suffix_ms))

            done += 1
            el = time.time() - t_start
            eta = el / done * (total - done)
            filled = int(30 * done / total)
            print(f"\r[{'#' * filled}{'.' * (30 - filled)}] {done}/{total}  "
                  f"round {rnd}/{args.rounds}  len {n:>5}  {case:<9}  "
                  f"ETA {eta / 60:4.1f} min ", end="", flush=True)
        del prefix_cache
f.close()

env["thermal_at_end"] = thermal_state()
env["total_minutes"] = round((time.time() - t_start) / 60, 1)
with open(env_path, "w") as fh:
    json.dump(env, fh, indent=2)

# ---------- summary ----------
out = []
say = out.append
n_per_cell = args.rounds * args.repeats
say(f"\n\nmodel={args.model}  suffix={args.suffix}  n={n_per_cell} trials per cell  "
    f"runtime={env['total_minutes']} min  AC power={on_ac}")
say("TTFT in ms: median [25th-75th percentile] (min-max)\n")


def cell(n, case, key="ttft"):
    return [r[key] for r in rows if r["length"] == n and r["case"] == case]


for n in sorted(LENGTHS):
    say(f"--- prefix {n} tokens   KV file {kv_bytes[n] / 1e6:.1f} MB "
        f"({kv_bytes[n] / n:,.0f} bytes/token)")
    for case in CASES:
        m, a, b, lo, hi = q(cell(n, case))
        say(f"  {case:<10} {m:9.1f}  [{a:8.1f} - {b:8.1f}]  ({lo:8.1f} - {hi:8.1f})")
    rec = statistics.median(cell(n, "recompute"))
    cold = statistics.median(cell(n, "ssd_cold"))
    cold_load = statistics.median(cell(n, "ssd_cold", "load"))
    cold_suffix = statistics.median(cell(n, "ssd_cold", "suffix"))
    mem_suffix = statistics.median(cell(n, "memory", "suffix"))
    per_tok_us = rec / (n + args.suffix) * 1000
    breakeven = (kv_bytes[n] / n) / (per_tok_us * 1e-6) / 1e9
    say(f"  cold SSD read {kv_bytes[n] / cold_load / 1e6:5.2f} GB/s | "
        f"recompute {per_tok_us:6.1f} us/token | break-even {breakeven:5.3f} GB/s | "
        f"SSD-cold speed-up over recompute {rec / cold:5.1f}x")
    say(f"  cold-load extra cost on the new tokens: {cold_suffix - mem_suffix:6.1f} ms "
        f"(ssd_cold suffix {cold_suffix:.1f} vs memory {mem_suffix:.1f})")

say("\nDrift check - median recompute time (ms) per round, by length:")
worst = 1.0
for n in sorted(LENGTHS):
    per_round = [statistics.median([r["ttft"] for r in rows if r["length"] == n
                                    and r["case"] == "recompute" and r["round"] == k])
                 for k in range(1, args.rounds + 1)]
    ratio = max(per_round) / min(per_round)
    worst = max(worst, ratio)
    say(f"  {n:>5}: " + "  ".join(f"{v:8.1f}" for v in per_round) + f"   max/min {ratio:.3f}")
say("  -> " + ("No meaningful drift (all within 5%)." if worst <= 1.05 else
               f"Drift up to {(worst - 1) * 100:.1f}% between rounds - report it."))
say("\nThermal pressure at the start of each length block (round, length: level):")
say("  " + "  ".join(f"r{r}/{n}:{lvl}" for r, n, lvl in pressure_log))
say(f"\nRaw trials: {csv_path}\nEnvironment: {env_path}")

text = "\n".join(out)
print(text)
with open(summary_path, "w") as fh:
    fh.write(text + "\n")

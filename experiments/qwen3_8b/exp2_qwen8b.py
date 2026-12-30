"""
kv_agentic.py - Experiment 2: agent sessions competing for limited KV memory.

Question
  Many agent sessions share one model. Each session: a prompt, then several turns of
  (tool call -> wait -> tool result comes back -> model replies). Memory for KV caches
  is capped. When it is full, the least-recently-used idle session is evicted.
  Policies for an evicted session:
    inf  - no memory cap (upper bound: nothing is ever evicted)
    drop - throw the KV cache away; rebuild the whole context next turn
    ssd  - save it to the SSD; load it back next turn
  How do time to first token (TTFT) and tail latency compare?

Method ("hardware-in-the-loop")
  * Every model computation is REAL and timed on this Mac: prefill, decoding of the reply,
    saving evicted caches to the SSD (with fsync), loading them back (file cache purged
    first, so reads really hit the SSD).
  * Waiting is VIRTUAL: tool latencies, session arrivals and queueing are kept on a virtual
    clock. The server is one FIFO queue serving one request at a time (no batching), and
    each request occupies it for exactly its measured service time. This lets us test
    30-second tool calls without waiting 30 real seconds, and keeps purge/bookkeeping
    time out of the results.
  * Report this honestly as "measured service times + virtual-time queueing", not as a
    live serving deployment. (Experiment 3 will use a real server.)
  * Each tool latency gets one fixed workload trace (same seed), reused for every policy
    and budget, so comparisons are paired.
  * Saves happen synchronously on the request that needs the space (conservative: real
    systems write in the background).

v3 (exp2_cool.py): before every configuration the script waits until the Mac is
cool again (health probe within 10% of the start-of-run baseline AND macOS thermal
pressure "Nominal"); rest after each request raised to 2x its service time.
v2: a health-check probe (fixed 1,056-token prefill) runs before and after every
configuration; configurations where the Mac was slowed are flagged in the summary.

Usage
    sudo -v
    caffeinate -i python kv_agentic.py --quick     # 2-3 minute smoke test first
    caffeinate -i python kv_agentic.py             # full run (about an hour)
"""
import argparse
import csv
import heapq
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime

import mlx.core as mx
import mlx_lm
from mlx_lm import load
from mlx_lm.models.cache import load_prompt_cache, make_prompt_cache, save_prompt_cache

p = argparse.ArgumentParser()
p.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
p.add_argument("--sessions", type=int, default=24)
p.add_argument("--turns", type=int, default=6, help="tool turns per session (after the first prompt)")
p.add_argument("--prompt", default="1000,2000", help="initial prompt length range, tokens")
p.add_argument("--tool-out", default="200,800", help="tool result length range, tokens")
p.add_argument("--reply", type=int, default=32, help="tokens the model generates per turn")
p.add_argument("--arrival-gap", type=float, default=10.0, help="mean seconds between new sessions")
p.add_argument("--taus", default="2,10,30", help="mean tool latencies to test, seconds")
p.add_argument("--budgets", default="12000,24000", help="KV memory caps to test, tokens")
p.add_argument("--policies", default="inf,drop,ssd")
p.add_argument("--cooldown", type=float, default=2.0, help="real rest after each request, x its service time")
p.add_argument("--chunk", type=int, default=2048)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results")
p.add_argument("--quick", action="store_true", help="small smoke test")
p.add_argument("--probe-tolerance", type=float, default=0.10,
               help="flag a config if the health-check probe is this much slower than the best probe")
p.add_argument("--max-gate-min", type=float, default=20.0,
               help="longest time to wait for the Mac to cool before a config")
p.add_argument("--ref-probe-ms", type=float, default=324.0)
p.add_argument("--no-purge", action="store_true", help="TESTING ONLY: skip purge (SSD reads become invalid)")
args = p.parse_args()

if args.quick:
    args.sessions, args.turns, args.taus, args.budgets = 4, 3, "10", "6000"

TAUS = [float(x) for x in args.taus.split(",")]
BUDGETS = [int(x) for x in args.budgets.split(",")]
POLICIES = args.policies.split(",")
P_LO, P_HI = (int(x) for x in args.prompt.split(","))
T_LO, T_HI = (int(x) for x in args.tool_out.split(","))

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = os.path.join(args.out, f"exp2_{stamp}")
kv_dir = os.path.join(run_dir, "kv")
os.makedirs(kv_dir, exist_ok=True)


# ---------------- helpers ----------------
def sh(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        return 127, ""
    return r.returncode, (r.stdout + r.stderr).strip()


def purge():
    if args.no_purge:
        return
    if sh(["sudo", "-n", "purge"])[0] != 0:
        sys.exit(f"\n`sudo purge` failed. Partial results are in {run_dir}")


def thermal_pressure():
    if args.no_purge:
        return "skipped"
    _, out = sh(["sudo", "-n", "powermetrics", "-n", "1", "-i", "200", "--samplers", "thermal"])
    for line in out.splitlines():
        if "pressure level" in line.lower():
            return line.split(":")[-1].strip()
    return "unknown"


def keep_sudo_alive():
    while True:
        time.sleep(60)
        sh(["sudo", "-n", "true"])


def run(tokens, cache):
    """Prefill tokens (chunked); return the first new token. mx.eval forces the work to finish."""
    for i in range(0, tokens.size, args.chunk):
        logits = model(tokens[i:i + args.chunk][None], cache=cache)
    tok = mx.argmax(logits[:, -1, :], axis=-1)
    mx.eval(tok, [c.state for c in cache])
    return tok


def decode(first, cache, n):
    """Generate n tokens in total (first one already computed). Real decode steps."""
    out, tok = [int(first.item())], first
    for _ in range(n - 1):
        logits = model(tok.reshape(1, 1), cache=cache)
        tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(tok)
        out.append(int(tok.item()))
    mx.eval([c.state for c in cache])
    return out


def probe(reps=3):
    """Health check: time a fixed 1,056-token prefill from scratch (median of reps).
    Experiment 1 measured ~324 ms for this on a cool, plugged-in Mac."""
    toks = mx.array(list(range(100, 1156)))
    ts = []
    for _ in range(reps):
        c = make_prompt_cache(model)
        t0 = time.perf_counter()
        run(toks, c)
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def wait_until_healthy(baseline, label):
    """Gate before each config: rest until the probe is within tolerance of the
    baseline AND macOS reports Nominal thermal pressure. Returns minutes waited."""
    t0 = time.time()
    while True:
        pr = probe()
        lvl = thermal_pressure()
        cool = lvl in ("Nominal", "skipped", "unknown")
        if pr <= baseline * (1 + args.probe_tolerance) and cool:
            return (time.time() - t0) / 60, pr, lvl
        if time.time() - t0 > args.max_gate_min * 60:
            print(f"\n  gave up waiting after {args.max_gate_min} min (probe {pr:.0f} ms, {lvl}); "
                  f"running {label} anyway - it will likely be flagged.")
            return (time.time() - t0) / 60, pr, lvl
        for s_left in range(60, 0, -1):
            print(f"\r  cooling before {label}: probe {pr:.0f} ms (target <= "
                  f"{baseline * (1 + args.probe_tolerance):.0f}), thermal {lvl}, "
                  f"next check in {s_left:2d}s   ", end="", flush=True)
            time.sleep(1)


def swap_used():
    _, out = sh(["sysctl", "-n", "vm.swapusage"])
    return out


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ---------------- workload trace ----------------
def make_trace(tau):
    """Same trace for every policy/budget at this tau (paired comparison)."""
    rng = random.Random(f"{args.seed}-{tau}")
    trace, t = [], 0.0
    for sid in range(args.sessions):
        t += rng.expovariate(1.0 / args.arrival_gap)
        inputs = [[rng.randint(100, 30000) for _ in range(rng.randint(P_LO, P_HI))]]
        lats = []
        for _ in range(args.turns):
            lats.append(rng.expovariate(1.0 / tau))
            inputs.append([rng.randint(100, 30000) for _ in range(rng.randint(T_LO, T_HI))])
        trace.append({"sid": sid, "arrival": t, "inputs": inputs, "lats": lats})
    return trace


class Session:
    def __init__(self, spec):
        self.sid = spec["sid"]
        self.inputs = spec["inputs"]
        self.lats = spec["lats"]
        self.turn = 0
        self.tokens = []          # full context so far
        self.cache = None         # resident KV cache (MLX arrays) or None
        self.cache_len = 0        # tokens covered by the cache (resident or on SSD)
        self.on_ssd = False
        self.last_used = 0.0
        self.path = None


# ---------------- one configuration ----------------
def run_config(tau, budget, policy, writer):
    trace = make_trace(tau)
    sessions = [Session(s) for s in trace]
    heap = [(s["arrival"], s["sid"]) for s in trace]
    heapq.heapify(heap)
    server_free = 0.0
    rows = []
    stats = dict(bytes_written=0, bytes_read=0, saves=0, recomputed_tokens=0)

    while heap:
        ready, sid = heapq.heappop(heap)
        s = sessions[sid]
        start = max(ready, server_free)
        new = s.inputs[s.turn]
        s.tokens.extend(new)
        need = len(s.tokens) + args.reply

        # 1) make room: evict least-recently-used idle sessions
        save_s, n_evicted = 0.0, 0
        if policy != "inf":
            while True:
                others = [x for x in sessions if x is not s and x.cache is not None]
                if sum(len(x.tokens) for x in others) + need <= budget or not others:
                    break
                v = min(others, key=lambda x: x.last_used)
                if policy == "ssd":
                    v.path = os.path.join(kv_dir, f"s{v.sid}.safetensors")
                    t0 = time.perf_counter()
                    save_prompt_cache(v.path, v.cache)
                    fd = os.open(v.path, os.O_RDONLY)
                    os.fsync(fd)                     # make sure it really reached the SSD
                    os.close(fd)
                    save_s += time.perf_counter() - t0
                    stats["bytes_written"] += os.path.getsize(v.path)
                    stats["saves"] += 1
                    v.on_ssd = True
                else:
                    v.cache_len = 0
                v.cache = None
                n_evicted += 1

        # 2) get this session's KV cache: memory, SSD, or rebuild
        load_s = 0.0
        if s.turn == 0:
            source = "first"
            s.cache = make_prompt_cache(model)
        elif s.cache is not None:
            source = "memory"
        elif s.on_ssd:
            source = "ssd"
            purge()                                   # not timed: makes the read a true SSD read
            t0 = time.perf_counter()
            s.cache = load_prompt_cache(s.path)
            mx.eval([c.state for c in s.cache])
            load_s = time.perf_counter() - t0
            stats["bytes_read"] += os.path.getsize(s.path)
            os.remove(s.path)
            s.on_ssd = False
        else:
            source = "recompute"
            s.cache = make_prompt_cache(model)
            s.cache_len = 0
            stats["recomputed_tokens"] += len(s.tokens) - len(new)

        # 3) prefill the uncached part, then decode the reply
        to_process = mx.array(s.tokens[s.cache_len:])
        t0 = time.perf_counter()
        first = run(to_process, s.cache)
        prefill_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = decode(first, s.cache, args.reply)
        decode_s = time.perf_counter() - t0
        s.tokens.extend(out)
        s.cache_len = len(s.tokens) - 1               # last reply token not yet fed in

        service = save_s + load_s + prefill_s + decode_s
        wait = start - ready
        ttft = wait + save_s + load_s + prefill_s
        finish = start + service
        server_free = finish
        s.last_used = finish

        row = dict(tau=tau, budget=budget if policy != "inf" else "inf", policy=policy,
                   session=sid, turn=s.turn, source=source,
                   context_tokens=len(s.tokens) - len(out), processed_tokens=int(to_process.size),
                   ready_s=round(ready, 4), wait_ms=round(wait * 1000, 3),
                   save_ms=round(save_s * 1000, 3), load_ms=round(load_s * 1000, 3),
                   prefill_ms=round(prefill_s * 1000, 3), decode_ms=round(decode_s * 1000, 3),
                   ttft_ms=round(ttft * 1000, 3), evicted=n_evicted)
        writer.writerow(row)
        rows.append(row)

        s.turn += 1
        if s.turn < len(s.inputs):
            heapq.heappush(heap, (finish + s.lats[s.turn - 1], sid))
        else:                                         # session finished: free everything
            s.cache = None
            if s.on_ssd and s.path and os.path.exists(s.path):
                os.remove(s.path)
            s.on_ssd = False

        progress.tick(f"tau {tau:>4g}s  budget {row['budget']!s:>6}  {policy:<4}")
        time.sleep(args.cooldown * service)           # let the chip cool; virtual clock unaffected

    stats["makespan_s"] = server_free
    return rows, stats


class Progress:
    def __init__(self, total):
        self.total, self.done, self.t0 = total, 0, time.time()

    def tick(self, label):
        self.done += 1
        el = time.time() - self.t0
        eta = el / self.done * (self.total - self.done)
        bar = "#" * int(30 * self.done / self.total)
        print(f"\r[{bar:<30}] {self.done}/{self.total}  {label}  ETA {eta / 60:5.1f} min ",
              end="", flush=True)


# ---------------- main ----------------
if not args.no_purge and sh(["sudo", "-n", "true"])[0] != 0:
    sys.exit("Run `sudo -v` first (needed for purge and powermetrics), then rerun.")
_, batt = sh(["pmset", "-g", "batt"])
on_ac = "AC Power" in batt
if not on_ac:
    print("WARNING: running on battery. Plug in for consistent performance.\n")
if args.no_purge:
    print("WARNING: --no-purge: SSD loads may come from RAM. Do not report these numbers.\n")
threading.Thread(target=keep_sudo_alive, daemon=True).start()

configs = []
for tau in TAUS:
    for pol in POLICIES:
        for b in (BUDGETS if pol != "inf" else [math.inf]):
            configs.append((tau, b, pol))
random.Random(args.seed).shuffle(configs)               # spread slow drift across configs

env = {"date": datetime.now().isoformat(timespec="seconds"), "args": vars(args),
       "machine": sh(["sysctl", "-n", "hw.model"])[1],
       "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"])[1],
       "macos": platform.mac_ver()[0], "python": platform.python_version(),
       "mlx": getattr(mx, "__version__", "?"), "mlx_lm": getattr(mlx_lm, "__version__", "?"),
       "on_ac_power": on_ac, "config_order": [list(map(str, c)) for c in configs],
       "thermal": {}}

model, _ = load(args.model)
print("Warming up...")
for _ in range(2):
    c = make_prompt_cache(model)
    decode(run(mx.array(list(range(100, 2100))), c), c, 8)

per_session_requests = args.turns + 1
progress = Progress(len(configs) * args.sessions * per_session_requests)
fields = ["tau", "budget", "policy", "session", "turn", "source", "context_tokens",
          "processed_tokens", "ready_s", "wait_ms", "save_ms", "load_ms", "prefill_ms",
          "decode_ms", "ttft_ms", "evicted"]
fh = open(os.path.join(run_dir, "requests.csv"), "w", newline="")
writer = csv.DictWriter(fh, fieldnames=fields)
writer.writeheader()

results = {}
probes = {}
env["swap"] = {}
env["gate_minutes"] = {}
baseline = min(probe(), probe())
env["baseline_probe_ms"] = baseline
print(f"Baseline health check: {baseline:.1f} ms (Experiment 1 reference ~{args.ref_probe_ms:.0f})")
if baseline > args.ref_probe_ms * (1 + args.probe_tolerance):
    print("WARNING: the Mac is already slower than in Experiment 1. Let it cool / close apps first.")
for tau, budget, pol in configs:
    key = f"{tau}/{budget}/{pol}"
    waited, before, lvl = wait_until_healthy(baseline, key)
    env["gate_minutes"][key] = round(waited, 1)
    env["thermal"][key] = lvl
    env["swap"][key] = swap_used()
    rows, stats = run_config(tau, budget, pol, writer)
    after = probe()
    probes[(tau, budget, pol)] = (before, after)
    fh.flush()
    results[(tau, budget, pol)] = (rows, stats)
env["probes_ms"] = {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in probes.items()}
fh.close()
with open(os.path.join(run_dir, "env.json"), "w") as f:
    json.dump(env, f, indent=2, default=str)

# ---------------- summary ----------------
lines = [f"\n\nExperiment 2 - {args.sessions} sessions x {per_session_requests} requests, "
         f"reply {args.reply} tokens, arrival gap {args.arrival_gap}s, AC power={on_ac}",
         "Service times measured on this Mac; tool waits and queueing in virtual time.",
         "TTFT over all non-first requests (turns 1+). ms.\n",
         f"{'tau':>5} {'budget':>7} {'policy':<5} {'n':>4} {'TTFT p50':>9} {'p95':>9} {'mean':>9} "
         f"{'wait':>8} {'mem%':>5} {'ssd%':>5} {'rec%':>5} {'recomp tok':>10} {'GB wr':>6} "
         f"{'save/ev ms':>10} {'makespan s':>10}"]
for tau in TAUS:
    for budget in [math.inf] + BUDGETS:
        for pol in POLICIES:
            key = (tau, budget, pol)
            if key not in results:
                continue
            rows, st = results[key]
            later = [r for r in rows if r["turn"] > 0]
            tt = [r["ttft_ms"] for r in later]
            share = lambda src: 100 * sum(r["source"] == src for r in later) / len(later)
            save_per = (sum(r["save_ms"] for r in rows) / st["saves"]) if st["saves"] else 0
            lines.append(
                f"{tau:>5g} {('inf' if budget == math.inf else budget):>7} {pol:<5} {len(later):>4} "
                f"{pct(tt, .5):>9.1f} {pct(tt, .95):>9.1f} {statistics.mean(tt):>9.1f} "
                f"{statistics.mean(r['wait_ms'] for r in later):>8.1f} {share('memory'):>5.1f} "
                f"{share('ssd'):>5.1f} {share('recompute'):>5.1f} {st['recomputed_tokens']:>10,} "
                f"{st['bytes_written'] / 1e9:>6.2f} {save_per:>10.1f} {st['makespan_s']:>10.1f}")
    lines.append("")

lines.append("SSD vs drop (same trace, same budget): change in TTFT, negative = SSD better")
for tau in TAUS:
    for b in BUDGETS:
        if (tau, b, "drop") in results and (tau, b, "ssd") in results:
            d = [r["ttft_ms"] for r in results[(tau, b, "drop")][0] if r["turn"] > 0]
            s_ = [r["ttft_ms"] for r in results[(tau, b, "ssd")][0] if r["turn"] > 0]
            lines.append(f"  tau {tau:>4g}s budget {b:>6}: p50 {100 * (pct(s_, .5) / pct(d, .5) - 1):+6.1f}%   "
                         f"p95 {100 * (pct(s_, .95) / pct(d, .95) - 1):+6.1f}%   "
                         f"mean {100 * (statistics.mean(s_) / statistics.mean(d) - 1):+6.1f}%")
best = baseline
lines.append(f"\nHealth check (1,056-token prefill, ms; Experiment 1 reference ~{args.ref_probe_ms:.0f}): baseline {best:.1f}")
flagged = []
for (tau, budget, pol), (b, a) in probes.items():
    bad = max(b, a) > best * (1 + args.probe_tolerance)
    if bad:
        flagged.append((tau, budget, pol))
    lines.append(f"  tau {tau:>4g} budget {('inf' if budget == math.inf else budget)!s:>6} {pol:<4}: "
                 f"before {b:7.1f}  after {a:7.1f}  {'<-- MACHINE SLOWED: do not trust' if bad else 'ok'}")
if best > args.ref_probe_ms * (1 + args.probe_tolerance):
    lines.append(f"  !! Even the best probe ({best:.0f} ms) is slower than Experiment 1 (~{args.ref_probe_ms:.0f} ms): "
                 "the whole run was on a slowed machine (battery? other apps?).")
lines.append("  -> " + ("All configs ran on a healthy machine." if not flagged else
             f"{len(flagged)} config(s) flagged. Rerun them, e.g. with --taus/--budgets/--policies."))
lines.append("\nMinutes spent cooling before each config: " +
             "  ".join(f"{k}:{v}" for k, v in env["gate_minutes"].items()))
lines.append("\nThermal pressure per config: " +
             "  ".join(f"{k}:{v}" for k, v in env["thermal"].items()))
lines.append(f"\nResults folder: {run_dir}")
text = "\n".join(lines)
print(text)
with open(os.path.join(run_dir, "summary.txt"), "w") as f:
    f.write(text + "\n")

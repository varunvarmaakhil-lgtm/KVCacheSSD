"""
exp3_routing.py - Experiment 3: routing agent sessions across several replicas,
with and without an SSD tier for evicted KV caches.

This is the PCDS paper's question (which replica should each request go to?) with real,
measured model work instead of a simulator's cost model.

Setup
  * R replicas (default 3). Each has its own FIFO queue, its own KV memory cap (tokens),
    and its own SSD folder - as if each replica were a separate GPU with its own SSD.
  * A session's KV cache lives on ONE replica (in memory or on that replica's SSD).
    If the router sends the session's next turn to a different replica, the cache is
    not there: the context must be rebuilt (a "migration").
  * Tier: drop (evicted caches are discarded) or ssd (saved to the replica's SSD,
    loaded back on the next turn there).
  * Routers
      rr        - round robin, request by request
      least     - least loaded: the replica that becomes free first (queue-aware only)
      cache     - cache affinity: the replica holding the session's cache, else least loaded
      estimate  - estimated TTFT: for each replica, predicted queue wait + predicted work
                  (memory hit / SSD load / full rebuild), pick the smallest. Queue-aware AND
                  cache/eviction-aware, like the paper's eviction-aware router. It reads the
                  replicas' true cache state (an oracle), so it is an upper bound on what a
                  router with a shadow cache directory could do.

Method ("hardware-in-the-loop", as in Experiment 2)
  * All prefill, decode, SSD saves (fsync) and loads (after purge) are REAL and timed on
    this Mac, one at a time on its single GPU.
  * Queues, tool waits and arrivals run on a virtual clock; each replica's queue advances by
    the measured service times. This models R separate GPUs, which one Mac cannot run
    side by side without them competing for the same GPU.
  * Same workload trace for every router and tier at a given tool latency (paired).
  * Before every configuration the script waits until the Mac is cool (health probe within
    10% of the baseline and thermal pressure Nominal). Plug in the charger.

Usage
    sudo -v
    caffeinate -i python exp3_routing.py --quick     # ~3-5 min smoke test
    caffeinate -i python exp3_routing.py             # full run, ~2.5-3.5 h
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
p.add_argument("--replicas", type=int, default=3)
p.add_argument("--sessions", type=int, default=36)
p.add_argument("--turns", type=int, default=6)
p.add_argument("--prompt", default="1000,2000")
p.add_argument("--tool-out", default="200,800")
p.add_argument("--reply", type=int, default=32)
p.add_argument("--arrival-gap", type=float, default=3.33, help="mean seconds between new sessions")
p.add_argument("--taus", default="10,30")
p.add_argument("--budget", type=int, default=12000, help="KV cap per replica, tokens")
p.add_argument("--routers", default="rr,least,cache,estimate")
p.add_argument("--tiers", default="drop,ssd")
p.add_argument("--cooldown", type=float, default=1.5, help="real rest after each request, x its service time")
p.add_argument("--chunk", type=int, default=2048)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="results")
p.add_argument("--probe-tolerance", type=float, default=0.10)
p.add_argument("--max-gate-min", type=float, default=20.0)
p.add_argument("--quick", action="store_true")
p.add_argument("--kv-bytes", type=int, default=28672)
p.add_argument("--est-us-base", type=float, default=250.0)
p.add_argument("--est-us-ctx", type=float, default=0.06)
p.add_argument("--est-decode-ms", type=float, default=305.0)
p.add_argument("--ref-probe-ms", type=float, default=324.0)
p.add_argument("--no-purge", action="store_true", help="TESTING ONLY")
args = p.parse_args()
if args.quick:
    args.sessions, args.turns, args.taus, args.budget = 9, 3, "10", 6000

TAUS = [float(x) for x in args.taus.split(",")]
ROUTERS = args.routers.split(",")
TIERS = args.tiers.split(",")
P_LO, P_HI = (int(x) for x in args.prompt.split(","))
T_LO, T_HI = (int(x) for x in args.tool_out.split(","))
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir = os.path.join(args.out, f"exp3_{stamp}")
os.makedirs(run_dir, exist_ok=True)

# Router cost model (from Experiments 1 and 2 on this Mac). Used ONLY for routing
# decisions; every reported time is measured.
def est_prefill_ms(n_new, ctx):
    return n_new * (args.est_us_base + args.est_us_ctx * ctx) / 1000      # ~450 us/token at 3.4k context


def est_load_ms(tokens):
    return 20 + tokens * args.kv_bytes / 5e9 * 1000       # fixed cost + bytes / ~5 GB/s


EST_DECODE_MS = args.est_decode_ms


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
    for i in range(0, tokens.size, args.chunk):
        logits = model(tokens[i:i + args.chunk][None], cache=cache)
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
    mx.eval([c.state for c in cache])
    return out


def probe(reps=3):
    toks = mx.array(list(range(100, 1156)))
    ts = []
    for _ in range(reps):
        c = make_prompt_cache(model)
        t0 = time.perf_counter()
        run(toks, c)
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def wait_until_healthy(baseline, label):
    t0 = time.time()
    while True:
        pr, lvl = probe(), thermal_pressure()
        if pr <= baseline * (1 + args.probe_tolerance) and lvl in ("Nominal", "skipped", "unknown"):
            return (time.time() - t0) / 60, pr, lvl
        if time.time() - t0 > args.max_gate_min * 60:
            print(f"\n  gave up waiting ({pr:.0f} ms, {lvl}); running {label} anyway.")
            return (time.time() - t0) / 60, pr, lvl
        for s_left in range(60, 0, -1):
            print(f"\r  cooling before {label}: probe {pr:.0f} ms, thermal {lvl}, "
                  f"next check in {s_left:2d}s   ", end="", flush=True)
            time.sleep(1)


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


# ---------------- workload ----------------
def make_trace(tau):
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
        self.sid, self.inputs, self.lats = spec["sid"], spec["inputs"], spec["lats"]
        self.turn, self.tokens = 0, []
        self.cache, self.cache_len = None, 0
        self.where = None          # None | "mem" | "ssd"
        self.replica = None        # replica index holding the cache
        self.path = None
        self.last_used = 0.0


class Replica:
    def __init__(self, idx):
        self.idx, self.free_at = idx, 0.0
        self.kv_dir = os.path.join(run_dir, "kv", f"r{idx}")
        os.makedirs(self.kv_dir, exist_ok=True)
        self.requests, self.busy_s = 0, 0.0


def choose(router, s, ready, replicas, rr_state, sessions):
    # resident KV tokens per replica: tie-breaker so idle replicas share sessions evenly
    res = {r.idx: 0 for r in replicas}
    for x in sessions:
        if x.where == "mem" and x.replica is not None:
            res[x.replica] += len(x.tokens)
    if router == "rr":
        r = replicas[rr_state[0] % len(replicas)]
        rr_state[0] += 1
        return r
    least = min(replicas, key=lambda x: (max(x.free_at, ready), res[x.idx], x.idx))
    if router == "least":
        return least
    if router == "cache":
        return replicas[s.replica] if s.replica is not None else least
    # estimate: predicted wait + predicted work-to-first-token on each replica
    new = len(s.inputs[s.turn]) + (1 if s.turn > 0 else 0)
    ctx = len(s.tokens)
    best, best_t = None, None
    for r in replicas:
        wait = max(0.0, r.free_at - ready) * 1000
        if s.replica == r.idx and s.where == "mem":
            work = est_prefill_ms(new, ctx)
        elif s.replica == r.idx and s.where == "ssd":
            work = est_load_ms(s.cache_len) + est_prefill_ms(new, ctx)
        else:
            work = est_prefill_ms(ctx + new, (ctx + new) / 2)
        score = (round(wait + work, 3), res[r.idx], r.idx)
        if best is None or score < best_t:
            best, best_t = r, score
    return best


# ---------------- one configuration ----------------
def run_config(tau, router, tier, writer):
    trace = make_trace(tau)
    sessions = [Session(x) for x in trace]
    replicas = [Replica(i) for i in range(args.replicas)]
    heap = [(x["arrival"], x["sid"]) for x in trace]
    heapq.heapify(heap)
    rr_state = [0]
    rows = []
    st = dict(migrations=0, recomputed_tokens=0, bytes_written=0, saves=0)

    def free_cache(x):
        if x.where == "ssd" and x.path and os.path.exists(x.path):
            os.remove(x.path)
        x.cache, x.cache_len, x.where, x.replica, x.path = None, 0, None, None, None

    while heap:
        ready, sid = heapq.heappop(heap)
        s = sessions[sid]
        r = choose(router, s, ready, replicas, rr_state, sessions)
        start = max(ready, r.free_at)
        new = s.inputs[s.turn]
        migrated = s.turn > 0 and s.replica is not None and s.replica != r.idx
        if migrated:
            st["migrations"] += 1
            free_cache(s)                                   # its cache is on another replica
        s.tokens.extend(new)
        need = len(s.tokens) + args.reply

        # make room on this replica (LRU among its idle resident sessions)
        save_s = 0.0
        while True:
            others = [x for x in sessions if x is not s and x.where == "mem" and x.replica == r.idx]
            if sum(len(x.tokens) for x in others) + need <= args.budget or not others:
                break
            v = min(others, key=lambda x: x.last_used)
            if tier == "ssd":
                v.path = os.path.join(r.kv_dir, f"s{v.sid}.safetensors")
                t0 = time.perf_counter()
                save_prompt_cache(v.path, v.cache)
                fd = os.open(v.path, os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
                save_s += time.perf_counter() - t0
                st["bytes_written"] += os.path.getsize(v.path)
                st["saves"] += 1
                v.cache, v.where = None, "ssd"
            else:
                v.cache, v.cache_len, v.where, v.replica = None, 0, None, None

        load_s = 0.0
        if s.turn == 0:
            source = "first"
            s.cache, s.cache_len = make_prompt_cache(model), 0
        elif s.where == "mem" and s.replica == r.idx:
            source = "memory"
        elif s.where == "ssd" and s.replica == r.idx:
            source = "ssd"
            purge()
            t0 = time.perf_counter()
            s.cache = load_prompt_cache(s.path)
            mx.eval([c.state for c in s.cache])
            load_s = time.perf_counter() - t0
            os.remove(s.path)
            s.path = None
        else:
            source = "migrated" if migrated else "recompute"
            s.cache, s.cache_len = make_prompt_cache(model), 0
            st["recomputed_tokens"] += len(s.tokens) - len(new)

        to_process = mx.array(s.tokens[s.cache_len:])
        t0 = time.perf_counter()
        first = run(to_process, s.cache)
        prefill_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = decode(first, s.cache, args.reply)
        decode_s = time.perf_counter() - t0
        s.tokens.extend(out)
        s.cache_len = len(s.tokens) - 1
        s.where, s.replica = "mem", r.idx

        service = save_s + load_s + prefill_s + decode_s
        wait = start - ready
        ttft = wait + save_s + load_s + prefill_s
        finish = start + service
        r.free_at = finish
        r.requests += 1
        r.busy_s += service
        s.last_used = finish

        row = dict(tau=tau, router=router, tier=tier, session=sid, turn=s.turn, replica=r.idx,
                   source=source, context_tokens=len(s.tokens) - len(out),
                   processed_tokens=int(to_process.size), ready_s=round(ready, 4),
                   wait_ms=round(wait * 1000, 3), save_ms=round(save_s * 1000, 3),
                   load_ms=round(load_s * 1000, 3), prefill_ms=round(prefill_s * 1000, 3),
                   decode_ms=round(decode_s * 1000, 3), ttft_ms=round(ttft * 1000, 3))
        writer.writerow(row)
        rows.append(row)

        s.turn += 1
        if s.turn < len(s.inputs):
            heapq.heappush(heap, (finish + s.lats[s.turn - 1], sid))
        else:
            free_cache(s)
        progress.tick(f"tau {tau:>4g}s  {router:<8} {tier:<4}")
        time.sleep(args.cooldown * service)

    st["makespan_s"] = max(r.free_at for r in replicas)
    st["requests_per_replica"] = [r.requests for r in replicas]
    st["busy_s_per_replica"] = [round(r.busy_s, 1) for r in replicas]
    return rows, st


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
    print("WARNING: running on battery. Earlier runs on battery slowed by up to 9x. Plug in.\n")
threading.Thread(target=keep_sudo_alive, daemon=True).start()

configs = [(t, ro, ti) for t in TAUS for ro in ROUTERS for ti in TIERS]
random.Random(args.seed).shuffle(configs)
env = {"date": datetime.now().isoformat(timespec="seconds"), "args": vars(args),
       "machine": sh(["sysctl", "-n", "hw.model"])[1],
       "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"])[1],
       "macos": platform.mac_ver()[0], "python": platform.python_version(),
       "mlx": getattr(mx, "__version__", "?"), "mlx_lm": getattr(mlx_lm, "__version__", "?"),
       "on_ac_power": on_ac, "config_order": [list(map(str, c)) for c in configs],
       "thermal": {}, "gate_minutes": {}, "probes_ms": {}}

model, _ = load(args.model)
print("Warming up...")
for _ in range(2):
    c = make_prompt_cache(model)
    decode(run(mx.array(list(range(100, 2100))), c), c, 8)
baseline = min(probe(), probe())
env["baseline_probe_ms"] = baseline
print(f"Baseline health check: {baseline:.1f} ms (Experiment 1 reference ~{args.ref_probe_ms:.0f})")

progress = Progress(len(configs) * args.sessions * (args.turns + 1))
fields = ["tau", "router", "tier", "session", "turn", "replica", "source", "context_tokens",
          "processed_tokens", "ready_s", "wait_ms", "save_ms", "load_ms", "prefill_ms",
          "decode_ms", "ttft_ms"]
fh = open(os.path.join(run_dir, "requests.csv"), "w", newline="")
writer = csv.DictWriter(fh, fieldnames=fields)
writer.writeheader()

results = {}
for tau, router, tier in configs:
    key = f"{tau}/{router}/{tier}"
    waited, before, lvl = wait_until_healthy(baseline, key)
    env["gate_minutes"][key], env["thermal"][key] = round(waited, 1), lvl
    rows, st = run_config(tau, router, tier, writer)
    after = probe()
    env["probes_ms"][key] = (round(before, 1), round(after, 1))
    fh.flush()
    results[(tau, router, tier)] = (rows, st, before, after)
fh.close()
with open(os.path.join(run_dir, "env.json"), "w") as f:
    json.dump(env, f, indent=2, default=str)

# ---------------- summary ----------------
L = [f"\n\nExperiment 3 - {args.replicas} replicas, KV cap {args.budget} tokens each, "
     f"{args.sessions} sessions x {args.turns + 1} requests, arrival gap {args.arrival_gap}s, "
     f"AC power={on_ac}",
     "Service times measured on this Mac; queues, tool waits and arrivals in virtual time.",
     "TTFT over non-first requests, ms.\n",
     f"{'tau':>4} {'router':<8} {'tier':<4} {'p50':>8} {'p95':>8} {'mean':>8} {'wait':>7} "
     f"{'mem%':>5} {'ssd%':>5} {'rebuild%':>8} {'migr':>5} {'recomp tok':>10} {'req/replica':>14} "
     f"{'health':>7}"]
flag_any = False
for tau in TAUS:
    for router in ROUTERS:
        for tier in TIERS:
            key = (tau, router, tier)
            if key not in results:
                continue
            rows, st, b, a = results[key]
            later = [r for r in rows if r["turn"] > 0]
            tt = [r["ttft_ms"] for r in later]
            sh_ = lambda *src: 100 * sum(r["source"] in src for r in later) / len(later)
            bad = max(b, a) > baseline * (1 + args.probe_tolerance)
            flag_any |= bad
            L.append(f"{tau:>4g} {router:<8} {tier:<4} {pct(tt, .5):>8.1f} {pct(tt, .95):>8.1f} "
                     f"{statistics.mean(tt):>8.1f} {statistics.mean(r['wait_ms'] for r in later):>7.1f} "
                     f"{sh_('memory'):>5.1f} {sh_('ssd'):>5.1f} {sh_('recompute', 'migrated'):>8.1f} "
                     f"{st['migrations']:>5} {st['recomputed_tokens']:>10,} "
                     f"{'/'.join(map(str, st['requests_per_replica'])):>14} "
                     f"{'SLOWED' if bad else 'ok':>7}")
    L.append("")

L.append("Best router per tier (by p95), and the SSD effect per router (p95 change, negative = SSD better):")
for tau in TAUS:
    for tier in TIERS:
        cand = [(pct([r["ttft_ms"] for r in results[(tau, ro, tier)][0] if r["turn"] > 0], .95), ro)
                for ro in ROUTERS if (tau, ro, tier) in results]
        if cand:
            v, ro = min(cand)
            L.append(f"  tau {tau:>4g}s  tier {tier:<4}: best router = {ro} (p95 {v:.0f} ms)")
    for ro in ROUTERS:
        if (tau, ro, "drop") in results and (tau, ro, "ssd") in results:
            d = pct([r["ttft_ms"] for r in results[(tau, ro, "drop")][0] if r["turn"] > 0], .95)
            s_ = pct([r["ttft_ms"] for r in results[(tau, ro, "ssd")][0] if r["turn"] > 0], .95)
            L.append(f"  tau {tau:>4g}s  {ro:<8}: SSD changes p95 by {100 * (s_ / d - 1):+6.1f}%")
L.append(f"\nHealth check baseline {baseline:.1f} ms. " +
         ("All configs healthy." if not flag_any else "Some configs SLOWED (see table): rerun them."))
L.append("Cooling minutes before each config: " +
         "  ".join(f"{k}:{v}" for k, v in env["gate_minutes"].items()))
L.append(f"\nResults folder: {run_dir}")
text = "\n".join(L)
print(text)
with open(os.path.join(run_dir, "summary.txt"), "w") as f:
    f.write(text + "\n")

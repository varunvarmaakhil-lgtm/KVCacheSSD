"""
analyze_exp2.py - break Experiment 2 results down, with paired statistics.

Usage:  python analyze_exp2.py results/exp2_20261222_031509
Prints tables and saves charts (PNG) into that folder.

What it answers
  1. Where does time to first token (TTFT) go: waiting in the queue vs real work?
  2. Is a memory hit equally fast in every config (per-token prefill cost, decode cost)?
  3. Paired comparisons: every (session, turn) appears in every config with the same tau,
     so we compare the SAME request across policies, with 95% bootstrap confidence intervals.
"""
import csv
import math
import os
import random
import statistics
import sys
from collections import defaultdict

folder = sys.argv[1] if len(sys.argv) > 1 else sorted(
    d for d in (os.path.join("results", x) for x in os.listdir("results")) if "exp2_" in d)[-1]
rows = list(csv.DictReader(open(os.path.join(folder, "requests.csv"))))
for r in rows:
    for k in ("wait_ms", "save_ms", "load_ms", "prefill_ms", "decode_ms", "ttft_ms"):
        r[k] = float(r[k])
    r["turn"] = int(r["turn"])
    r["processed_tokens"] = int(r["processed_tokens"])
    r["context_tokens"] = int(r["context_tokens"])
later = [r for r in rows if r["turn"] > 0]


def cfg(r):
    return (float(r["tau"]), r["budget"], r["policy"])


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def boot_ci(xs, fn, n=2000, seed=0):
    rng = random.Random(seed)
    stats = sorted(fn([rng.choice(xs) for _ in xs]) for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n)]


order = {"inf": 0, "drop": 1, "ssd": 2}
configs = sorted({cfg(r) for r in later},
                 key=lambda c: (c[0], 0 if c[1] == "inf" else int(c[1]), order[c[2]]))
by = defaultdict(list)
for r in later:
    by[cfg(r)].append(r)

out = []
say = out.append
say(f"Folder: {folder}   ({len(later)} non-first requests)\n")

say("1) Where TTFT goes (medians, ms). work = save + load + prefill of the new tokens")
say(f"{'tau':>4} {'budget':>6} {'pol':<4} {'TTFT':>8} {'wait':>8} {'work':>8} "
    f"{'decode':>8} {'busy/req':>9} {'wait share':>10}")
for c in configs:
    rs = by[c]
    work = [r["save_ms"] + r["load_ms"] + r["prefill_ms"] for r in rs]
    busy = [w + r["decode_ms"] for w, r in zip(work, rs)]
    share = sum(r["wait_ms"] for r in rs) / max(1e-9, sum(r["ttft_ms"] for r in rs))
    say(f"{c[0]:>4g} {c[1]:>6} {c[2]:<4} {statistics.median([r['ttft_ms'] for r in rs]):>8.1f} "
        f"{statistics.median([r['wait_ms'] for r in rs]):>8.1f} {statistics.median(work):>8.1f} "
        f"{statistics.median([r['decode_ms'] for r in rs]):>8.1f} {statistics.mean(busy):>9.1f} "
        f"{100 * share:>9.1f}%")

say("\n2) Cost of a memory hit in each config (memory-source requests only)")
say(f"{'tau':>4} {'budget':>6} {'pol':<4} {'n':>4} {'prefill us/new token':>21} "
    f"{'decode ms (32 tok)':>19} {'median context':>15}")
for c in configs:
    rs = [r for r in by[c] if r["source"] == "memory" and r["processed_tokens"] > 0]
    if not rs:
        continue
    per_tok = [1000 * r["prefill_ms"] / r["processed_tokens"] for r in rs]
    say(f"{c[0]:>4g} {c[1]:>6} {c[2]:<4} {len(rs):>4} {statistics.median(per_tok):>21.1f} "
        f"{statistics.median([r['decode_ms'] for r in rs]):>19.1f} "
        f"{statistics.median([r['context_tokens'] for r in rs]):>15.0f}")

say("\n   SSD-loaded requests: load time and prefill cost of the new tokens")
for c in configs:
    rs = [r for r in by[c] if r["source"] == "ssd"]
    if rs:
        say(f"{c[0]:>4g} {c[1]:>6} {c[2]:<4} n={len(rs):>3}  load median "
            f"{statistics.median([r['load_ms'] for r in rs]):6.1f} ms  prefill "
            f"{statistics.median([1000 * r['prefill_ms'] / max(1, r['processed_tokens']) for r in rs]):6.1f} us/token")

say("\n3) Paired comparisons (same session & turn), difference A - B in TTFT, ms")
say("   median diff and mean diff, each with 95% bootstrap CI. Negative = A faster.")
key = lambda r: (r["session"], r["turn"])
taus = sorted({c[0] for c in configs})
budgets = sorted({c[1] for c in configs if c[1] != "inf"}, key=int)
pairs = []
for t in taus:
    for b in budgets:
        pairs.append(((t, b, "ssd"), (t, b, "drop")))
    for b in budgets:
        pairs.append(((t, b, "ssd"), (t, "inf", "inf")))
for a, b_ in pairs:
    if a not in by or b_ not in by:
        continue
    A = {key(r): r["ttft_ms"] for r in by[a]}
    B = {key(r): r["ttft_ms"] for r in by[b_]}
    d = [A[k] - B[k] for k in A if k in B]
    lo1, hi1 = boot_ci(d, statistics.median)
    lo2, hi2 = boot_ci(d, statistics.mean)
    say(f"  tau {a[0]:>4g}  {a[1]:>5} {a[2]:<4} vs {b_[1]:>5} {b_[2]:<4}: "
        f"median {statistics.median(d):+8.1f} [{lo1:+8.1f}, {hi1:+8.1f}]   "
        f"mean {statistics.mean(d):+8.1f} [{lo2:+8.1f}, {hi2:+8.1f}]   n={len(d)}")

text = "\n".join(out)
print(text)
with open(os.path.join(folder, "analysis.txt"), "w") as f:
    f.write(text + "\n")

# ---------- charts ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("\n(matplotlib not installed - run `pip install matplotlib` for charts)")
    sys.exit(0)

colors = {"inf": "#7a7a7a", "drop": "#d1495b", "ssd": "#2e86ab"}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
for ax, q, name in ((axes[0], .5, "median (p50)"), (axes[1], .95, "tail (p95)")):
    labels, vals, cols = [], [], []
    for c in configs:
        labels.append(f"τ={c[0]:g}s\n{'∞' if c[1] == 'inf' else str(int(c[1]) // 1000) + 'k'} {c[2]}")
        vals.append(pct([r["ttft_ms"] for r in by[c]], q))
        cols.append(colors[c[2]])
    ax.bar(range(len(vals)), vals, color=cols)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=6.5, rotation=90)
    ax.set_ylabel("TTFT (ms)")
    ax.set_title(f"TTFT {name}")
    ax.grid(axis="y", alpha=.3)
fig.suptitle("Experiment 2: agent sessions under a KV memory cap (Qwen2.5-1.5B-4bit, M5 MacBook Air)")
fig.tight_layout()
fig.savefig(os.path.join(folder, "ttft_bars.png"), dpi=160)

fig, axes = plt.subplots(1, len(taus), figsize=(4 * len(taus), 3.6), sharey=True)
axes = axes if len(taus) > 1 else [axes]
for ax, t in zip(axes, taus):
    b = budgets[0]
    for c in [(t, "inf", "inf"), (t, b, "drop"), (t, b, "ssd")]:
        if c in by:
            xs = sorted(r["ttft_ms"] for r in by[c])
            ax.plot(xs, [(i + 1) / len(xs) for i in range(len(xs))],
                    label=f"{c[2]}" + ("" if c[2] == "inf" else f" ({int(b) // 1000}k)"),
                    color=colors[c[2]])
    ax.set_xscale("log")
    ax.set_xlabel("TTFT (ms, log)")
    ax.set_title(f"mean tool latency τ = {t:g} s")
    ax.grid(alpha=.3)
axes[0].set_ylabel("fraction of requests")
axes[0].legend()
fig.tight_layout()
fig.savefig(os.path.join(folder, "ttft_cdf.png"), dpi=160)
print(f"\nCharts saved: {folder}/ttft_bars.png, {folder}/ttft_cdf.png")

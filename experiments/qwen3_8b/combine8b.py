import csv, sys, math, statistics
def pct(xs, q):
    xs = sorted(xs); k = (len(xs) - 1) * q; lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
rows = []
for d in sys.argv[1:]:
    with open(d.rstrip("/") + "/requests.csv") as f:
        for r in csv.DictReader(f):
            r["src_dir"] = d; rows.append(r)
by_dir = {}
for r in rows:
    if int(r["turn"]) > 0:
        by_dir.setdefault((float(r["tau"]), r["policy"]), {}).setdefault(r["src_dir"], []).append(r)
groups = {}
for k, dd in by_dir.items():
    groups[k] = dd[[d for d in sys.argv[1:] if d in dd][-1]]
print("tau  policy    n   p50_ms    p95_ms   mean_ms  wait_ms  mem%  ssd%  rec%  from")
res = {}
for (tau, pol) in sorted(groups):
    g = groups[(tau, pol)]; tt = [float(r["ttft_ms"]) for r in g]
    sh = lambda s: 100 * sum(r["source"] == s for r in g) / len(g)
    res[(tau, pol)] = (pct(tt, .5), pct(tt, .95), statistics.mean(tt), len(g))
    print(f"{tau:>4g}  {pol:<6} {len(g):>4} {pct(tt,.5):>8.1f} {pct(tt,.95):>9.1f} {statistics.mean(tt):>9.1f} "
          f"{statistics.mean(float(r['wait_ms']) for r in g):>8.1f} {sh('memory'):>5.1f} {sh('ssd'):>5.1f} "
          f"{sh('recompute'):>5.1f}  {g[0]['src_dir'].rstrip('/').split('/')[-1]}")
print("\nSSD vs drop (negative = SSD better); complete only if n = 144 for both:")
for tau in sorted({k[0] for k in res}):
    if (tau, "drop") in res and (tau, "ssd") in res:
        d, s = res[(tau, "drop")], res[(tau, "ssd")]
        ch = lambda i: 100 * (s[i] - d[i]) / d[i]
        print(f"  tau {tau:>3g}s: p50 {ch(0):+.1f}%  p95 {ch(1):+.1f}%  mean {ch(2):+.1f}%   (n drop {d[3]}, ssd {s[3]})")

# Logic tests with a stand-in model

`stub/` replaces `mlx` and `mlx_lm` with a tiny fake: the "model" just counts tokens and sleeps briefly, and "KV caches" are small files. It lets you check the experiments' bookkeeping on any machine, without a Mac or a GPU:

- eviction order and the memory cap
- that a drop-tier run never loads from the SSD
- routing decisions and migrations between replicas
- that saved cache files are cleaned up
- that every request is logged and summarised

Run from the repository root. `--no-purge` skips the macOS-only `purge`, and the cool-down is turned off:

```bash
PYTHONPATH=tests/stub python experiments/exp2_single_replica/exp2_cool.py --no-purge --cooldown 0 --quick --out /tmp/stubtest
PYTHONPATH=tests/stub python experiments/exp3_routing/exp3_routing.py --no-purge --cooldown 0 --quick --out /tmp/stubtest
PYTHONPATH=tests/stub python experiments/exp2_single_replica/analyze_exp2.py /tmp/stubtest/exp2_<timestamp>
```

The timings these runs print are meaningless. Only the counts and the logic are being checked.

The stub's KV cache `state` has three items, matching mlx-lm 0.32.2 on the Mac, so the cache-copy code in Experiment 2b is exercised the same way.

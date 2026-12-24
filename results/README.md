# Results

Runs write their output here. The reported runs were:

| Experiment | Run |
|---|---|
| 1. Calibration | `trials_20261221_224731.csv` (plus `env_` and `summary_` files) |
| 2. One replica | `exp2_20261222_031509/` |
| 2b. Anomaly | `exp2b/` |
| 3. Three replicas | `exp3_20261223_110050/`, plus the healthy rerun of one configuration in `exp3_20261223_204404/` |

To add them, copy those files and folders from `~/kvssd/results/` on the Mac. Saved KV cache files (`*.safetensors`, `kv/`, `kv_files/`) are ignored by git because they are large and are recreated by every run.

# Table IX. Calibration-set size

ResNet-18 W2A2, 1,024, 512, 256 and 128 samples. All GPU runs in this group use ImageNet-1K. See the [table9_commands.csv](table9_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 4 rows (4 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table9.samples1024 --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/11_Table_IX/final/measurements.csv) for comparison. Read Top-1, time and peak memory in the independent data-sweep protocol. Use Table II separately for profiler timing.

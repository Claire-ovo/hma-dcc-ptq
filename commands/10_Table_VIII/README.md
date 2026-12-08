# Table VIII. Cross-architecture calibration resources

Five W2A2 architectures beyond ResNet-18. All GPU runs in this group use ImageNet-1K. See the [table8_commands.csv](table8_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 24 rows (24 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table8.mnasnet --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/10_Table_VIII/final/measurements.csv) for comparison. Use each architecture’s resource records and the corresponding Table I seed statistics for cross-architecture accuracy comparisons.

# Table III. Guiding metric and calibration cost

ResNet-18 W2A2, curvature, perturbation and HMA. All GPU runs in this group use ImageNet-1K. See the [table3_commands.csv](table3_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 3 rows (3 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table3.curvature --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/04_Table_III/final/measurements.csv) for comparison. Compare post-routing calibration metrics for the three guiding metrics.

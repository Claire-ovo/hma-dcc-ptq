# Table II. Calibration cost and Top-1

ResNet-18 W2A2, six methods. All GPU runs in this group use ImageNet-1K. See the [table2_commands.csv](table2_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 6 rows (2 configured-run, 4 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table2.adaquant --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/03_Table_II/final/measurements.csv) for comparison. For HMA-DCC, the phase-2 time and FLOPs are separate from diagnostic cost. Use phase-specific resource columns for comparisons.

For AdaQuant, the historical archive points to a cloud validation manifest. The configured replay uses the group manifest, with matching dataset bytes required. Treat that row as a configured rerun.

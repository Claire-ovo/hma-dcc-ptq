# Table VI. Matched-budget routing and objective controls

ResNet-18 W2A2, four matched-budget controls. All GPU runs in this group use ImageNet-1K. See the [table6_commands.csv](table6_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 4 rows (4 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table6.hma --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/07_Table_VI/final/measurements.csv) for comparison. Use the common-budget run profiles. The Uniform routing here is a separate protocol from the Table IV guiding-metric ablation.

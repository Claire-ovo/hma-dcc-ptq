# Table VII. Classification-head protection

ResNet-18 W2A2, three head and InfoNCE variants. All GPU runs in this group use ImageNet-1K. See the [table7_commands.csv](table7_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 3 rows (3 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table7.head-off --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/08_Table_VII/final/measurements.csv) for comparison. Head-on skips iterative reconstruction of the classifier while retaining its quantized forward pass.

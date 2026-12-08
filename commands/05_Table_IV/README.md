# Table IV. Guiding-metric accuracy ablation

Four architectures, W2A2, HMA and controls. All GPU runs in this group use ImageNet-1K. See the [table4_commands.csv](table4_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 25 rows (4 configured-run, 21 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table4.hma.mnasnet --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/05_Table_IV/final/one_shot_controls.csv) for comparison. Keep the original metric-ablation Uniform row distinct from Table VI and from one-shot controls. The original ResNet-18 22.16% result has no confirmed replay; a configured control is not evidence of recovery.

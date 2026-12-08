# Figure 2. Hybrid-metric diagnostics and routing

ResNet-18, ResNet-50, MobileNetV2, MNASNet. All GPU runs in this group use ImageNet-1K. See the [figure2_commands.csv](figure2_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 4 rows (4 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment figure2.mnasnet --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/02_Fig_2/intermediate/) for comparison. Read the per-block export and probe data. The redraw uses recorded rerun diagnostics and does not establish point-for-point identity with the paper figure.

Redraw with the bundled input data.

```bash
python code/run_table.py --plot figure2
```

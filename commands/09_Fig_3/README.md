# Figure 3. Threshold sweep

ResNet-18 W2A2, six thresholds. All GPU runs in this group use ImageNet-1K. See the [figure3_commands.csv](figure3_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 1 rows (1 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment figure3.sweep --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/09_Fig_3/final/historical_threshold_sweep.csv) for comparison. The GPU command evaluates the thresholds in their archived order within one process. The historical sweep CSV preserves the paper-era coordinates. The default redraw uses the recorded rerun sweep, whose coordinates were not verified to match the historical plot.

Redraw with the bundled input data.

```bash
python code/run_table.py --plot figure3
```

To plot the archived historical accuracy and time coordinates directly, run:

```bash
python figures/figure_generation_scripts/gen_fig3_threshold.py \
  --historical-sweep results/09_Fig_3/final/historical_threshold_sweep.csv \
  --output outputs/figure3-historical
```

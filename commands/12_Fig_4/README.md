# Figure 4. FP32 and W2A2 GAP-feature t-SNE

ResNet-18, ten ImageNet classes. All GPU runs in this group use ImageNet-1K. See the [figure4_commands.csv](figure4_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 1 rows (1 recorded-command) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment figure4.features --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/12_Fig_4/final/tsne_coordinates.npz) for comparison. The GPU command extracts the paired GAP features and then projects them. The redraw starts from the archived feature tensors. The saved coordinate file provides a reference projection.

Redraw with the bundled input data.

```bash
python code/run_table.py --plot figure4
```

To draw the archived coordinates directly, run:

```bash
python figures/figure_generation_scripts/gen_fig4_gap_tsne.py redraw \
  --coordinates results/12_Fig_4/final/tsne_coordinates.npz \
  --output outputs/figure4-archived
```

Recomputing t-SNE from features can yield different coordinates across platforms. Use the archived coordinates for the archived projection.

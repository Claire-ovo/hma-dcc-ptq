# Table I. ImageNet Top-1 across four W/A settings

Six architectures, FP32 and PTQ methods. All GPU runs in this group use ImageNet-1K. See the [table1_commands.csv](table1_commands.csv) matrix for the per-setting commands and seeds. This matrix contains 491 rows (161 configured-run, 133 recorded-command, 197 recorded-parameters) from the December 9, 2026 archive.

Run from the repository root with the [reproduction prerequisites](../../docs/reproduction.md). Preview the first applicable profile.

```bash
python code/run_table.py --experiment table1.hma.mnasnet.w2a2 --seed 1005 --dry-run
```

Use the command from the matrix without `--dry-run` to launch it. The [run profiles](../../reproduction/configs/run_profiles.json) contain the exact bit widths, sample counts, flags and runtime selected by each run ID. Use `--record` with that ID if the desired run is not the default. See the [archive data](../../results/01_Table_I/final/rerun_seed_statistics.csv) for comparison. Use the per-seed statistics and completeness flags. Each experiment ID encodes the method, architecture and bit width. ACIQ-Mix and LAPQ require external inputs described in the third-party guide. Dashes in the table denote unavailable cells.

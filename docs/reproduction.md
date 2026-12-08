# Reproducing the experiments

Run commands from the repository root. Start with the [experiment index](experiment_index.md) and the per-item CSVs. The columns identify the experiment, architecture, seed, command provenance, run identifier, reference accuracy where available, and the parameter source. A blank reference result means the command row has no archived reference accuracy.

| Command type | Source |
| --- | --- |
| `recorded-command` | An archived command and its source revision, with paths set for the current checkout |
| `recorded-parameters` | Archived parameters applied to the corresponding packaged implementation |
| `configured-run` | A launch command defined by an experiment configuration |

`reproduction/configs/run_profiles.json` maps `experiment:seed` to the default run. It specifies each run's implementation, flags, sample manifest and recorded runtime profile where available. Historical source revisions are retained for replay. The public copies replace machine-local paths with portable paths. For a non-default run choose its exact identifier with `--record`. Use `--dry-run` to inspect all child commands before GPU execution.

## Dataset identity

Use the same ImageNet-1K splits for all runs, with 50,000 validation images. The archived group dataset is the identity reference. The launcher passes the recorded calibration sample lists and validation manifest to the entries that use them. If a run requires different file bytes, put the matching files in a separate tree using the same relative `train/` or `val/` paths, then set `IMAGENET_OVERRIDES`. The repository includes sample and validation manifests. Obtain the dataset and any necessary overlay files separately.

## Reading results

A new run writes under `outputs/<experiment>/seed<seed>_<timestamp>/`. Use the child paths printed by the runner to find `summary.json`, profiler traces or figure exports. On the HMA-DCC path, read `quantized_top1` for W/A accuracy. The published measurement CSVs retain the archived numeric fields and run IDs. Table I's `rerun_seed_statistics.csv` reports one Top-1 percentage per recorded seed, its arithmetic mean and the sample standard deviation using denominator `n - 1`. Use its completeness field when comparing rows. The table and figure guides describe protocol-specific exceptions.

Archive profiles retain their recorded hyperparameters. The public HMA-DCC entry seeds Python, NumPy and PyTorch (including CUDA), enables deterministic cuDNN and disables benchmark mode. The per-run profiles record relevant seed flags and environment settings for other entries. Calibration time and memory depend on the GPU, software versions and concurrent load.

## Recreating figures

Figures 2 and 3 use archived diagnostics and sweep data, respectively. Figure 4 can project the archived feature pairs or extract fresh ones after GPU calibration, then project them. The recorded t-SNE projection uses seed 42 and perplexity 30. The [experiment index](experiment_index.md) links each input and explains the correspondence to the paper.

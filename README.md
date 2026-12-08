# HMA-DCC

Code for *Not All Blocks Are Equal: Hybrid Metric-Guided Dynamic Calibration for Low-Bit PTQ*. HMA-DCC uses a Hessian-derived curvature score and an output-perturbation score to route blocks to numerical reconstruction or contrastive calibration.

## Set up the environment

Use Python 3.10 and a CUDA-capable Linux host for calibration and evaluation. This setup selects the archived CUDA 12.1 runtime.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproduction/environment/requirements-runtime.txt
```

See the [environment guide](docs/environment.md) for the CUDA 12.4 and AdaRound environments, recorded software versions, and full package inventories.

## Prepare ImageNet and weights

Get [ILSVRC 2012](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) and organize both splits into WordNet class directories.

```text
imagenet/
  train/<wnid>/*.JPEG
  val/<wnid>/*.JPEG
```

Set `IMAGENET_ROOT` to that directory. The run profiles identify the training samples used for calibration and verify the validation split against its archived identities. The usual calibration size is 1,024 images. Some cloud runs used an overlay for files whose bytes differed from the group copy. For those runs supply the matching files through `--data-overrides` or `IMAGENET_OVERRIDES`. See [dataset identity](docs/reproduction.md).

Place the six FP32 checkpoints in `reproduction/weights/` or pass `--weights-dir`. The [weight guide](docs/weights.md) lists upstream download candidates and the archived SHA-256 digests.

## Run an experiment

Preview the archived Table I ResNet-18 W2A2 profile for seed 1005.

```bash
export IMAGENET_ROOT=/path/to/imagenet
python code/run_table.py --experiment table1.hma.resnet18.w2a2 --seed 1005 --dry-run
```

Run the same command without `--dry-run` to calibrate and evaluate. Use `--list` to show experiment and seed keys. Use `--record RUN_ID` to choose a specific execution profile and `--device cuda:0` to select the GPU. `--output-dir` takes a new directory. By default the runner writes under `outputs/`; inspect `stdout.log` and the results produced by each child step. See the [reproduction guide](docs/reproduction.md) for result extraction and statistical conventions.

## Paper experiments

The [experiment index](docs/experiment_index.md) links every experimental table and figure to its command matrix and data. [Table I seed statistics](results/01_Table_I/final/rerun_seed_statistics.csv) include the individual results, means, sample standard deviations and completeness flags. Each run profile fixes the applicable seed, bit widths, calibration sample count and method-specific parameters. Configured-only runs are identified in the command matrices.

Redraw Figures 2–4 from the released plotting inputs without ImageNet or calibration.

```bash
python code/run_table.py --plot figure2
python code/run_table.py --plot figure3
python code/run_table.py --plot figure4
```

The index explains where a redraw uses rerun data. Figure 1 is the method diagram.

## Repository layout

| Path | Purpose |
| --- | --- |
| `code/` | Archived HMA-DCC and baseline entry points and dependencies |
| `reproduction/` | Run profiles, sample identities, software versions, source revisions and checkpoint verification |
| `commands/` | Per-figure and per-table command matrices |
| `results/` | Selected measured values and plotting inputs |
| `figures/figure_generation_scripts/` | Plotting entry points |
| `main_hmadcc.py`, `quant/`, `models/`, `experiments/`, `scripts/` | Earlier public entry points retained for existing users |

## Citation

```bibtex
@unpublished{huang2026hmadcc,
  title  = {Not All Blocks Are Equal: Hybrid Metric-Guided Dynamic Calibration for Low-Bit PTQ},
  author = {Huang, Xinyi and Qu, Zhihao and Jia, Ninghui and Ye, Baoliu},
  year   = {2026}
}
```

## License

HMA-DCC is distributed under the [Apache License 2.0](LICENSE). See [third-party code](docs/third_party.md) for the bundled baseline notices and external inputs.

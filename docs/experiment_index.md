# Experiment index

The 12 items below cover Tables I–IX and Figures 2–4 in paper order. Figure 1 describes the method.
Command rows come from the December 9, 2026 ISPA experiment archive. Their run IDs identify the source records. The public copy omits internal log locations.

| Paper item | Experiment and models | Seeds | Command rows | Results |
| --- | --- | --- | ---: | --- |
| [Table I](../commands/01_Table_I/README.md) | ImageNet Top-1 across four W/A settings. Six architectures, FP32 and PTQ methods | 1005, 1029, 2023, 3048, 4096 | 491 | [Archive data](../results/01_Table_I/final/rerun_seed_statistics.csv) |
| [Figure 2](../commands/02_Fig_2/README.md) | Hybrid-metric diagnostics and routing. ResNet-18, ResNet-50, MobileNetV2, MNASNet | 1005 | 4 | [Archive data](../results/02_Fig_2/intermediate/) |
| [Table II](../commands/03_Table_II/README.md) | Calibration cost and Top-1. ResNet-18 W2A2, six methods | 1005 | 6 | [Archive data](../results/03_Table_II/final/measurements.csv) |
| [Table III](../commands/04_Table_III/README.md) | Guiding metric and calibration cost. ResNet-18 W2A2, curvature, perturbation and HMA | 1005 | 3 | [Archive data](../results/04_Table_III/final/measurements.csv) |
| [Table IV](../commands/05_Table_IV/README.md) | Guiding-metric accuracy ablation. Four architectures, W2A2, HMA and controls | 1005, 1029, 2023, 3048 | 25 | [Archive data](../results/05_Table_IV/final/one_shot_controls.csv) |
| [Table V](../commands/06_Table_V/README.md) | Fixed and dynamic allocation. ResNet-18 W2A2, fixed 20k, fixed 10k, HMA 20k/5k | 1005 | 3 | [Archive data](../results/06_Table_V/final/measurements.csv) |
| [Table VI](../commands/07_Table_VI/README.md) | Matched-budget routing and objective controls. ResNet-18 W2A2, four matched-budget controls | 1005 | 4 | [Archive data](../results/07_Table_VI/final/measurements.csv) |
| [Table VII](../commands/08_Table_VII/README.md) | Classification-head protection. ResNet-18 W2A2, three head and InfoNCE variants | 1005 | 3 | [Archive data](../results/08_Table_VII/final/measurements.csv) |
| [Figure 3](../commands/09_Fig_3/README.md) | Threshold sweep. ResNet-18 W2A2, six thresholds | 1005 | 1 | [Archive data](../results/09_Fig_3/final/historical_threshold_sweep.csv) |
| [Table VIII](../commands/10_Table_VIII/README.md) | Cross-architecture calibration resources. Five W2A2 architectures beyond ResNet-18 | 1005, 1029, 2023, 3048, 4096 | 24 | [Archive data](../results/10_Table_VIII/final/measurements.csv) |
| [Table IX](../commands/11_Table_IX/README.md) | Calibration-set size. ResNet-18 W2A2, 1,024, 512, 256 and 128 samples | 1005 | 4 | [Archive data](../results/11_Table_IX/final/measurements.csv) |
| [Figure 4](../commands/12_Fig_4/README.md) | FP32 and W2A2 GAP-feature t-SNE. ResNet-18, ten ImageNet classes | 1005 | 1 | [Archive data](../results/12_Fig_4/final/tsne_coordinates.npz) |

There are 569 command rows in the per-item matrices. They include alternate records and configured runs. Row counts measure indexed commands, rather than independently verified results or distinct table cells.

See [command provenance and dependencies](reproduction.md) for replay instructions. The release was checked with dry runs and local plotting. CUDA calibration and exact paper-result replication require the recorded weights, dataset and matching environment.

# FP32 checkpoints

Place the checkpoints in `reproduction/weights/`, or pass the checkpoint directory to `code/run_table.py --weights-dir`. When calling `code/main_hma.py` with explicit arguments, use `--weight-path`.

| Architecture | Expected filename |
| --- | --- |
| ResNet-18 | `resnet18_imagenet.pth.tar` |
| ResNet-50 | `resnet50_imagenet.pth.tar` |
| MobileNetV2 | `mobilenetv2.pth.tar` |
| RegNetX-600MF | `regnet_600m.pth.tar` |
| RegNetX-3.2GF | `regnet_3200m.pth.tar` |
| MNASNet | `mnasnet.pth.tar` |

Use the files from the original weight backup or check the identically named [BRECQ v1.0 release assets](https://github.com/yhhhli/BRECQ/releases/tag/v1.0) against the [archived SHA-256 manifest](../reproduction/weights/weights_manifest.json). The manifest defines checkpoint identity for this release. For a backup directory or ZIP, verify the six files and copy them into place with the included script.

```bash
python reproduction/weights/restore_weights.py /path/to/checkpoint-backup --check-only
python reproduction/weights/restore_weights.py /path/to/checkpoint-backup
```

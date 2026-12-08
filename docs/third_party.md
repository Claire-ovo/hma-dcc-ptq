# Third-party code

The archived baseline variants retain available license notices. [BRECQ](https://github.com/yhhhli/BRECQ) and [QDrop](https://github.com/wimh966/QDrop) retain their MIT notices. PD-Quant and CL-Calib variants retain the Apache-2.0 notices supplied in the archive. The Bit-Split checkout retains [its own notice](../code/table1_upstream/bit_split/LICENSE). The AdaQuant author snapshot contains its original MIT notices. AdaRound uses AIMET from the separate archived requirements file.

## External baseline inputs

Table I's ACIQ-Mix and LAPQ wrapper code and command profiles are included. The archived copies of the two upstream projects had no redistribution notices. Obtain the pinned upstream source directly, then place it at the corresponding paths. The `SOURCE_COMMIT` file already present in each directory records the required revision.

| Method | Upstream revision | Local directory |
| --- | --- | --- |
| ACIQ-Mix | [cc580c8](https://github.com/submission2019/cnn-quantization/tree/cc580c8d4d33d199bdbdae8c4ba6b625520cc874) | `code/table1_upstream/aciq_mix/` |
| LAPQ | [12cd3bf](https://github.com/ynahshan/nn-quantization-pytorch/tree/12cd3bf4b5430128483220a2521998c7a7ae9bd1) | `code/table1_upstream/lapq/` |

For ACIQ-Mix, build the upstream `int_quantization` extension for Linux x86-64, Python 3.10, CUDA 12.1 and the RTX 4090 (SM 89), then put it in `code/table1_upstream/aciq_cuda121_sm89/`. Follow the upstream `kernels/` build instructions. Upstream setup and equivalence of a rebuilt extension to the archived binary remain unverified.

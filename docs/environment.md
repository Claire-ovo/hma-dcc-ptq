# Environment

The archived Linux x86-64 runs used NVIDIA GeForce RTX 4090 GPUs. The [group profile](../reproduction/environment/group.json) records Ubuntu 22.04.4, Python 3.10.19, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, CUDA 12.1 and cuDNN 9.1.0. The [runtime profiles](../reproduction/environment/profiles/) record the software and hardware for individual runs. Some use Ubuntu 22.04.3, PyTorch 2.5.1+cu124 and torchvision 0.20.1+cu124. Consult the `environment` field of the run profile for the corresponding record when present.

| Environment | Install into a separate Python 3.10 environment |
| --- | --- |
| CUDA 12.1 | `python -m pip install -r reproduction/environment/requirements-runtime.txt` |
| CUDA 12.4 | `python -m pip install -r reproduction/environment/requirements-runtime-cu124.txt` |
| AdaRound with AIMET 2.6.0 | `python -m pip install -r reproduction/environment/requirements-adaround.txt` |
| Earlier public entry points | `python -m pip install -r reproduction/environment/requirements-legacy.txt` |

The [root requirements file](../requirements.txt) and [package locks](../reproduction/environment/locks/) preserve the archived inventories. Use the runtime install lists above for a fresh environment. Match the driver to the selected CUDA build. AdaRound has its own PyTorch 2.1.2+cu121 environment. ACIQ-Mix also requires the corresponding CUDA extension. See the [third-party guide](third_party.md).

A CPU environment with PyTorch, NumPy, Matplotlib and scikit-learn can redraw the archived figure inputs. Use the versions listed in the selected runtime requirements, accounting for the platform-specific PyTorch build.

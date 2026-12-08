"""Restore the graph-lifetime setting used by recorded calibration runs."""
import runpy
import sys
from pathlib import Path

import torch


def main():
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    original = torch.Tensor.backward

    def backward(tensor, *args, **kwargs):
        if kwargs.get('retain_graph') is True:
            kwargs['retain_graph'] = False
        return original(tensor, *args, **kwargs)

    torch.Tensor.backward = backward
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        torch.Tensor.backward = original


if __name__ == '__main__':
    main()

"""Record the native global reconstruction control for Table IV."""
import argparse
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys

CODE = Path(__file__).resolve().parent
MODULE = CODE / 'retained_module_baseline'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args, native_args = parser.parse_known_args()
    if '--help' in native_args:
        parser.error('For native hyperparameters, use retained_module_baseline/main_naive_oneshot.py --help')
    from archive_runtime import Archive
    source = MODULE / 'main_naive_oneshot.py'
    code = (
        'import runpy, sys, torch\n'
        f'sys.path.insert(0,{str(MODULE)!r})\n'
        'import hubconf\n'
        f'hubconf.WEIGHTS_DIR = {str(args.weights_dir)!r}\n'
        f'torch.cuda.set_device({args.device!r})\n'
        f'sys.argv = [{str(source)!r}, *sys.argv[1:]]\n'
        f'runpy.run_path({str(source)!r}, run_name="__main__")\n'
    )
    archive = Archive(args.output_dir, {'native_arguments': native_args, 'device': args.device}, CODE)
    with (archive.root / 'stdout.log').open('w', encoding='utf-8') as stream:
        child = subprocess.run([sys.executable, '-u', '-c', code, *native_args], stdout=stream,
                               stderr=subprocess.STDOUT, check=False)
    text = (archive.root / 'stdout.log').read_text()
    patterns = {
        'total_TFLOPs': r'\(Total FLOPs\):\s*([\d.]+) TFLOPs',
        'peak_memory_MB': r'\(Peak VRAM\):\s*([\d.]+) MB',
        'calibration_wall_seconds': r'\(([\d.]+) 秒\)',
        'top1_percent': r'Top-1=([\d.]+)%',
    }
    result = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            result[key] = float(match.group(1))
    result.update(method='Uniform one-shot', iteration_records=len(re.findall(r'^Iter ', text, re.M)))
    status = 'completed' if child.returncode == 0 and len(result) == len(patterns) + 2 else 'failed'
    archive.finish(status, result)
    if status != 'completed':
        raise RuntimeError('One-shot run did not produce a complete summary')


if __name__ == '__main__':
    main()


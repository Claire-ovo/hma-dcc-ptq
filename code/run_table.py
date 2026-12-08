"""Start one archived experiment or redraw a paper figure."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
PLOTS = ROOT / 'figures/figure_generation_scripts'
VERSIONS = ROOT / 'reproduction/configs/run_profiles.json'
FILE_PLOTS = {
    'figure2': '02_Fig_2',
    'figure3': '09_Fig_3',
    'figure4': '12_Fig_4',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def extract_source(archive, target):
    """Unpack only regular files and directories of a source archive."""
    with tarfile.open(archive, 'r:*') as stream:
        for member in stream:
            path = target / member.name
            if not path.resolve().is_relative_to(target) or not (member.isdir() or member.isfile()):
                raise ValueError(f'Unsupported source archive member {member.name}')
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as src, path.open('wb') as dst:
                shutil.copyfileobj(src, dst)


def plot_command(key, output, seed=42, perplexity=30):
    data = ROOT / 'results' / FILE_PLOTS[key] / 'intermediate'
    if key == 'figure2':
        panels = [str(data / f'{arch}_seed1005/export.json')
                  for arch in ('resnet18', 'resnet50', 'mobilenetv2', 'mnasnet')]
        return [PLOTS / 'gen_fig_hybrid_metrics.py', '--panels', *panels, '--output', output]
    if key == 'figure3':
        return [PLOTS / 'gen_fig3_threshold.py', '--sweep', data / 'sweep.json',
                '--output', output]
    return [PLOTS / 'gen_fig4_gap_tsne.py', 'project', '--features', data, '--seed', seed,
            '--perplexity', perplexity, '--output', output]


class Experiment:
    def __init__(self, args, profile, output):
        self.args = args
        self.profile = profile
        self.output = output
        self.variables = {
            'root': str(ROOT),
            'out': str(output),
            'data': str(args.data_dir.resolve()),
            'overrides': str(args.data_overrides.resolve()) if args.data_overrides else '',
            'device': args.device,
            'device_index': args.device.partition(':')[2] or '0',
            'weights': str(args.weights_dir.resolve()),
        }
        self.source_root = None

    def check_inputs(self):
        for split in ('train', 'val'):
            if not (self.args.data_dir / split).is_dir():
                raise ValueError('Set IMAGENET_ROOT or --data-dir to ImageNet-1K containing train/ and val/.')
        if self.args.data_overrides and not self.args.data_overrides.is_dir():
            raise ValueError('--data-overrides must be a directory with relative train/ or val/ paths.')
        expected = self.profile.get('environment')
        if expected:
            environment = read_json(ROOT / expected)
            expected_torch = environment.get('torch')
            if expected_torch:
                try:
                    import torch
                    actual = torch.__version__
                except ModuleNotFoundError:
                    actual = ''
                if actual != expected_torch:
                    print(f'Torch for recorded run: {expected_torch}. Current: {actual}.', flush=True)

    def command(self, argv, log, env=None, cwd=ROOT):
        argv = [sys.executable, '-u', *(str(arg) for arg in argv)]
        print(shlex.join(argv), flush=True)
        if self.args.dry_run:
            return
        if log is None:
            returncode = subprocess.run(argv, cwd=cwd, env=env, stderr=subprocess.STDOUT).returncode
        else:
            with subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors='replace') as process:
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                except BaseException:
                    process.terminate()
                    raise
                returncode = process.wait()
        if returncode:
            location = "terminal output" if log is None else str(self.output / "stdout.log")
            raise RuntimeError(f'Experiment exited with status {returncode}. See {location}.')

    def configured(self, step, log):
        argv = [
            ROOT / step['script'], 'run', step['case'], '--seed', self.profile['seed'],
            '--data-dir', self.variables['data'], '--device', self.args.device,
            '--weights-dir', self.variables['weights'], '--output-dir', self.output / 'configured_run',
            '--validation-manifest', ROOT / 'reproduction/inputs/validation_content_group.tsv.gz',
        ]
        if self.profile.get('training_identity'):
            argv += ['--train-manifest', self.output / 'calibration_samples.json']
        if step['table1']:
            argv += ['--upstream-root', ROOT / 'code/table1_upstream']
        if self.variables['overrides'] and 'oneshot' not in step['case']:
            argv += ['--data-overrides', self.variables['overrides']]
        if self.args.dry_run:
            # Ask the existing dispatcher to check and show all child invocations.
            subprocess.run([sys.executable, *(str(a) for a in argv), '--dry-run'], cwd=ROOT, check=True)
        else:
            self.command(argv, log)

    def prepare_adaquant(self):
        source = self.output / 'adaquant_author'
        if self.args.dry_run:
            print(f'[Extract and patch AdaQuant author source in {source}]')
            return
        extract_source(ROOT / 'reproduction/sources/adaquant_author.tar.gz', self.output)
        subprocess.run(['patch', '-s', '-p1', '-i',
                        str(ROOT / 'reproduction/sources/adaquant_recorded_optimizer.patch')], cwd=source, check=True)

    def recorded(self, step, scratch, log):
        if 'archive' in step:
            archive = ROOT / step['archive']
            target = scratch / archive.name.removesuffix('.tar.gz')
            if not self.args.dry_run and not target.exists():
                target.mkdir(parents=True)
                extract_source(archive, target)
            script = target / step['script']
        else:
            script = ROOT / step['script']
        original = [part.format_map(self.variables) for part in step['argv']]
        prefix = [ROOT / 'code/replay_graph_release.py'] if step.get('release_graph') else []
        env = os.environ.copy()
        env.pop('HMA_JOINT_RESOURCE_TRACE', None)
        if step.get('seed_env') is not None:
            env['PYTHONHASHSEED'] = str(step['seed_env'])
        else:
            env.pop('PYTHONHASHSEED', None)
        if step.get('trace'):
            env['HMA_JOINT_RESOURCE_TRACE'] = '1'
        if step.get('pythonpath'):
            paths = [str(ROOT / p) for p in step['pythonpath']]
            if env.get('PYTHONPATH'):
                paths.append(env['PYTHONPATH'])
            env['PYTHONPATH'] = os.pathsep.join(paths)
        if not self.args.dry_run and not script.is_file():
            raise FileNotFoundError(script)
        if '--output-dir' in original and not self.args.dry_run:
            Path(original[original.index('--output-dir') + 1]).parent.mkdir(exist_ok=True, parents=True)
        self.command([*prefix, script, *original], log, env, script.parent)
        if script.name in ('run_retained_hma.py', 'main_hma.py') and '--prepare-only' not in original:
            self.source_root = script.parent

    def action(self, step, log):
        kind = step['action']
        if kind == 'configured':
            self.configured(step, log)
        elif kind == 'adaquant-source':
            self.prepare_adaquant()
        elif kind == 'figure2-export':
            self.command([PLOTS / 'gen_fig_hybrid_metrics.py', '--diagnostics', self.output / 'attempt001',
                          '--output', self.output / 'export'], log)
        elif kind == 'figure4-extract':
            weights = self.args.weights_dir.resolve() / 'resnet18_imagenet.pth.tar'
            argv = [PLOTS / 'gen_fig4_gap_tsne.py', 'extract', '--run', self.output,
                    '--code', self.source_root, '--weights', weights,
                    '--dataset', self.variables['data'], '--validation-manifest', ROOT / 'reproduction/inputs/validation_content_group.tsv.gz',
                    '--inputs', ROOT / 'results/12_Fig_4/intermediate/inputs.json', '--model-seed', self.profile['seed'],
                    '--output', self.output / 'features', '--device', self.args.device]
            if self.variables['overrides']:
                argv += ['--overrides', self.variables['overrides']]
            self.command(argv, log)
        elif kind == 'figure4-project':
            self.command([PLOTS / 'gen_fig4_gap_tsne.py', 'project', '--features', self.output / 'features',
                          '--seed', self.args.projection_seed, '--perplexity', self.args.perplexity,
                          '--output', self.output / 'figure'], log)
        else:
            raise ValueError(f'Unrecognized run action {kind}')

    def run(self):
        if not self.args.dry_run:
            self.check_inputs()
            self.output.mkdir(parents=True, exist_ok=False)
            train = self.profile.get('training_identity')
            if train:
                with gzip.open(ROOT / train, 'rb') as source, (self.output / 'calibration_samples.json').open('wb') as target:
                    shutil.copyfileobj(source, target)
        def execute(scratch, log):
            for step in self.profile['steps']:
                if 'action' in step:
                    self.action(step, log)
                else:
                    self.recorded(step, scratch, log)
            sweep = self.output / 'sweep/sweep_summary.json'
            if self.profile['experiment'] == 'figure3.sweep' and (self.args.dry_run or sweep.is_file()):
                self.command([PLOTS / 'gen_fig3_threshold.py', '--sweep', sweep, '--output', self.output / 'figure'], log)

        if self.args.dry_run:
            execute(self.output / 'source_versions', None)
        else:
            with tempfile.TemporaryDirectory(prefix='source_versions_', dir=self.output) as scratch:
                if self.args.console_only:
                    execute(Path(scratch), None)
                else:
                    with (self.output / 'stdout.log').open('w', encoding='utf-8') as log:
                        execute(Path(scratch), log)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument('--experiment', default='table1.hma.resnet18.w2a2')
    selector.add_argument('--plot', choices=FILE_PLOTS)
    selector.add_argument('--list', action='store_true')
    parser.add_argument('--seed', type=int, default=1005, help='Calibration seed in the experiment index.')
    parser.add_argument('--record', help='Use an alternate run_id from the table or figure log index.')
    parser.add_argument('--data-dir', type=Path, default=Path(os.getenv('IMAGENET_ROOT') or ROOT / 'data/imagenet'))
    parser.add_argument('--data-overrides', type=Path, default=os.getenv('IMAGENET_OVERRIDES') or None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--weights-dir', type=Path, default=ROOT / 'reproduction/weights')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--projection-seed', type=int, default=42)
    parser.add_argument('--perplexity', type=float, default=30)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--console-only', action='store_true', help='Show progress in the terminal without duplicating stdout.log.')
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    if args.plot:
        output = args.output_dir or ROOT / 'outputs' / f'{args.plot}_plot_{time.time_ns()}'
        argv = [sys.executable, *(str(v) for v in plot_command(args.plot, output.resolve(), args.projection_seed, args.perplexity))]
        if args.dry_run:
            print(shlex.join(argv))
        else:
            subprocess.run(argv, check=True, cwd=ROOT)
        return
    index = read_json(VERSIONS)
    if args.list:
        for case in index['default']:
            print(case)
        return
    key = f'{args.experiment}:{args.seed}'
    record = args.record or index['default'].get(key)
    profile = index['runs'].get(record)
    if not profile or (profile['experiment'], profile['seed']) != (args.experiment, args.seed):
        parser.error('Select an experiment and seed from commands/experiment_index.csv or --list')
    output = (args.output_dir or ROOT / 'outputs' / args.experiment / f'seed{args.seed}_{time.time_ns()}').resolve()
    Experiment(args, profile, output).run()


if __name__ == '__main__':
    main()

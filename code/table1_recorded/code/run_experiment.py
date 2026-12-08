"""Run a named experiment and retain its command, logs and numerical output."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_ROOT = ROOT.parent.parent if ROOT.name == 'table1_recorded' else ROOT
CODE = ROOT / 'code'
PLOTS = ROOT / 'figures' / 'figure_generation_scripts'
INPUTS = ARCHIVE_ROOT / 'results' / '12_Fig_4' / 'intermediate'
CONFIGS = ROOT / 'configs'
WEIGHTS = {row['architecture']: row for row in json.loads((CONFIGS / 'weights_registry.json').read_text())}
EXPERIMENTS = json.loads((CONFIGS / 'experiments.json').read_text())
CASES = EXPERIMENTS['cases']


def options(settings):
    flags = []
    for name, value in settings.items():
        if value is None or value is False:
            continue
        flags.append('--' + name)
        if value is True:
            continue
        flags.extend(str(item) for item in (value if isinstance(value, list) else [value]))
    return flags


class Runner:
    def __init__(self, args):
        self.args = args
        self.case = CASES[args.experiment]
        self.output = args.output_dir.resolve()
        self.method = self.case['entry']
        self.arch = self.case.get('arch')
        self.seed = args.seed
        self.tasks = []
        self.env = dict(os.environ, PYTHONHASHSEED=str(self.seed))
        self.env.pop('HMA_JOINT_RESOURCE_TRACE', None)
        self.overrides = args.data_overrides.resolve() if args.data_overrides else None
        self.identity = args.validation_manifest.resolve()
        self.train_source = args.train_manifest.resolve() if args.train_manifest else None
        self.canonical = self.output / 'calibration_samples.json'
        self.extra = args.entry_args
        if self.arch:
            entry = WEIGHTS[self.arch]
            self.weight = args.weights_dir.resolve() / entry['file']
            self.native_arch = self.arch.replace('regnetx_600mf', 'regnetx_600m')

    def common(self):
        return {
            'seed': self.seed, 'data-dir': self.args.data_dir.resolve(),
            'data-overrides': self.overrides, 'weight-path': self.weight,
            'workers': self.args.workers,
            'device': self.args.device,
        }

    def settings(self, family, case=True):
        profile = dict(EXPERIMENTS['parameters'][family])
        if case:
            profile.update(self.case.get('parameters', {}))
        if self.args.batch_size:
            key = 'batch_size' if family == 'oneshot' else 'batch-size'
            profile[key] = self.args.batch_size
            if family == 'brecq':
                profile['reconstruction-batch-size'] = self.args.batch_size
        if self.args.samples and family != 'fp32':
            keys = {'hma': 'num-calibration-samples', 'qdrop': 'samples', 'oneshot': 'num_samples'}
            profile[keys.get(family, 'num-samples')] = self.args.samples
        return profile

    def command(self, name, script, settings, *, args=None, prefix=(), trace=False):
        invocation = [sys.executable, '-u', str(script), *prefix, *options(settings), *(args or ())]
        self.tasks.append((name, invocation, trace))

    def hma(self, target, *, prepare=False, discovery=False, threshold=False, trace=True, settings=None, validate_train=True):
        case_settings = self.settings('hma') if settings is None else settings.copy()
        if prepare:
            case_settings.update({'n-bits-w': 2, 'n-bits-a': 2, 'routing-policy': 'hma',
                                  'iters-sensitive': 20000, 'iters-robust': 5000,
                                  'infonce-lambda': .1, 'protect-head': True, 'no-protect-head': False})
        settings = {
            **case_settings, **self.common(), 'arch': self.arch,
            'val-identity-manifest': self.identity, 'output-dir': target,
            'purpose': 'engineering_pilot', 'prepare-only': prepare, 'discovery-only': discovery,
            'train-identity-manifest': self.train_source if prepare and validate_train else self.canonical if not prepare else None,
        }
        extra = () if prepare else self.extra
        # Training shape and source-selection arguments are shared with any preparation pass.
        script = CODE / 'main_hma.py'
        prefix = ()
        if threshold:
            script = CODE / 'graph_release_entry.py'
            prefix = ('--source', str(CODE), '--threshold-sweep')
        elif trace and self.args.graph_lifetime == 'release':
            script = CODE / 'graph_release_entry.py'
            prefix = ('--source', str(CODE))
        self.command(target.name, script, settings, args=extra, prefix=prefix, trace=trace and not threshold)

    def preparation(self, *, always=False, hma_profile=None, qdrop_profile=None):
        if self.train_source and not always:
            self.tasks.append(('training_identity', self.copy_training_identity, False))
            return

        prepare = self.output / 'input_prepare'
        if qdrop_profile:
            settings = {**qdrop_profile, 'output-dir': prepare, 'prepare-only': True,
                        'train-identity-manifest': self.train_source}
            self.command('input_prepare', CODE / 'run_recorded_qdrop.py', settings, prefix=('run',))
        else:
            self.hma(prepare, prepare=True, trace=False, settings=hma_profile)
        self.tasks.append(('training_identity', lambda: self.write_training_identity(prepare), False))

    def copy_training_identity(self):
        self.canonical.write_bytes(self.train_source.read_bytes())

    def write_training_identity(self, prepared):
        with gzip.open(prepared / 'calibration_input.jsonl.gz', 'rt') as stream:
            row, = map(json.loads, stream)
        chosen = [item['image_id'] for item in row['manifest']]
        if len(set(chosen)) != row['count']:
            raise ValueError('Calibration sample identities are duplicated')
        if self.train_source:
            expected = json.loads(self.train_source.read_text())
            if set(expected) != set(chosen):
                raise ValueError('Sampled training images differ from the supplied manifest')
        self.canonical.write_text(json.dumps(chosen, indent=2) + '\n')

    def build(self):
        out = self.output / 'attempt001'
        method = self.method
        if method == 'fp32':
            settings = {**self.settings('fp32'), **self.common(), 'arch': self.arch,
                        'val-identity-manifest': self.identity, 'output-dir': out}
            self.command('attempt001', CODE / 'run_fp32.py', settings, args=self.extra)
        elif method in {'hma', 'fig2', 'fig3', 'fig4'}:
            settings = self.settings('hma')
            if method == 'fig3':
                self.preparation(always=True, hma_profile=settings)
                settings['prepared-source-run'] = self.output / 'input_prepare'
                settings['thresholds'] = self.case['thresholds']
                self.hma(out, threshold=True, settings=settings)
                self.command('plot', PLOTS / 'gen_fig3_threshold.py', {
                    'sweep': out / 'sweep_summary.json', 'output': self.output / 'figure',
                })
                return
            self.preparation(hma_profile=settings)
            self.hma(out, discovery=method == 'fig2', trace=method != 'fig2', settings=settings)
            if method == 'fig2':
                self.command('export', PLOTS / 'gen_fig_hybrid_metrics.py', {
                    'diagnostics': out, 'output': self.output / 'export',
                })
            if method == 'fig4':
                self.command('extract', PLOTS / 'gen_fig4_gap_tsne.py', {
                    'run': self.output, 'code': CODE, 'weights': self.weight, 'dataset': self.args.data_dir.resolve(),
                    'validation-manifest': self.identity, 'device': self.args.device, 'model-seed': self.seed,
                    'overrides': self.overrides, 'inputs': INPUTS / 'inputs.json',
                    'output': self.output / 'features',
                }, prefix=('extract',))
                self.command('project', PLOTS / 'gen_fig4_gap_tsne.py', {
                    'features': self.output / 'features', 'output': self.output / 'figure',
                    'seed': self.args.projection_seed, 'perplexity': self.args.perplexity,
                }, prefix=('project',))
        elif method in {'brecq', 'pd', 'cl', 'qdrop'}:
            family = 'pdcl' if method in {'pd', 'cl'} else method
            settings = {**self.settings(family), **self.common(), 'arch': self.native_arch,
                        'val-identity-manifest': self.identity, 'output-dir': out}
            if method in {'pd', 'cl'}:
                settings['method'] = method
            if method == 'qdrop':
                self.preparation(always=True, qdrop_profile=settings)
                settings.update({'train-identity-manifest': self.canonical,
                                 'prepared-source-run': self.output / 'input_prepare'})
                self.command('attempt001', CODE / 'run_recorded_qdrop.py', settings, args=self.extra, prefix=('run',))
            else:
                if self.train_source:
                    settings['train-identity-manifest'] = self.train_source
                self.command('attempt001', CODE / f'run_recorded_{family}.py', settings, args=self.extra, trace=True)
        elif method in {"bit_split", "lapq", "adaround", "aciq_mix"}:
            settings = {
                **self.common(), **self.case.get("parameters", {}),
                "arch": self.arch, "output-dir": out, "val-identity-manifest": self.identity,
            }
            if method == "adaround":
                settings["upstream-root"] = self.args.upstream_root
            else:
                settings["source"] = self.args.upstream_root / method
            self.command("attempt001", CODE / f"run_recorded_{method}.py", settings, args=self.extra)
        elif method == 'adaquant':
            settings = self.settings('adaquant')
            self.preparation(always=True, hma_profile=self.settings('hma', case=False))
            settings.pop('batch-size', None)
            settings.pop('num-samples', None)
            self.tasks.append(('adaquant_source', self.adaquant_source, False))
            prepared = self.output / 'input_prepare'
            self.command('attempt001', CODE / 'run_recorded_adaquant.py', {
                **settings, 'seed': self.seed, 'device': self.args.device, 'workers': self.args.workers,
                'arch': self.arch,
                'settings': self.output / 'adaquant.json', 'source': self.output / 'adaquant_author',
                'prepared': prepared, 'weight-path': self.weight, 'data-dir': self.args.data_dir.resolve(),
                'data-overrides': self.overrides, 'val-identity-manifest': self.identity, 'output-dir': out,
            }, args=self.extra)
        elif method == 'oneshot':
            if self.overrides:
                raise ValueError('Use the canonical ImageNet directory for the one-shot entry')
            self.command('attempt001', CODE / 'run_naive_oneshot.py', {
                **self.settings('oneshot'), 'arch': self.native_arch, 'seed': self.seed,
                'data_path': self.args.data_dir.resolve(), 'weights-dir': self.args.weights_dir.resolve(),
                'workers': self.args.workers, 'device': self.args.device, 'output-dir': out,
            }, args=self.extra)
        else:
            raise ValueError('Unrecognized experiment entry ' + method)

    def adaquant_source(self):
        with tarfile.open(ARCHIVE_ROOT / 'reproduction/sources' / 'adaquant_author.tar.gz') as stream:
            for item in stream.getmembers():
                target = (self.output / item.name).resolve()
                if not target.is_relative_to(self.output) or not (item.isfile() or item.isdir()):
                    raise ValueError('Unsupported AdaQuant source archive member')
            stream.extractall(self.output)
        source = self.output / 'adaquant_author'
        subprocess.run(['patch', '-s', '-p1', '-i', str(ARCHIVE_ROOT / 'reproduction/sources' / 'adaquant_recorded_optimizer.patch')],
                       cwd=source, check=True)
        settings = json.loads((CONFIGS / 'adaquant.json').read_text())
        if self.args.samples:
            settings['calibration_samples'] = self.args.samples
        if self.args.batch_size:
            settings['calibration_batch_size'] = self.args.batch_size
        (self.output / 'adaquant.json').write_text(json.dumps(settings, indent=2) + '\n')

    def run(self):
        self.build()
        if self.args.dry_run:
            for name, task, trace in self.tasks:
                if callable(task):
                    print(f'[{name}]')
                else:
                    env = ['HMA_JOINT_RESOURCE_TRACE=1'] if trace else []
                    print(shlex.join([*env, *task]))
            return
        if not (self.args.data_dir / 'train').is_dir() or not (self.args.data_dir / 'val').is_dir():
            raise ValueError('ImageNet root must contain train/ and val/')
        if self.method != 'oneshot' and not self.identity.is_file():
            raise FileNotFoundError(self.identity)
        if not self.weight.is_file():
            raise FileNotFoundError(self.weight)
        self.output.mkdir(parents=True, exist_ok=False)
        self.output.joinpath('launch.json').write_text(json.dumps({
            'experiment': self.args.experiment, 'seed': self.seed,
            'steps': [{'name': name, 'argv': task if isinstance(task, list) else None,
                       'joint_trace': trace} for name, task, trace in self.tasks],
        }, indent=2) + '\n')
        with self.output.joinpath('stdout.log').open('x') as log:
            for name, task, trace in self.tasks:
                print(f'[{name}]', file=log, flush=True)
                if callable(task):
                    task()
                    continue
                env = {**self.env, **({'HMA_JOINT_RESOURCE_TRACE': '1'} if trace else {})}
                if name == 'input_prepare':
                    env['PTQ_ARCHIVE_PREPARATION'] = '1'
                with subprocess.Popen(task, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      cwd=ROOT, env=env, text=True, errors='replace') as process:
                    for line in process.stdout:
                        print(line, end='', flush=True)
                        print(line, end='', file=log, flush=True)
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    listing = commands.add_parser('list', help='List experiment IDs and default profiles')
    listing.add_argument('--prefix', default='')
    run = commands.add_parser('run')
    run.add_argument('experiment', choices=CASES)
    run.add_argument('--seed', type=int, required=True)
    run.add_argument('--data-dir', type=Path, required=True)
    run.add_argument('--output-dir', type=Path, required=True)
    run.add_argument('--weights-dir', type=Path, default=ROOT / 'weights')
    run.add_argument('--validation-manifest', type=Path, default=ROOT / 'inputs' / 'validation_content_group.tsv.gz')
    run.add_argument('--train-manifest', type=Path)
    run.add_argument('--data-overrides', type=Path)
    run.add_argument('--workers', type=int, default=4)
    run.add_argument('--batch-size', type=int)
    run.add_argument('--samples', type=int)
    run.add_argument('--device', default='cuda:0')
    run.add_argument('--graph-lifetime', choices=('release', 'original'), default='release')
    run.add_argument('--projection-seed', type=int, default=42)
    run.add_argument('--perplexity', type=float, default=30)
    run.add_argument('--upstream-root', type=Path, default=ROOT.parent / 'table1_upstream')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--entry-args', nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if args.action == 'list':
        for name, case in CASES.items():
            if name.startswith(args.prefix):
                print(name, json.dumps(case, ensure_ascii=False), sep='\t')
        return
    # These options are tied to the result directory, preparation or experiment identity.
    managed = {'--output-dir', '--data-dir', '--data_path', '--data-overrides', '--seed',
               '--arch', '--n-bits-w', '--n-bits-a', '--weight-bits', '--activation-bits',
               '--n_bits_w', '--n_bits_a', '--device', '--weight-path', '--weights-dir',
               '--val-identity-manifest', '--train-identity-manifest', '--prepared-source-run',
               '--purpose', '--prepare-only', '--discovery-only', '--settings', '--prepared',
               '--batch-size', '--batch_size', '--samples', '--num-samples', '--num_samples',
               '--num-calibration-samples',
               '--replay-from', '--source', '--method', '--save-quantized-checkpoint'}
    if managed.intersection(value.split('=')[0] for value in args.entry_args):
        parser.error('Select the experiment identity and file locations with the main command')
    if any(value is not None and value < 1 for value in (args.batch_size, args.samples)):
        parser.error('Batch and sample counts must be positive')
    Runner(args).run()


if __name__ == '__main__':
    main()


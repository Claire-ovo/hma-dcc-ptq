"""Record the authors' offline ACIQ-Mix calibration on 1,024 training images."""
import argparse
from collections import defaultdict
from importlib import import_module
from itertools import count
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
from torchvision import models

from archive_runtime import Archive, seed_all, sha256, tensor_identity
from imagenet_archive import prepare_calibration, validate
import joint_resource_trace as joint
from pretrained_state import load_weights
from run_recorded_adaquant import validation_manifest


COMMIT = 'cc580c8d4d33d199bdbdae8c4ba6b625520cc874'
BATCH = 64
SAMPLES = 1024
SCALAR_STATISTICS = ('max', 'min', 'std', 'mean', 'kurtosis', 'mean_abs', 'b', 'dim')


def finite_numbers(values):
    return [float(value) if math.isfinite(value) else None for value in values]


def native_backend(source):
    revision = source / 'SOURCE_COMMIT'
    if (source / '.git').exists():
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    else:
        commit = revision.read_text().strip()
    if commit != COMMIT:
        raise ValueError('Unexpected ACIQ-Mix source version')
    sys.path[:0] = [str(source), str(source.parent / 'aciq_cuda121_sm89')]
    prefix = 'pytorch_quantizer.quantization.inference.'
    manager = import_module(prefix + 'inference_quantization_manager')
    scalar = import_module(prefix + 'statistic_manager')
    channel = import_module(prefix + 'statistic_manager_perchannel')
    from pytorch_quantizer.quantization.qtypes.int_quantizer import IntQuantizer
    from utils.absorb_bn import search_absorbe_bn
    from utils.mark_relu import resnet_mark_before_relu
    from utils.misc import Singleton
    from utils.model_naming import set_node_names
    return SimpleNamespace(manager=manager, scalar=scalar, channel=channel, quantizer=IntQuantizer,
                           fold=search_absorbe_bn, mark_relu=resnet_mark_before_relu,
                           names=set_node_names, singleton=Singleton)


def load_model(args, device):
    model = {'resnet18': models.resnet18, 'resnet50': models.resnet50}[args.arch](weights=None)
    load_weights(model, args.weight_path)
    return model.eval().to(device)


def native_options(arch, mode):
    args = SimpleNamespace(
        arch=arch, qtype='int4', qweight='int4', q_off=False, bias_corr_act=False,
        bias_corr_weight=True, var_corr_weight=False, kld_threshold=False, stats_mode=mode,
        stats_folder='calibration', per_channel_quant_act=True, stats_batch_avg=False,
        measure_stats=False,
    )
    parameters = {'int': {
        'clipping': 'laplace', 'stats_kind': 'mean', 'true_zero': False, 'kld': False,
        'pcq_weights': True, 'pcq_act': True, 'bit_alloc_act': True, 'bit_alloc_weight': True,
        'bit_alloc_rmode': 'round', 'bit_alloc_prior': 'gaus',
        'bit_alloc_target_act': 4, 'bit_alloc_target_weight': 4, 'bcorr_act': False,
        'bcorr_weight': True, 'vcorr_weight': False, 'logger': None,
        'measure_entropy': False, 'mtd_quant': False,
    }, 'qmanager': {'rho_act': None, 'rho_weight': None}}
    return args, parameters


def native_model(args, device, backend, manager):
    model = load_model(args, device)
    backend.names(model)
    backend.mark_relu(model)
    backend.fold(model)
    manager.bn_folding = True
    manager.quantize_model(model)
    return model


def pool(args, archive, location):
    path = prepare_calibration(args.data_dir, SAMPLES, args.seed, location, args.data_overrides)
    data = torch.load(path, map_location='cpu', weights_only=True)
    archive.emit('calibration_input', {
        'count': len(data['images']), 'manifest': data['manifest'],
        'images': tensor_identity(data['images']), 'labels': tensor_identity(data['labels']),
        'sampling': data['sampling'],
    })
    return data['images']


class OfflineStatistics:
    def __init__(self, per_channel, scalar, archive):
        self.per_channel = per_channel
        self.scalar = scalar
        self.archive = archive
        self.vectors = defaultdict(lambda: defaultdict(list))
        self.batch = 0

    def save_tensor_stats(self, tensor, tag, identifier, *args, **kwargs):
        self.scalar.save_tensor_stats(tensor, tag, identifier, *args, **kwargs)
        # Collect every calibration batch with the author's per-channel formulas.
        self.per_channel.save_tensor_stats(tensor, tag, identifier, *args, **kwargs)
        row = self.per_channel.stats.pop(identifier, {})
        for statistic, values in row.items():
            self.vectors[identifier][statistic].append(values)
        scalar_values = dict(zip(self.scalar.stats_names, finite_numbers(self.scalar.stats[identifier][-1])))
        self.archive.emit('activation_statistics', {
            'unit': identifier, 'batch': self.batch, 'scalar': scalar_values,
            'per_channel': {key: finite_numbers(values) for key, values in row.items()},
        })

    def __exit__(self):
        self.per_channel.stats = {
            unit: {statistic: np.stack(rows) for statistic, rows in values.items()}
            for unit, values in self.vectors.items()
        }
        self.per_channel.__exit__()
        self.scalar.__exit__()


def observe_quantizers(native, archive):
    quantizer = native.quantizer
    original_quantize = quantizer.__call__
    original_allocate = quantizer.get_bits_alloc_fixed_target
    seen = set()
    active = None

    def allocate(*args, **kwargs):
        assigned = original_allocate(*args, **kwargs)
        if active is not None:
            active['per_channel_bitwidths'] = assigned.detach().cpu().tolist()
        return assigned

    def quantize(self, tensor, identifier, tag='', stat_id=None, override_att=None):
        nonlocal active
        key = (identifier, tag)
        if key in seen:
            return original_quantize(self, tensor, identifier, tag, stat_id, override_att)
        active = {'unit': identifier, 'tag': tag, 'stage': 'analytical_bit_allocation',
                  'requested_bits': override_att[1] if override_att and override_att[0] == 'num_bits' else self.num_bits,
                  'clipping': self.clipping, 'statistics_id': stat_id}
        try:
            result = original_quantize(self, tensor, identifier, tag, stat_id, override_att)
            archive.emit('optimization_steps', active)
            seen.add(key)
            return result
        finally:
            active = None

    quantizer.__call__ = quantize
    quantizer.get_bits_alloc_fixed_target = staticmethod(allocate)


def run(args, archive, device, native, identity):
    manager_class = native.manager.QuantizationManagerInference
    scalar_class = native.scalar.StatisticManager
    channel_class = native.channel.StatisticManagerPerChannel

    def evaluate(model, phase):
        return validate(model, args.data_dir, device, BATCH, args.workers, archive, phase,
                        save_logits=False, data_overrides=args.data_overrides, validation_identity=identity)

    with tempfile.TemporaryDirectory(prefix='offline_statistics_', dir=archive.root) as directory:
        native.scalar.base_dir = native.channel.base_dir = directory
        with joint.recording(archive, device, enabled=True) as trace:
            reference = evaluate(load_model(args, device), 'FP32_before')
            joint.mark('calibration_input_preparation')
            cpu_started = time.process_time()
            images = pool(args, archive, directory)

            joint.mark('offline_activation_statistics')
            with manager_class(*native_options(args.arch, 'collect')) as manager:
                scalar = scalar_class('calibration', load_stats=False, stats=list(SCALAR_STATISTICS))
                collector = OfflineStatistics(manager.stats_manager, scalar, archive)
                manager.stats_manager = collector
                model = native_model(args, device, native, manager)
                with torch.no_grad():
                    for index, batch in enumerate(images.split(BATCH)):
                        collector.batch = index
                        model(batch.to(device))
                        archive.emit('calibration_batches', {'batch': index,
                                     'sample_indices': list(range(index * BATCH, (index + 1) * BATCH))})
                del model, images
            for cls in (manager_class, scalar_class, channel_class):
                native.singleton._instances.pop(cls, None)
            for name, cls in vars(native.manager).items():
                if name.endswith('WithId') and hasattr(cls, '_id'):
                    cls._id = count(0)

            joint.mark('weight_quantization')
            observe_quantizers(native, archive)
            with manager_class(*native_options(args.arch, 'use')) as manager:
                model = native_model(args, device, native, manager)
                joint.mark('final_validation')
                cpu_seconds = time.process_time() - cpu_started
                final = evaluate(model, 'quantized_final')
    calibration = [row['phase'] for row in trace.rows if 'validation' not in row['phase']]
    return {
        'method': 'ACIQ-Mix', 'architecture': args.arch, 'seed': args.seed,
        'target_weight_bits': 4, 'target_activation_bits': 4,
        'fp32_top1': reference['top1_percent'], 'quantized_top1': final['top1_percent'],
        'validation_count': final['n'], 'calibration_resources': trace.summary(calibration),
        'pipeline_resources': trace.summary([row['phase'] for row in trace.rows]),
        'calibration_process_cpu_seconds': cpu_seconds,
        'process_peak_rss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('source', 'data-dir', 'data-overrides', 'weight-path',
                     'val-identity-manifest', 'output-dir'):
        parser.add_argument('--' + argument, type=Path, required=argument != 'data-overrides')
    parser.add_argument('--arch', choices=('resnet18', 'resnet50'), required=True)
    parser.add_argument('--expected-weight-sha', default='')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.expected_weight_sha and sha256(args.weight_path) != args.expected_weight_sha:
        raise ValueError('ACIQ-Mix FP32 checkpoint differs from the shared reference')
    seed_all(args.seed)
    native = native_backend(args.source)
    identity = validation_manifest(args.val_identity_manifest)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    archive = Archive(args.output_dir, {
        **settings, 'source_commit': COMMIT, 'calibration_count': SAMPLES, 'batch_size': BATCH,
        'activation_statistics': 'offline training-set statistics', 'clipping': 'laplace',
        'mixed_weight_and_activation_bits': True, 'weight_bias_correction': True,
    })
    try:
        summary = run(args, archive, torch.device(args.device), native, identity)
    except BaseException as error:
        archive.finish('failed', {'error': repr(error)})
        raise
    archive.finish('completed', summary)


if __name__ == '__main__':
    main()

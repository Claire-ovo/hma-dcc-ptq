"""Record AIMET AdaRound and its activation-encoding pass on ImageNet-1K."""
import argparse
from collections import Counter
from inspect import getsource
from pathlib import Path
import resource
import sys
import tempfile
from textwrap import dedent
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from archive_runtime import Archive, StepBuffer, seed_all, tensor_identity
from imagenet_archive import prepare_calibration, validate
import joint_resource_trace as joint
from paper_models import REGISTRY, load_model
from run_recorded_adaquant import validation_manifest


BATCH = 64
SAMPLES = 1024
WEIGHT_LR = 0.003
NATIVE_ITERATIONS = 15000
AIMET_VERSION = '2.6.0'


def aimet_backend(source_root):
    sys.path[:0] = [str(source_root / 'aimet_2_6_runtime'), str(source_root / 'aimet_2_6_support')]
    from aimet_common.defs import QuantScheme
    from aimet_torch._base.adaround import adaround_optimizer
    from aimet_torch.v2.adaround.adaround_weight import Adaround, AdaroundParameters
    from aimet_torch.v2.batch_norm_fold import fold_all_batch_norms
    from aimet_torch.v2.quantsim import QuantizationSimModel
    return (QuantScheme.post_training_tf_enhanced, adaround_optimizer, Adaround,
            AdaroundParameters, fold_all_batch_norms, QuantizationSimModel)


def record_optimizer(backend, model, archive):
    cls = backend.AdaroundOptimizer
    original = cls._optimize_rounding
    counters = Counter()
    names = {id(module): name for name, module in model.named_modules()}
    buffers = {}

    def step(module, iteration, indices, reconstruction, rounding, total, optimizer):
        name = names[id(module)]
        if name not in buffers:
            archive.emit('rounding_units', {'unit': name, 'event': 'start', 'learning_rate': WEIGHT_LR})
            buffers[name] = StepBuffer(archive, name, ['total_loss', 'reconstruction_loss', 'rounding_loss', 'lr'])
        buffers[name].add(iteration + 1, [total, reconstruction, rounding, optimizer.param_groups[0]['lr']], indices)
        counters[name] += 1
        if counters[name] == NATIVE_ITERATIONS:
            buffers.pop(name).flush()
            archive.emit('rounding_units', {'unit': name, 'event': 'complete', 'steps': counters[name]})

    source = dedent(getsource(original))
    edits = {
        'optimizer = torch.optim.Adam([quant_module.alpha])':
            'optimizer = torch.optim.Adam([quant_module.alpha], lr=WEIGHT_LR)',
        '            args, kwargs = cached_dataset[np.random.randint(len(cached_dataset))]':
            '            batch_index = int(np.random.randint(len(cached_dataset)))\n'
            '            args, kwargs = cached_dataset[batch_index]\n'
            '            indices = torch.arange(BATCH_SIZE) + batch_index * BATCH_SIZE',
        '        optimizer.step()':
            '        optimizer.step()\n'
            '        record_step(module, iteration, indices, recon_loss, round_loss, total_loss, optimizer)',
    }
    for before, after in edits.items():
        if source.count(before) != 1:
            raise ValueError('AIMET optimizer recording boundary changed')
        source = source.replace(before, after)
    backend.BATCH_SIZE = BATCH
    env = {**vars(backend), 'record_step': step, 'WEIGHT_LR': WEIGHT_LR}
    exec(compile(source, backend.__file__, 'exec'), env)
    cls._optimize_rounding = env['_optimize_rounding']
    return counters, buffers


def calibration_pool(args, archive):
    with tempfile.TemporaryDirectory(prefix='image_pool_', dir=archive.root) as directory:
        path = prepare_calibration(args.data_dir, SAMPLES, args.seed, directory, args.data_overrides)
        data = torch.load(path, map_location='cpu', weights_only=True)
    archive.emit('calibration_input', {
        'count': len(data['images']), 'manifest': data['manifest'],
        'images': tensor_identity(data['images']), 'labels': tensor_identity(data['labels']),
        'sampling': data['sampling'],
    })
    return DataLoader(TensorDataset(data['images'], data['labels']), batch_size=BATCH, shuffle=False)


def run(args, archive, device, native, identity):
    scheme, optimizer, adaround, parameters, fold_bn, simulation = native
    model = load_model(args.arch, args.weight_path, args.expected_weight_sha).to(device)
    dummy = torch.zeros(1, 3, 224, 224, device=device)

    def evaluate(network, phase):
        return validate(network, args.data_dir, device, BATCH, args.workers, archive, phase,
                        save_logits=False, data_overrides=args.data_overrides, validation_identity=identity)

    with joint.recording(archive, device, enabled=True) as trace:
        reference = evaluate(model, 'FP32_before')
        joint.mark('calibration_input_preparation')
        cpu_started = time.process_time()
        inputs = calibration_pool(args, archive)
        joint.mark('batchnorm_folding')
        fold_bn(model, input_shapes=(1, 3, 224, 224))
        counters, buffers = record_optimizer(optimizer, model, archive)
        quantized = [(name, module) for name, module in model.named_modules()
                     if isinstance(module, (nn.Conv2d, nn.Linear))]
        overrides = [(module, 2) for _, module in quantized] if args.weight_bits == 2 else None
        config = parameters(inputs, len(inputs), default_num_iterations=NATIVE_ITERATIONS)
        joint.mark('adaround_weight_optimization')
        try:
            rounded = adaround.apply_adaround(
                model, dummy, config, str(archive.root), 'weight_rounding', default_param_bw=4,
                param_bw_override_list=overrides, default_quant_scheme=scheme,
            )
        finally:
            for buffer in buffers.values():
                buffer.flush()
        if set(counters) != {name for name, _ in quantized} or set(counters.values()) != {NATIVE_ITERATIONS}:
            raise ValueError('One or more AdaRound layers did not execute their full optimization budget')

        joint.mark('activation_encoding')
        sim = simulation(rounded, dummy, quant_scheme=scheme, default_output_bw=4, default_param_bw=4)
        for name, layer in sim.model.named_modules():
            if name in counters:
                layer.param_quantizers['weight'].bitwidth = args.weight_bits
        sim.set_and_freeze_param_encodings(str(archive.root / 'weight_rounding.encodings'))

        @torch.no_grad()
        def compute_encodings(network):
            for index, (images, _) in enumerate(inputs):
                network(images.to(device))
                archive.emit('activation_encoding_steps', {'batch': index,
                             'sample_indices': list(range(index * BATCH, (index + 1) * BATCH))})

        sim.compute_encodings(compute_encodings)
        for name, layer in sim.model.named_modules():
            if hasattr(layer, 'export_input_encodings'):
                archive.emit('activation_encodings', {
                    'unit': name, 'input': layer.export_input_encodings('0.6.1'),
                    'output': layer.export_output_encodings('0.6.1'),
                })
            if name in counters and layer.param_quantizers['weight'].bitwidth != args.weight_bits:
                raise ValueError('Frozen AdaRound weight encoding has unexpected bit width')

        joint.mark('final_validation')
        cpu_seconds = time.process_time() - cpu_started
        final = evaluate(sim.model, 'quantized_final')
    calibration = [row['phase'] for row in trace.rows if 'validation' not in row['phase']]
    return {
        'method': 'AdaRound', 'architecture': args.arch, 'seed': args.seed,
        'weight_bits': args.weight_bits, 'activation_bits': 4,
        'fp32_top1': reference['top1_percent'], 'quantized_top1': final['top1_percent'],
        'validation_count': final['n'], 'rounding_steps': dict(counters),
        'calibration_resources': trace.summary(calibration),
        'pipeline_resources': trace.summary([row['phase'] for row in trace.rows]),
        'calibration_process_cpu_seconds': cpu_seconds,
        'process_peak_rss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('upstream-root', 'data-dir', 'data-overrides', 'weight-path',
                     'val-identity-manifest', 'output-dir'):
        parser.add_argument('--' + argument, type=Path, required=argument != 'data-overrides')
    parser.add_argument('--arch', choices=REGISTRY, required=True)
    parser.add_argument('--weight-bits', type=int, choices=(2, 4), required=True)
    parser.add_argument('--expected-weight-sha', default='')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    seed_all(args.seed)
    identity = validation_manifest(args.val_identity_manifest)
    native = aimet_backend(args.upstream_root)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    archive = Archive(args.output_dir, {
        **settings, 'aimet_version': AIMET_VERSION, 'calibration_count': SAMPLES,
        'calibration_batch_size': BATCH, 'weight_rounding_batch_size': BATCH, 'weight_lr': WEIGHT_LR,
        'weight_rounding_iterations_per_layer': NATIVE_ITERATIONS, 'activation_bits': 4,
    })
    try:
        summary = run(args, archive, torch.device(args.device), native, identity)
    except BaseException as error:
        archive.finish('failed', {'error': repr(error)})
        raise
    archive.finish('completed', summary)


if __name__ == '__main__':
    main()

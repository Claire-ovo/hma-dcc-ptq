"""Run the authors' Bit-Split calibration on a fixed ImageNet training pool."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from inspect import getsource
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
import tempfile
from textwrap import dedent
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import pad

from archive_runtime import Archive, seed_all, sha256, tensor_identity
from imagenet_archive import prepare_calibration, validate
import joint_resource_trace as joint
from pretrained_state import load_weights


COMMIT = 'ed8a8eee65ac54bd32f002c107ea55352a192012'
FEATURE_IMAGES = 640
FEATURE_BATCH = 64
PATCHES_PER_LAYER = 15000
ACTIVATION_VALUES = 200000
BN_BATCHES = 201


def author_modules(source):
    revision = source / 'SOURCE_COMMIT'
    if (source / '.git').exists():
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    else:
        commit = revision.read_text().strip()
    if commit != COMMIT:
        raise ValueError('Unexpected Bit-Split source version')
    sys.path.insert(0, str(source))
    from models.quan import Quantization
    from models.resnet_quan import resnet18_quan, resnet50_quan
    sys.path.pop(0)

    # Instrument the pinned NumPy solver at its iteration boundaries.
    path = source / 'quant.py'
    text = path.read_text().replace('astype(np.int)', 'astype(np.int64)')
    anchors = {
        '        alpha = np.sum(W*q, axis=1) / np.sum(q*q, axis=1)\n':
            '        observe("fwa", alpha)\n',
        '        alpha = np.sum(W*B_sum, axis=1) / np.sum(B_sum*B_sum, axis=1)\n':
            '        observe("ofwa", alpha)\n',
        '        alpha = alpha / np.einsum("ij,ij->j", XB, XB)\n':
            '        observe("ofwa_rr", alpha)\n',
    }
    # The final anchor also occurs in the separate depthwise solver.
    for anchor, addition in anchors.items():
        if anchor not in text:
            raise ValueError('Bit-Split solver iteration boundary changed')
        text = text.replace(anchor, anchor + addition, 1)
    spec = spec_from_file_location('recorded_bit_split_quant', path)
    solver = module_from_spec(spec)
    solver.observe = lambda *_: None
    exec(compile(text, str(path), 'exec'), solver.__dict__)
    activation_source = dedent(getsource(Quantization.init_quantization))
    update = '        alpha = np.sum(x*q) / np.sum(q*q)\n'
    if activation_source.count(update) != 1:
        raise ValueError('Bit-Split activation iteration boundary changed')
    activation_source = activation_source.replace(update, update + '        observe(self, n_iter + 1, alpha)\n')
    namespace = {'np': np, 'observe': lambda module, step, scale: module.observe(step, scale)}
    exec(compile(activation_source, str(source / 'models/quan.py'), 'exec'), namespace)
    Quantization.init_quantization = namespace['init_quantization']
    return {'resnet18': resnet18_quan, 'resnet50': resnet50_quan}, Quantization, solver


def calibration_pool(args, archive):
    with tempfile.TemporaryDirectory(prefix='image_pool_', dir=archive.root) as directory:
        path = prepare_calibration(args.data_dir, 1024, args.seed, directory, args.data_overrides)
        data = torch.load(path, map_location='cpu', weights_only=True)
    archive.emit('calibration_input', {
        'count': len(data['images']), 'manifest': data['manifest'],
        'images': tensor_identity(data['images']), 'labels': tensor_identity(data['labels']),
        'sampling': data['sampling'],
    })
    return data['images']


@torch.no_grad()
def feature_batches(model, images, archive, phase, hooks):
    order = torch.randperm(len(images))[:FEATURE_IMAGES]
    archive.emit('feature_sample_order', {'phase': phase, 'pool_indices': order.tolist()})
    for number, indices in enumerate(order.split(FEATURE_BATCH)):
        hooks['offset'] = number * FEATURE_BATCH
        model(images[indices].to(next(model.parameters()).device))


@torch.no_grad()
def collect_weight_features(model, images, convolutions, archive):
    samples = {name: {} for name, _ in convolutions}
    state = {'offset': 0}

    def observe(name, conv):
        record = samples[name]

        def hook(_, arguments, output):
            height, width = output.shape[-2:]
            locations = height * width
            if 'indices' not in record:
                positions = random.sample(range(FEATURE_IMAGES * locations), PATCHES_PER_LAYER)
                indices = np.asarray(positions, dtype=np.int64)
                record.update(
                    indices=indices,
                    inputs=np.empty((len(indices), conv.in_channels, *conv.kernel_size), dtype=np.float32),
                    targets=np.empty((len(indices), conv.out_channels), dtype=np.float32),
                )
                archive.emit('weight_feature_sampling', {
                    'unit': name, 'output_spatial_shape': [height, width],
                    'flat_sample_indices': positions,
                })
            start = state['offset'] * locations
            select = np.flatnonzero((record['indices'] >= start) &
                                    (record['indices'] < start + len(output) * locations))
            selected = torch.as_tensor(record['indices'][select] - start, device=output.device)
            batch_index = selected // locations
            row = selected % locations // width
            col = selected % width
            ph, pw = conv.padding
            kh, kw = conv.kernel_size
            sh, sw = conv.stride
            patches = pad(arguments[0], (pw, pw, ph, ph)).unfold(2, kh, sh).unfold(3, kw, sw)
            record['inputs'][select] = patches.permute(0, 2, 3, 1, 4, 5)[batch_index, row, col].cpu().numpy()
            targets = output.permute(0, 2, 3, 1)[batch_index, row, col]
            if conv.bias is not None:
                targets = targets - conv.bias
            record['targets'][select] = targets.cpu().numpy()

        return hook

    handles = [layer.register_forward_hook(observe(name, layer)) for name, layer in convolutions]
    try:
        feature_batches(model, images, archive, 'weight_features', state)
    finally:
        for handle in handles:
            handle.remove()
    return samples


@torch.no_grad()
def quantize_weights(model, images, solver, archive):
    convolutions = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)]
    joint.mark('weight_feature_capture')
    features = collect_weight_features(model, images, convolutions, archive)
    joint.mark('weight_optimization')
    cpu_matrix_flops = 0
    for name, layer in [*convolutions, ('fc', model.fc)]:
        bits = 8 if name in ('conv1', 'fc') else 4
        steps = 0
        started = time.perf_counter()
        cpu_started = time.process_time()

        def observe(stage, scales):
            nonlocal steps
            steps += 1
            archive.emit('optimization_steps', {
                'unit': name, 'stage': stage, 'step': steps, 'channel_scales': scales.tolist(),
            })

        solver.observe = observe
        weights = layer.weight.detach().to('cpu', copy=True).numpy().reshape(layer.weight.shape[0], -1)
        ternary, codes, scales = solver.ofwa(weights, bits)
        covered_flops = 0
        if name in features:
            sample = features.pop(name)
            codes, scales = solver.ofwa_rr(sample['inputs'], sample['targets'], ternary, scales, bits)
            # Count the two-operand products in the native response-reconstruction loop.
            k, m = sample['targets'].shape
            n = weights.shape[1]
            covered_flops = 2 * k * n * n + 100 * (
                2 * k * n * m + 4 * k * m + (bits - 1) * (4 * k * n * m + 2 * m * n * n)
            )
            cpu_matrix_flops += covered_flops
        rounded = codes * scales[:, None]
        layer.weight.copy_(torch.from_numpy(rounded.reshape(layer.weight.shape)))
        archive.emit('weight_quantization_result', {
            'unit': name, 'weight_bits': bits, 'scale': scales.tolist(),
            'weight_mse': float(np.mean(np.square(weights - rounded))),
            'steps': steps, 'solver_wall_seconds': time.perf_counter() - started,
            'solver_process_cpu_seconds': time.process_time() - cpu_started,
            'response_reconstruction_matrix_FLOPs': covered_flops,
        })
        archive.flush()
    return cpu_matrix_flops


@torch.no_grad()
def update_bn(model, images, device, archive, phase):
    model.train()
    batches = 0
    while batches < BN_BATCHES:
        for indices in torch.randperm(len(images)).split(FEATURE_BATCH):
            model(images[indices].to(device))
            batches += 1
            archive.emit('bn_updates', {'phase': phase, 'batch': batches, 'sample_indices': indices.tolist()})
            if batches == BN_BATCHES:
                break


@torch.no_grad()
def quantize_activations(model, images, quantizer_type, archive):
    modules = [(name, layer) for name, layer in model.named_modules() if isinstance(layer, quantizer_type)]
    records = {name: (0, np.empty(0, dtype=np.float32)) for name, _ in modules}

    def observe(name):
        def hook(module, _, output):
            values = output.detach().cpu().numpy()
            values = np.abs(values).reshape(-1) if module.signed else values[values > 0]
            seen, cached = records[name]
            total = seen + len(values)
            capacity = min(total, ACTIVATION_VALUES)
            # Uniformly retain the same number of activation values as the authors' batch hook.
            keep = int(np.random.hypergeometric(seen, len(values), capacity)) if capacity < total else seen
            a = np.random.choice(cached, keep, replace=False) if keep < len(cached) else cached
            count = capacity - keep
            b = np.random.choice(values, count, replace=False) if count < len(values) else values
            records[name] = (total, np.concatenate((a, b)))
        return hook

    joint.mark('activation_feature_capture')
    handles = [module.register_forward_hook(observe(name)) for name, module in modules]
    try:
        feature_batches(model, images, archive, 'activation_features', {'offset': 0})
    finally:
        for handle in handles:
            handle.remove()
    joint.mark('activation_optimization')
    for index, (name, module) in enumerate(modules):
        module.set_bitwidth(8 if index == len(modules) - 1 else 4)
        seen, sample = records[name]
        def observe_iteration(step, scale):
            archive.emit('optimization_steps', {
                'unit': name, 'stage': 'activation_scale', 'step': step, 'scale': float(scale),
            })
        module.observe = observe_iteration
        scale = float(module.init_quantization(sample))
        module.set_scale(scale)
        archive.emit('activation_quantization_result', {
            'unit': name, 'activation_bits': module.bit_width, 'scale': scale,
            'feature_values_seen': seen, 'feature_values_sampled': len(sample),
        })


def run(args, archive, model, quantizer, solver, device, validation):
    with joint.recording(archive, device, enabled=True) as trace:
        reference = validate(model, args.data_dir, device, FEATURE_BATCH, args.workers,
                             archive, 'FP32_before', save_logits=False,
                             data_overrides=args.data_overrides, validation_identity=validation)
        joint.mark('calibration_input_preparation')
        native_phase_begin = time.process_time()
        images = calibration_pool(args, archive)
        matrix_flops = quantize_weights(model, images, solver, archive)
        joint.mark('weight_bn_update')
        update_bn(model, images, device, archive, 'after_weights')
        quantize_activations(model, images, quantizer, archive)
        joint.mark('activation_bn_update')
        update_bn(model, images, device, archive, 'after_activations')
        joint.mark('final_validation')
        cpu_seconds = time.process_time() - native_phase_begin
        final = validate(model, args.data_dir, device, FEATURE_BATCH, args.workers,
                         archive, 'quantized_final', save_logits=False,
                         data_overrides=args.data_overrides, validation_identity=validation)
    calibration = [row['phase'] for row in trace.rows if row['phase'] not in ('setup_and_fp_validation', 'final_validation')]
    return {
        'method': 'Bit-Split', 'architecture': args.arch, 'seed': args.seed, 'weight_bits': 4,
        'activation_bits': 4, 'fp32_top1': reference['top1_percent'],
        'quantized_top1': final['top1_percent'], 'validation_count': final['n'],
        'calibration_resources': trace.summary(calibration),
        'pipeline_resources': trace.summary([row['phase'] for row in trace.rows]),
        'calibration_process_cpu_seconds': cpu_seconds, 'process_peak_rss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        'numpy_response_reconstruction_matrix_FLOPs': matrix_flops,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('data-dir', 'weight-path', 'val-identity-manifest', 'output-dir', 'source'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--arch', choices=('resnet18', 'resnet50'), required=True)
    parser.add_argument('--data-overrides', type=Path)
    parser.add_argument('--expected-weight-sha', default='')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    from run_recorded_adaquant import validation_manifest

    seed_all(args.seed)
    torch.backends.cudnn.enabled = False
    factories, quantizer, solver = author_modules(args.source)
    device = torch.device(args.device)
    model = factories[args.arch]().eval()
    if args.expected_weight_sha and sha256(args.weight_path) != args.expected_weight_sha:
        raise ValueError('Bit-Split FP32 checkpoint differs from the shared reference')
    weight_identity = load_weights(model, args.weight_path)
    validation = validation_manifest(args.val_identity_manifest)
    archive = Archive(args.output_dir, {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'source_commit': COMMIT, 'calibration_count': 1024, 'feature_capture_samples': FEATURE_IMAGES,
        'batch_size': FEATURE_BATCH, 'bn_batches_per_pass': BN_BATCHES, 'checkpoint': weight_identity,
    })
    try:
        summary = run(args, archive, model.to(device), quantizer, solver, device, validation)
    except BaseException as error:
        archive.finish('failed', {'error': repr(error)})
        raise
    archive.finish('completed', summary)


if __name__ == '__main__':
    main()

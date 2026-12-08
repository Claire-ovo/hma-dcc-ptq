"""Record or independently replay the AdaQuant Table II W2A2 run."""
import argparse
import gzip
import json
import shutil
from pathlib import Path

import torch

from adaquant_model import (
    capture_float_targets, float_reference, measure_ranges, measurement_model,
    native_modules, optimization_model, optimize_cached_layers, quantized_layers,
)
from archive_runtime import Archive, atomic_json, seed_all, sha256
from imagenet_archive import validate
import joint_resource_trace as joint


CALIBRATION_PHASES = ('range_measurement', 'float_target_capture', 'layer_optimization')
INPUT_FILES = ('calibration_input.jsonl.gz', 'calibration_records.pt', 'calibration_tensor.pt')


def load_preparation(prepared, seed, samples):
    effective = json.loads((prepared / 'effective_config.json').read_bytes())
    if (effective['arch'], effective['seed'], effective['num_calibration_samples']) != ('resnet18', seed, samples):
        raise ValueError('Prepared tensor does not belong to this run')
    with gzip.open(prepared / INPUT_FILES[0], 'rt') as stream:
        identity, = map(json.loads, stream)
    canonical = json.loads((prepared.parent / 'calibration_samples.json').read_bytes())
    tensor = torch.load(prepared / INPUT_FILES[2], map_location='cpu', weights_only=True)
    selected = identity['manifest']
    if (len(selected) != samples or len({row['image_id'] for row in selected}) != samples
            or len(tensor['images']) != samples or [row['label'] for row in selected] != tensor['labels'].tolist()
            or any(row['image_id'] not in canonical for row in selected)):
        raise ValueError('Prepared calibration identity differs from the canonical manifest')
    return tensor['images']


def validation_manifest(path):
    identity = {}
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            image, label = line.rstrip('\n').split('\t')[:2]
            identity[image] = int(label)
    if len(identity) != 50000:
        raise ValueError('Expected canonical ImageNet validation manifest with 50,000 rows')
    return identity


def run(args, settings, native, archive, evaluate, device):
    bits = settings['weight_bits'], settings['activation_bits']
    if args.replay_from:
        original = args.replay_from
        config = json.loads((original / 'effective_config.json').read_bytes())
        if (config['settings'] != settings or config['arguments']['seed'] != args.seed
                or config['arguments']['smoke'] != args.smoke):
            raise ValueError('Replay does not match the original AdaQuant profile')
        names = ('quantized_final_logits.npy', 'final_quantized_checkpoint.pt')
        model = optimization_model(native, *bits)
        weights = torch.load(original / names[1], map_location='cpu', weights_only=True)
        model.load_state_dict(weights, strict=True)
        scores = evaluate(model.to(device), 'quantized_final')
        from filecmp import cmp
        if not cmp(original / names[0], archive.root / names[0], shallow=False):
            raise ValueError('Replayed quantized logits differ from the original')
        return {'method': 'AdaQuant', 'top1_percent': scores['top1_percent'],
                'full_50000': scores['full_50000'],
                'all_50000x1000_logits_bitwise_identical': scores['full_50000']}

    batch = settings['calibration_batch_size']
    with joint.recording(archive, device, enabled=device.type == 'cuda') as trace:
        images = load_preparation(args.prepared, args.seed, settings['calibration_samples'])
        if args.smoke and device.type == 'cpu':
            images = images[:4]
        elif not args.smoke:
            for name in INPUT_FILES:
                shutil.copyfile(args.prepared / name, archive.root / name)
            shutil.copyfile(args.prepared.parent / 'calibration_samples.json',
                            archive.root / 'calibration_samples.json')
        archive.emit('calibration_source_verification', {'status': 'group_canonical_verified',
                     'verified_sample_count': len(images), 'prepared_archive': str(args.prepared)})
        reference = float_reference(args.weight_path, None).to(device)
        fp32 = evaluate(reference, 'FP32_before')
        joint.mark('range_measurement')
        measured = measurement_model(reference.cpu(), native, *bits).to(device)
        del reference
        measure_ranges(measured, images, batch)
        archive.save_tensor('measured_quantizers.pt', measured.state_dict())
        model = optimization_model(native, *bits, measured).to(device)
        del measured
        layers = quantized_layers(model, native[1])
        archive.emit('adaquant_topology', {'units': [name for name, _ in layers],
                                         'weight_bits': bits[0], 'activation_bits': bits[1]})
        joint.mark('float_target_capture')
        cached = capture_float_targets(model, layers, images, batch)
        joint.mark('layer_optimization')
        steps = 2 if args.smoke else args.steps
        optimize_cached_layers(layers, cached, native[-1], settings, steps, archive.emit)
        for name in ('optimization_steps', 'optimization_rng'):
            if archive.counts.get(name) != len(layers) * steps:
                raise ValueError('Incomplete AdaQuant trace: ' + name)
        joint.mark('final_validation_and_checkpoint')
        scores = evaluate(model, 'quantized_final')
        archive.save_tensor('final_quantized_checkpoint.pt', model.state_dict())
    result = {'method': 'AdaQuant', 'top1_percent': scores['top1_percent'],
              'fp32_top1_percent': fp32['top1_percent'], 'validation_count': scores['n'],
              'main_steps': len(layers) * steps, 'calibration_count': len(images),
              'published_reference': settings['published_accuracy_reference']}
    if trace is not None:
        result['calibration_resources'] = trace.summary(CALIBRATION_PHASES)
        result['pipeline_resources'] = trace.summary(tuple(row['phase'] for row in trace.rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('settings', 'source', 'data-dir', 'val-identity-manifest', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepared', type=Path)
    mode.add_argument('--replay-from', type=Path)
    parser.add_argument('--weight-path', type=Path)
    parser.add_argument('--data-overrides', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    settings = json.loads(args.settings.read_bytes())
    device = torch.device(args.device)
    if not args.smoke and device.type != 'cuda':
        parser.error('The full Table II resource run requires a CUDA device')
    if args.steps < 1 or args.prepared and args.weight_path is None:
        parser.error('Calibration requires the shared FP32 checkpoint and positive steps')
    native = native_modules(args.source)
    identity = validation_manifest(args.val_identity_manifest)
    seed_all(args.seed)
    config = {'settings': settings, 'settings_sha256': sha256(args.settings),
              'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    archive = Archive(args.output_dir, config, Path(__file__).resolve().parent)

    def evaluate(model, phase):
        return validate(model, args.data_dir, device, settings['calibration_batch_size'],
                        args.workers, archive, phase, limit=1 if args.smoke else None,
                        data_overrides=args.data_overrides, validation_identity=identity)

    try:
        result = run(args, settings, native, archive, evaluate, device)
    except Exception as error:
        archive.finish('failed', {'exception': repr(error)})
        raise
    archive.finish('completed', result)


if __name__ == '__main__':
    main()

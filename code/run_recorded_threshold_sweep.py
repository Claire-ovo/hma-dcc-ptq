"""Run the six Figure 3 thresholds in one seeded HMA-DCC process."""
import argparse
import builtins
import copy
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import joint_resource_trace as joint
import recording_hooks
import retained_resource_metrics as resource_metrics
import retained_runtime
import main_hma as entry
from archive_runtime import Archive, atomic_json, sha256

THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8)


def verify_profile(args):
    entry.validate_experiment_args(args)
    if ((args.arch, args.n_bits_w, args.n_bits_a, args.routing_policy) != ('resnet18', 2, 2, 'hma')
            or not args.protect_head or args.prepare_only or args.discovery_only or args.routing_json):
        raise ValueError('Figure 3 uses a protected ResNet-18 W2A2 HMA route')
    if not args.train_identity_manifest or not args.val_identity_manifest:
        raise ValueError('Canonical ImageNet verification is required')


def make_quant_model(model, args, fuse):
    weight = {'n_bits': 2, 'channel_wise': True, 'scale_method': 'mse'}
    activation = {'n_bits': 2, 'channel_wise': False, 'scale_method': 'mse',
                  'leaf_param': True, 'prob': args.input_prob}
    result = entry.QuantModel(model, weight, activation, is_fusing=fuse)
    if fuse:
        result.set_first_last_layer_to_8bit()
        result.disable_network_output_quantization()
    else:
        result.set_quant_state(False, False)
    return result


def threshold_tag(value):
    return f'threshold_{value:.12g}'


def check_prepared(path, images, labels):
    expected = torch.load(path / 'calibration_tensor.pt', map_location='cpu', weights_only=True)
    if not torch.equal(expected['images'], images.cpu()) or not torch.equal(expected['labels'], labels.cpu()):
        raise ValueError('Sweep inputs differ from the preparation step')


def setup(archive, args, prepared, device, thresholds):
    with recording_hooks.recording(archive), joint.recording(archive, device, True) as trace:
        train, validation = entry.build_imagenet_data(
            data_path=args.data_dir, batch_size=args.batch_size, workers=args.workers)
        template = entry.build_model(args.arch)
        entry.load_pretrained_weights(template, args.weight_path)
        clean = copy.deepcopy(template)
        teacher = make_quant_model(copy.deepcopy(template).to(device).eval(), args, False)
        direct = copy.deepcopy(template).to(device).eval()
        fp32 = entry.validate_model(validation, direct, device)
        del direct
        images, labels = entry.get_train_samples(train, args.num_calibration_samples)
        check_prepared(prepared, images, labels)
        archive.save_tensor('calibration_tensor.pt', {'images': images, 'labels': labels})
        template = template.to(device).eval()
        diagnostic = make_quant_model(template, args, True)
        if diagnostic.model is not template:
            raise ValueError('Diagnostic model did not mutate the shared sweep template')
        recording_hooks.bind_models(diagnostic, teacher)
        entry.set_weight_quantize_params(diagnostic)
        joint.mark('phase1_curvature')
        _, details = entry.extract_hybrid_metrics(
            diagnostic, teacher, clean, images, labels,
            args.batch_size, args.hma_threshold, args.protect_head, args.hessian_samples, args.act_quant,
            return_details=True)
        del diagnostic
        torch.cuda.empty_cache()
    archive.save_tensor('post_diagnostic_template_state.pt', template.state_dict())
    archive.save_tensor('teacher_before_thresholds_state.pt', teacher.state_dict())
    atomic_json(archive.root / 'routing_metrics.json', details)
    archive.finish('completed', {'fp32_top1': fp32, 'thresholds': thresholds,
                                 'phase1_resources': trace.summary(['phase1_curvature', 'phase1_perturbation'])})
    return template, teacher, images, validation, details, fp32


def check_rng_boundary(previous, current):
    earlier = torch.load(previous, map_location='cpu', weights_only=False)
    later = torch.load(current, map_location='cpu', weights_only=False)
    a, b = earlier['numpy'], later['numpy']
    if (earlier['python'] != later['python'] or a[0] != b[0] or a[2:] != b[2:]
        or not np.array_equal(a[1], b[1]) or not torch.equal(earlier['torch_cpu'], later['torch_cpu'])
        or len(earlier['torch_cuda']) != len(later['torch_cuda'])
        or any(not torch.equal(x, y) for x, y in zip(earlier['torch_cuda'], later['torch_cuda']))):
        raise ValueError('RNG is discontinuous between the shared diagnostic and sweep points')


def run_point(args, root, template, teacher, images, validation, metrics, fp32, device, previous_rng):
    args = copy.copy(args)
    threshold = args.hma_threshold
    output = root / threshold_tag(threshold)
    args.output_dir = str(output)
    args.save_quantized_checkpoint = str(output / 'final_quantized_checkpoint.pt')
    source = Path(__file__).parent
    arc = Archive(output, vars(args), source)
    try:
        check_rng_boundary(previous_rng, output / 'rng_start.pt')
        with recording_hooks.recording(arc) as rec, joint.recording(arc, device, True) as trace:
            quant = make_quant_model(copy.deepcopy(template), args, True).to(device).eval()
            entry.set_weight_quantize_params(quant)
            recording_hooks.bind_models(quant, teacher)
            route = entry.select_routing_policy(copy.deepcopy(metrics), 'hma', threshold, args.seed)
            atomic_json(output / 'selected_route.json', route)
            resource_metrics.reset()
            builtins.GLOBAL_CALIBRATION_FLOPS = 0.0
            joint.mark('phase2_calibration')
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            entry.reconstruct_model(quant, teacher, route, images, args)
            torch.cuda.synchronize(device)
            phase2_seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device) / 1024**2
            legacy = builtins.GLOBAL_CALIBRATION_FLOPS
            joint.mark('final_validation_and_checkpoint')
            rec.validation_index = 1
            quant.set_quant_state(True, args.act_quant)
            final = entry.validate_model(validation, quant, device)
            arc.save_tensor('final_quantized_checkpoint.pt',
                            {'format': 'hma_dcc_quantized_v1', 'arch': args.arch, 'model': quant,
                             'configuration': vars(args)})
        result = {'threshold': threshold, 'quantized_top1': final, 'fp32_top1': fp32,
                  'phase2_wall_seconds': phase2_seconds, 'phase2_peak_allocated_MiB': peak,
                  'legacy_THOP_estimate_FLOPs': legacy,
                  'phase2_resource': trace.summary(['phase2_calibration']),
                  'route': route, 'unit_budgets': {unit: item['iterations']
                                                 for unit, item in resource_metrics.EVENTS.items()}}
        arc.finish('completed', result)
        del quant
        torch.cuda.empty_cache()
        return result
    except BaseException:
        import traceback
        (output / 'traceback.txt').write_text(traceback.format_exc())
        arc.finish('failed', {'threshold': threshold})
        raise


def main():
    additional = argparse.ArgumentParser(add_help=False)
    additional.add_argument('--prepared-source-run', type=Path, required=True)
    additional.add_argument('--thresholds', type=float, nargs='+', default=THRESHOLDS)
    invocation = sys.argv.copy()
    options, remaining = additional.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    args = entry.parse_args()
    sys.argv = invocation
    verify_profile(args)
    tags = {threshold_tag(value) for value in options.thresholds}
    if len(tags) != len(options.thresholds) or not all(0 <= value <= 1 for value in options.thresholds):
        additional.error('Thresholds must be distinct values between 0 and 1')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    entry.seed_all(args.seed)
    entry.hubconf.WEIGHTS_DIR = str(Path(args.weight_path).resolve().parent)
    retained_runtime.configure({
        'bn_iters': args.bn_iters, 'rounding_lr': args.rounding_lr, 'hessian_samples': args.hessian_samples,
        'hma_threshold': args.hma_threshold, 'native_arch': args.arch, 'data_overrides': args.data_overrides,
        'val_identity_manifest': args.val_identity_manifest, 'train_identity_manifest': args.train_identity_manifest,
    })
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    arc = Archive(root / 'shared_diagnostic', {**vars(args), 'prepared_source_run': str(options.prepared_source_run)},
                  Path(__file__).parent)
    try:
        template, teacher, images, validation, details, fp32 = setup(arc, args, options.prepared_source_run, device, options.thresholds)
    except BaseException:
        import traceback
        (arc.root / 'traceback.txt').write_text(traceback.format_exc())
        arc.finish('failed', {})
        raise
    results = []
    previous_rng = arc.root / 'rng_end.pt'
    for threshold in options.thresholds:
        args.hma_threshold = threshold
        results.append(run_point(args, root, template, teacher, images, validation, details, fp32, device,
                                 previous_rng))
        previous_rng = root / threshold_tag(threshold) / 'rng_end.pt'
    fields = ('threshold', 'quantized_top1', 'fp32_top1', 'phase2_wall_seconds',
              'phase2_peak_allocated_MiB', 'legacy_THOP_estimate_FLOPs')
    with (root / 'threshold_accuracy_time.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    atomic_json(root / 'sweep_summary.json', {
        'status': 'sweep_executed', 'seed': args.seed, 'threshold_order': options.thresholds, 'one_process': True,
        'reseeded_between_points': False, 'live_historical_exact_execution_not_claimed': True,
        'scope': 'current authorized inclusive W2A2 HMA settings; independent checkpoint replays still required',
        'results': results})


if __name__ == '__main__':
    main()

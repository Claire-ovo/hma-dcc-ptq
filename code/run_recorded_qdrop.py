"""Record QDrop calibration and independently replay a saved checkpoint."""
import argparse
import builtins
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import sys
import time
import traceback

CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE / 'qdrop_module_logging/qdrop/solver'), str(CODE / 'qdrop_module_logging')]

import torch
from qdrop.model import load_model
from qdrop.quantization.observer import ObserverBase
from qdrop.quantization.quantized_module import QuantizedBlock, QuantizedLayer
from qdrop.quantization.state import disable_all, enable_calibration_woquantization, enable_quantization
import main_imagenet as original
import imagenet_utils
from fold_bn import search_fold_and_remove_bn
from recon import reconstruction

from archive_runtime import Archive, restore_rng, rng_state, sha256
import joint_resource_trace as joint
from qdrop_resource_probe import dual_THOP_probe
import qdrop_recording_hooks as qdrop_audit
import qdrop_runtime
from recorded_data import CanonicalLoader, RecordedTrainingImages, RecordingLoader, save_calibration_records
from recorded_validation import validate_with_records
import recording_hooks


PAPER_TFLOPS = 72.88
CONFIGS = {
    'resnet18': 'r18', 'resnet50': 'r50', 'mobilenetv2': 'mbv2',
    'mnasnet': 'mnasnet', 'regnetx_600m': 'reg600', 'regnetx_3200m': 'reg3200',
}


def weight_identity(args):
    return getattr(args, 'expected_weight_sha', '')


CALIBRATION_PHASES = ('observer_initialization', 'joint_reconstruction')


def config_for(args):
    arch = getattr(args, 'arch', 'resnet18')
    path = CODE / 'qdrop_module_logging' / 'exp' / 'w2a4' / CONFIGS[arch] / 'config.yaml'
    cfg = imagenet_utils.parse_config(str(path))
    if cfg.model.type != arch:
        raise ValueError('QDrop architecture differs from its configuration')
    cfg.model.path = args.weight_path
    cfg.data.path = args.data_dir
    cfg.data.num_workers = args.workers
    cfg.data.batch_size = getattr(args, 'batch_size', 64)
    cfg.quant.w_qconfig.bit = getattr(args, 'weight_bits', 2)
    cfg.quant.a_qconfig.bit = getattr(args, 'activation_bits', 2)
    cfg.quant.calibrate = args.samples
    cfg.quant.recon.batch_size = cfg.data.batch_size
    cfg.quant.recon.scale_lr = getattr(args, 'activation_lr', 0.00004)
    cfg.quant.recon.iters = args.steps
    return path, cfg


def loaders(config, args, *, training):
    train, val = imagenet_utils.load_data(**config.data)
    validation = {}
    with gzip.open(args.val_identity_manifest, 'rt') as stream:
        for line in stream:
            relative, label = line.rstrip().split('\t')[:2]
            validation[relative] = int(label)
    if len(validation) != 50000 or len(val.dataset) != 50000 or len(val.dataset.classes) != 1000:
        raise ValueError('QDrop requires the complete canonical ImageNet validation split')
    if train.dataset.class_to_idx != val.dataset.class_to_idx:
        raise ValueError('ImageNet class map differs between train and validation')
    val.dataset.loader = CanonicalLoader(args.data_dir, args.data_overrides, validation)
    if not training:
        return None, val
    canonical = json.loads(Path(args.train_identity_manifest).read_text()) if args.train_identity_manifest else {}
    train.dataset.loader = CanonicalLoader(args.data_dir, args.data_overrides, canonical, strict=False)
    recorded = torch.utils.data.DataLoader(
        RecordedTrainingImages(train.dataset), batch_size=train.batch_size, sampler=train.sampler,
        num_workers=train.num_workers, pin_memory=train.pin_memory,
    )
    return RecordingLoader(recorded), val


def validate(val, model, device, phase):
    recording_hooks.ACTIVE.validation_index = {'FP32_before': 0, 'quantized_final': 1}[phase]
    return float(validate_with_records(imagenet_utils.validate_model, val, model, device))


def verify_reconstruction(root, units, steps, architecture='resnet18'):
    expected = dict.fromkeys(units, steps)
    if not units or len(units) != len(expected):
        raise ValueError('QDrop reconstruction units are empty or duplicated')
    if architecture == 'resnet18' and (len(expected) != 10 or not {'conv1', 'fc'} <= expected.keys()):
        raise ValueError('QDrop ResNet-18 stem/classifier topology differs')
    for name in ('optimization_steps', 'optimization_rng'):
        counts = Counter()
        with gzip.open(root / f'{name}.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                counts[row['unit']] += 1
                if row['step'] != counts[row['unit']]:
                    raise ValueError(f'{name} has discontinuous steps')
        if counts != expected:
            raise ValueError(f'{name} has incomplete reconstruction units')


def calibrate(args, cfg, arc, device):
    joint.mark('setup_and_fp_validation')
    train, val = loaders(cfg, args, training=True)
    data = original.get_cali_data(train, cfg.quant.calibrate)
    labels = torch.tensor([row['identity']['label'] for row in train.records], dtype=torch.long)
    if len(data) != args.samples or len(labels) != args.samples:
        raise ValueError('Incomplete native QDrop calibration sample')
    save_calibration_records(train, data, labels)
    arc.save_tensor('calibration_tensor.pt', {'images': data, 'labels': labels})
    if args.prepared_source_run:
        prepared = torch.load(Path(args.prepared_source_run) / 'calibration_tensor.pt',
                              map_location='cpu', weights_only=True)
        if not (torch.equal(data, prepared['images']) and torch.equal(labels, prepared['labels'])):
            raise ValueError('QDrop native calibration input differs from its preparation')
        arc.emit('prepared_input_identity_gate', {'status': 'passed', 'prepared_source_run': args.prepared_source_run})
    if args.prepare_only:
        return {'method': 'QDrop', 'prepared': True, 'seed': args.seed}

    model = load_model(cfg.model)
    # Preserve the native sample/model order and every RNG across the added FP reference.
    before = rng_state()
    fp_reference = copy.deepcopy(model).to(device).eval()
    fp32 = validate(val, fp_reference, device, 'FP32_before')
    del fp_reference
    restore_rng(before)
    search_fold_and_remove_bn(model)
    model = original.quantize_model(model, cfg.quant).to(device).eval()
    fp_model = copy.deepcopy(model)
    disable_all(fp_model)
    for name, module in model.named_modules():
        if isinstance(module, ObserverBase):
            module.set_name(name)
    qdrop_audit.bind(model)
    named_units = {id(module): name for name, module in model.named_modules()}
    builtins.GLOBAL_CALIBRATION_FLOPS = 0.0
    torch.cuda.synchronize(device)
    calibration_start = time.perf_counter()
    joint.mark('observer_initialization')
    with torch.no_grad():
        enable_calibration_woquantization(model, quantizer_type='act_fake_quant')
        model(data[:256].to(device))
        enable_calibration_woquantization(model, quantizer_type='weight_fake_quant')
        model(data[:2].to(device))
    joint.mark('joint_reconstruction')
    enable_quantization(model)

    probes = []
    units = []
    def observe_probe(row):
        probes.append(row)
        arc.emit('qdrop_dual_thop', {'unit': units[-1], **row})

    def walk(module, teacher):
        for name, child in module.named_children():
            fp_child = getattr(teacher, name)
            if isinstance(child, (QuantizedLayer, QuantizedBlock)):
                units.append(named_units[id(child)])
                reconstruction(model, fp_model, child, fp_child, data, cfg.quant.recon)
            else:
                walk(child, fp_child)

    with dual_THOP_probe(observe_probe):
        walk(model, fp_model)
    torch.cuda.synchronize(device)
    calibration_seconds = time.perf_counter() - calibration_start
    joint.mark('final_validation_and_checkpoint')
    if len(probes) != len(units):
        raise ValueError('QDrop did not record one dual THOP probe per unit')
    factor = 2 * 3 * cfg.quant.recon.batch_size * cfg.quant.recon.iters
    legacy = sum(row['original_THOP_MACs'] * factor for row in probes)
    supplemented = sum(row['explicit_QConv_QLinear_THOP_MACs'] * factor for row in probes)
    if legacy != builtins.GLOBAL_CALIBRATION_FLOPS:
        raise ValueError('Native QDrop cumulative FLOPs differ from recorded legacy probes')
    enable_quantization(model)
    top1 = validate(val, model, device, 'quantized_final')
    arc.save_tensor('final_quantized_checkpoint.pt', {'format': 'qdrop_quantized_v1', 'model': model})
    return {
        'method': 'QDrop', 'architecture': cfg.model.type,
        'weight_bits': cfg.quant.w_qconfig.bit, 'activation_bits': cfg.quant.a_qconfig.bit,
        'seed': args.seed, 'units': units, 'steps_per_unit': args.steps,
        'fp32_top1': fp32, 'quantized_top1': top1, 'calibration_wall_seconds': calibration_seconds,
        'legacy_THOP_estimate_FLOPs': legacy, 'explicit_QConv_QLinear_THOP_estimate_FLOPs': supplemented,
        'paper_Table_II_TFLOPs': PAPER_TFLOPS if
        (cfg.model.type, cfg.quant.w_qconfig.bit, cfg.quant.a_qconfig.bit) == ('resnet18', 2, 2) else None,
        'paper_resource_accounting_accepted': False,
    }


def replay(args, device):
    run = Path(args.run_dir)
    if json.loads((run / 'summary.json').read_text())['status'] != 'completed':
        raise ValueError('QDrop checkpoint run is incomplete')
    config = argparse.Namespace(**json.loads((run / 'effective_config.json').read_text())['arguments'])
    imagenet_utils.set_seed(config.seed)
    _, cfg = config_for(config)
    path = run / 'final_quantized_checkpoint.pt'
    arc = Archive(args.output_dir, {'parent_run': str(run), 'checkpoint_sha256': sha256(path)}, CODE)
    try:
        # Caller supplies an owned, locally generated checkpoint.
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if checkpoint['format'] != 'qdrop_quantized_v1':
            raise ValueError('Incorrect checkpoint format')
        model = checkpoint['model'].eval()
        enable_quantization(model)
        _, val = loaders(cfg, config, training=False)
        with recording_hooks.recording(arc):
            top1 = validate(val, model, device, 'quantized_final')
        before = sha256(run / 'quantized_final_logits.npy')
        after = sha256(arc.root / 'quantized_final_logits.npy')
        if before != after:
            raise ValueError('QDrop independent replay logits differ')
        arc.finish('completed', {'top1_percent': top1, 'full_50000': True,
                                  'all_50000x1000_logits_bitwise_identical': True,
                                  'original_logits_sha256': before, 'replayed_logits_sha256': after})
    except BaseException as error:
        (arc.root / 'traceback.txt').write_text(traceback.format_exc())
        arc.finish('failed', {'error_type': type(error).__name__})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    run = commands.add_parser('run')
    for option in ('data-dir', 'weight-path', 'val-identity-manifest'):
        run.add_argument('--' + option, required=True)
    run.add_argument('--data-overrides', default='')
    run.add_argument('--train-identity-manifest', default='')
    run.add_argument('--prepared-source-run', default='')
    run.add_argument('--seed', type=int, default=1005)
    run.add_argument('--workers', type=int, default=4)
    run.add_argument('--arch', choices=CONFIGS, default='resnet18')
    run.add_argument('--weight-bits', type=int, choices=(2, 4), default=2)
    run.add_argument('--activation-bits', type=int, choices=(2, 4), default=2)
    run.add_argument('--expected-weight-sha', default='')
    run.add_argument('--samples', type=int, default=1024)
    run.add_argument('--batch-size', type=int, default=64)
    run.add_argument('--steps', type=int, default=20000)
    run.add_argument('--weight-lr', type=float, default=.003)
    run.add_argument('--activation-lr', type=float, default=.00004)
    run.add_argument('--prepare-only', action='store_true')
    reload = commands.add_parser('reload')
    reload.add_argument('--run-dir', required=True)
    for command in (run, reload):
        command.add_argument('--output-dir', required=True)
        command.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.action == 'run':
        if args.expected_weight_sha and sha256(args.weight_path) != args.expected_weight_sha:
            raise ValueError('QDrop pretrained weights differ')
        if (min(args.samples, args.batch_size, args.steps, args.weight_lr, args.activation_lr) <= 0
                or args.samples % args.batch_size or args.workers < 0):
            raise ValueError('Invalid QDrop calibration hyperparameters')
        if not args.prepare_only and not (args.train_identity_manifest and args.prepared_source_run):
            raise ValueError('QDrop calibration requires canonical and preparation evidence')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('QDrop resource measurement requires CUDA')
    torch.cuda.set_device(device)
    if args.action == 'reload':
        replay(args, device)
        return
    yaml_path, cfg = config_for(args)
    imagenet_utils.set_seed(args.seed)
    qdrop_runtime.configure({'weight_lr': args.weight_lr})
    arc = Archive(args.output_dir, {
        'arguments': vars(args), 'purpose': 'engineering_pipeline',
        'recovered_yaml_sha256': sha256(yaml_path), 'effective_qdrop_config': cfg,
        'weight_sha256': weight_identity(args), 'weight_lr': args.weight_lr,
    }, CODE)
    try:
        with recording_hooks.recording(arc), qdrop_audit.recording(arc), joint.recording(arc, device, not args.prepare_only) as trace:
            result = calibrate(args, cfg, arc, device)
        if trace is not None:
            result['joint_resources'] = {
                'native_calibration_sequence': trace.summary(list(CALIBRATION_PHASES)),
                'executed_run': trace.summary([row['phase'] for row in trace.rows]),
            }
        if not args.prepare_only:
            for name in ('optimization_steps', 'optimization_rng'):
                arc.streams.pop(name).close()
            verify_reconstruction(arc.root, result['units'], args.steps, args.arch)
        arc.finish('prepared' if args.prepare_only else 'completed', result)
    except BaseException as error:
        (arc.root / 'traceback.txt').write_text(traceback.format_exc())
        arc.finish('failed', {'error_type': type(error).__name__})
        raise


if __name__ == '__main__':
    main()

"""Record the author's LAPQ max-range, Lp initialization and Powell search."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
import torchvision.models.resnet as vision_resnet

from archive_runtime import Archive, seed_all, sha256, tensor_identity
from imagenet_archive import prepare_calibration, validate
import joint_resource_trace as joint
from pretrained_state import load_weights
from run_recorded_adaquant import validation_manifest


COMMIT = '12cd3bf4b5430128483220a2521998c7a7ae9bd1'
ARCHITECTURES = {
    'resnet18': ('resnet', 'resnet18'), 'resnet50': ('resnet', 'resnet50'),
    'mobilenetv2': ('mobilenetv2', 'mobilenetv2'), 'mnasnet': ('mnasnet', 'mnasnet'),
    'regnetx_600mf': ('regnet', 'regnetx_600m'), 'regnetx_3200m': ('regnet', 'regnetx_3200m'),
}
BATCH = 64
SAMPLES = 1024


def backend(source):
    revision = source / 'SOURCE_COMMIT'
    if (source / '.git').exists():
        commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    else:
        commit = revision.read_text().strip()
    if commit != COMMIT:
        raise ValueError('Unexpected LAPQ source version')
    sys.path.insert(0, str(source))
    # TorchVision moved this helper after the original LAPQ release.
    vision_utils = ModuleType('torchvision.models.utils')
    vision_utils.load_state_dict_from_url = torch.hub.load_state_dict_from_url
    sys.modules.setdefault(vision_utils.__name__, vision_utils)
    if not hasattr(vision_resnet, 'model_urls'):
        vision_resnet.model_urls = {
            'resnet18': vision_resnet.ResNet18_Weights.IMAGENET1K_V1.url,
            'resnet50': vision_resnet.ResNet50_Weights.IMAGENET1K_V1.url,
        }
    from models.resnet import resnet
    from quantization.quantizer import ModelQuantizer
    from quantization.posttraining.module_wrapper import ActivationModuleWrapperPost, ParameterModuleWrapperPost
    sys.path.pop(0)
    return resnet, ModelQuantizer, {
        nn.Conv2d: ParameterModuleWrapperPost,
        nn.ReLU: ActivationModuleWrapperPost,
        nn.ReLU6: ActivationModuleWrapperPost,
    }


def model_for(arch, resnet, weights, device):
    if arch in ('resnet18', 'resnet50'):
        model = resnet(arch=arch, depth=int(arch[6:]), pretrained=False, dataset='imagenet')
    else:
        module_name, constructor = ARCHITECTURES[arch]
        path = Path(__file__).with_name('models') / (module_name + '.py')
        spec = spec_from_file_location('archive_lapq_' + module_name, path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        model = getattr(module, constructor)()
    load_weights(model, weights)
    return model.to(device).eval()


def calibration_pool(args, archive, device):
    with tempfile.TemporaryDirectory(prefix='image_pool_', dir=archive.root) as directory:
        path = prepare_calibration(args.data_dir, SAMPLES, args.seed, directory, args.data_overrides)
        data = torch.load(path, map_location='cpu', weights_only=True)
    archive.emit('calibration_input', {
        'count': len(data['images']), 'manifest': data['manifest'],
        'images': tensor_identity(data['images']), 'labels': tensor_identity(data['labels']),
        'sampling': data['sampling'],
    })
    return tuple(zip(data['images'].to(device).split(BATCH), data['labels'].to(device).split(BATCH)))


@torch.no_grad()
def calibration_loss(model, batches, criterion):
    # The original CnnModel averages cross entropy over complete batches.
    accumulated = torch.zeros(1, device=batches[0][0].device)
    for images, targets in batches:
        accumulated += criterion(model(images), targets)
    return float((accumulated / len(batches)).item())


def quantizer_for(model, args, quantizer, factory, estimator, p=None):
    # The author slices each activation type independently of the convolution list.
    activations = [name for name, layer in model.named_modules() if isinstance(layer, nn.ReLU)][1:-1]
    if args.arch == 'mobilenetv2':
        activations.extend([name for name, layer in model.named_modules() if isinstance(layer, nn.ReLU6)][1:-1])
    weights = [name for name, layer in model.named_modules() if isinstance(layer, nn.Conv2d)][1:-1]
    return quantizer(model, SimpleNamespace(bit_weights=args.weight_bits, bit_act=4,
                                          qtype=estimator, lp=p, bcorr_w=True),
                     weights + activations, factory)


def run(args, archive, device, native, identity):
    resnet, quantizer, factory = native
    criterion = nn.CrossEntropyLoss()
    step = 0

    def emit(stage, loss, scales, **metadata):
        nonlocal step
        step += 1
        archive.emit('optimization_steps', {
            'step': step, 'stage': stage, 'calibration_cross_entropy': loss if math.isfinite(loss) else None,
            'cross_entropy_finite': math.isfinite(loss),
            'clipping_values': [float(x) if math.isfinite(x) else None for x in scales], **metadata,
        })

    def model():
        return model_for(args.arch, resnet, args.weight_path, device)

    def evaluate(network, phase):
        return validate(network, args.data_dir, device, BATCH, args.workers, archive, phase,
                        save_logits=False, data_overrides=args.data_overrides, validation_identity=identity)

    def estimate(estimator, p=None):
        network = model()
        quant = quantizer_for(network, args, quantizer, factory, estimator, p)
        loss = calibration_loss(network, batches, criterion)
        return network, quant, loss, quant.get_clipping().cpu().numpy()

    with joint.recording(archive, device, enabled=True) as trace:
        reference = evaluate(model(), 'FP32_before')
        joint.mark('calibration_input_preparation')
        cpu_started = time.process_time()
        batches = calibration_pool(args, archive, device)

        joint.mark('max_range_initialization')
        _, _, loss, scales = estimate('max_static')
        emit('max_range', loss, scales)

        joint.mark('lp_sweep')
        p_values = np.linspace(2, 4, 10)
        losses = []
        for p in p_values:
            _, _, loss, scales = estimate('lp_norm', float(p))
            emit('lp_sample', loss, scales, p=float(p))
            losses.append(loss)
        p = float(np.poly1d(np.polyfit(p_values, losses, 2)).deriv().roots[0])
        network, quant, loss, initial = estimate('lp_norm', p)
        emit('lp_initialization', loss, initial, p=p)
        archive.emit('quantization_units', {'units': [name for name, _ in quant.quantization_wrappers]})
        joint.mark('lp_validation')
        evaluate(network, 'lp_validation')

        # Start Powell from a fresh model, as in the reference entry.
        joint.mark('powell_search_0')
        network = model()
        quant = quantizer_for(network, args, quantizer, factory, 'lp_norm', p)
        iteration = 0

        def objective(scales):
            quant.set_clipping(scales, device)
            loss = calibration_loss(network, batches, criterion)
            emit('powell_evaluation', loss, scales)
            return loss

        def callback(scales):
            nonlocal iteration
            loss = objective(scales)
            iteration += 1
            archive.emit('powell_iterations', {'iteration': iteration, 'loss': loss, 'scales': scales.tolist()})
            joint.mark(f'powell_validation_{iteration}')
            evaluate(network, f'powell_validation_{iteration}')
            joint.mark(f'powell_search_{iteration}')

        result = minimize(objective, initial, method='Powell', callback=callback,
                          options={'maxiter': 2 if args.arch == 'resnet18' else 1})
        loss = objective(result.x)
        archive.emit('powell_result', {
            'loss': loss, 'scales': result.x.tolist(), 'nfev': result.nfev, 'iterations': result.nit,
            'message': str(result.message), 'success': bool(result.success),
        })
        joint.mark('final_validation')
        cpu_seconds = time.process_time() - cpu_started
        final = evaluate(network, 'quantized_final')
    calibration = [row['phase'] for row in trace.rows if 'validation' not in row['phase']]
    return {
        'method': 'LAPQ', 'architecture': args.arch, 'seed': args.seed, 'weight_bits': args.weight_bits,
        'activation_bits': 4, 'fp32_top1': reference['top1_percent'], 'quantized_top1': final['top1_percent'],
        'validation_count': final['n'], 'optimization_record_count': step,
        'calibration_resources': trace.summary(calibration),
        'pipeline_resources': trace.summary([row['phase'] for row in trace.rows]),
        'process_cpu_seconds_before_final_validation': cpu_seconds,
        'process_peak_rss_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('source', 'data-dir', 'data-overrides', 'weight-path',
                     'val-identity-manifest', 'output-dir'):
        parser.add_argument('--' + argument, type=Path, required=argument != 'data-overrides')
    parser.add_argument('--arch', choices=ARCHITECTURES, required=True)
    parser.add_argument('--weight-bits', type=int, choices=(2, 4), required=True)
    parser.add_argument('--expected-weight-sha', default='')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.expected_weight_sha and sha256(args.weight_path) != args.expected_weight_sha:
        raise ValueError('LAPQ FP32 checkpoint differs from the shared reference')
    seed_all(args.seed)
    native = backend(args.source)
    identity = validation_manifest(args.val_identity_manifest)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    archive = Archive(args.output_dir, {
        **settings, 'source_commit': COMMIT, 'calibration_count': SAMPLES, 'batch_size': BATCH,
        'activation_bits': 4, 'weight_bias_correction': True, 'solver': 'Powell',
    })
    try:
        summary = run(args, archive, torch.device(args.device), native, identity)
    except BaseException as error:
        archive.finish('failed', {'error': repr(error)})
        raise
    archive.finish('completed', summary)


if __name__ == '__main__':
    main()

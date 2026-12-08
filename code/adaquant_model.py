"""Adapt the pinned CalibTIP ResNet-18 to the shared ImageNet weights."""
import sys
from pathlib import Path

import torch
from torchvision.models import resnet18

from archive_runtime import sha256


def native_modules(source):
    source = Path(source).resolve()
    if not (source / 'utils/adaquant.py').is_file():
        raise ValueError('The restored AdaQuant author tree is required')
    sys.path.insert(0, str(source))
    from models import resnet
    from models.modules.quantize import QConv2d, QLinear
    from utils.absorb_bn import search_absorbe_bn
    from utils.adaquant import adaquant
    from utils.layer_sensativity import search_replace_layer

    assert Path(sys.modules[resnet.__module__].__file__).resolve().is_relative_to(source)
    return resnet, (QConv2d, QLinear), search_absorbe_bn, search_replace_layer, adaquant


def quantized_layers(model, layer_types):
    return [(name, layer) for name, layer in model.named_modules()
            if isinstance(layer, layer_types)]


def set_precision(model, native, weight_bits, activation_bits):
    _, layer_types, _, switch, _ = native
    layers = quantized_layers(model, layer_types)
    names = [name for name, _ in layers]
    if len(names) != 21 or 'conv1' not in names or 'fc' not in names:
        raise ValueError('Unexpected AdaQuant ResNet-18 layer topology')
    switch(model, names, num_bits_activation=activation_bits, num_bits_weight=weight_bits)
    for name, layer in layers:
        if (layer.num_bits_weight, layer.quantize_weight.num_bits,
                layer.num_bits, layer.quantize_input.num_bits) != (
                    weight_bits, weight_bits, activation_bits, activation_bits):
            raise ValueError('Unexpected effective quantizer width: ' + name)
    return layers


def float_reference(weight_path, expected_sha):
    if expected_sha and sha256(weight_path) != expected_sha:
        raise ValueError('AdaQuant FP32 weight SHA differs from the shared reference')
    state = torch.load(weight_path, map_location='cpu', weights_only=True)
    for key in ('state_dict', 'model'):
        if key in state and isinstance(state[key], dict):
            state = state[key]
            break
    model = resnet18(weights=None)
    model.load_state_dict({name.removeprefix('module.'): tensor for name, tensor in state.items()},
                          strict=True)
    return model.eval()


def measurement_model(reference, native, weight_bits, activation_bits):
    factory, _, fold_bn, _, _ = native
    # The author shells first fold torchvision BatchNorm, then load a fresh
    # model with the author's range-measuring quantization modules.
    fold_bn(reference)
    measured = factory(depth=18, batch_norm=False, perC=True, measure=True).eval()
    retained = measured.state_dict()
    transferred = {name: tensor for name, tensor in reference.state_dict().items() if name in retained}
    model_parameters = {name for name in retained if
                        'quantize_' not in name and not name.endswith('.equ_scale')}
    if set(transferred) != model_parameters:
        raise ValueError('Author model and fused FP32 checkpoint parameters differ')
    measured.load_state_dict({**retained, **transferred}, strict=True)
    set_precision(measured, native, weight_bits, activation_bits)
    return measured


def optimization_model(native, weight_bits, activation_bits, measurement=None):
    factory, _, _, _, _ = native
    model = factory(depth=18, batch_norm=False, perC=True, measure=False).eval()
    set_precision(model, native, weight_bits, activation_bits)
    if measurement is not None:
        recorded = measurement.state_dict()
        expected = model.state_dict()
        if (set(recorded) - set(expected) != {
                name + '.num_measured' for name in recorded_module_names(measurement)
        } or not set(expected) <= set(recorded)):
            raise ValueError('Measurement and optimizer models have incompatible state')
        model.load_state_dict({name: recorded[name] for name in expected}, strict=True)
    return model


def recorded_module_names(model):
    return (name for name, module in model.named_modules() if hasattr(module, 'num_measured'))


@torch.no_grad()
def measure_ranges(model, images, batch_size):
    device = next(model.parameters()).device
    for batch in images.split(batch_size):
        model(batch.to(device))


@torch.no_grad()
def capture_float_targets(model, layers, images, batch_size):
    device = next(model.parameters()).device
    captured = {name: ([], []) for name, _ in layers}

    def record(name):
        inputs, outputs = captured[name]

        def hook(_module, arguments, result):
            inputs.append(arguments[0].detach().to('cpu', copy=True))
            outputs.append(result.detach().to('cpu', copy=True))

        return hook

    handles = []
    try:
        for name, layer in layers:
            layer.quantize = False
            handles.append(layer.register_forward_hook(record(name)))
        for batch in images.split(batch_size):
            model(batch.to(device))
    finally:
        for handle in handles:
            handle.remove()
        for _, layer in layers:
            layer.quantize = True
    if any(sum(len(x) for x in ins) != len(images) or
           sum(len(x) for x in outs) != len(images) for ins, outs in captured.values()):
        raise ValueError('AdaQuant FP32 input/output cache is incomplete')
    return captured


def optimize_cached_layers(layers, captured, optimize, settings, steps, emit):
    batch_size = settings['calibration_batch_size']
    for name, layer in layers:
        inputs, outputs = captured.pop(name)
        device = layer.weight.device
        x = torch.cat(inputs).to(device)
        y = torch.cat(outputs).to(device)
        del inputs, outputs
        # The author optimizer uses an independently sampled diagnostic subset.
        heldout = torch.randperm(len(x))[:100]
        emit('adaquant_layer_start', {'unit': name, 'sample_count': len(x),
                                    'heldout_indices': heldout.tolist(), 'steps': steps})

        def record(step, indices, loss, _layer):
            emit('optimization_steps', {'unit': name, 'step': step,
                                        'sample_indices': indices.tolist(), 'mse': loss})
            emit('optimization_rng', {'unit': name, 'step': step,
                                      'torch_cpu_state_after_step_hex':
                                          torch.get_rng_state().numpy().tobytes().hex()})

        before, after = optimize(layer, x, y, x[heldout], y[heldout], iters=steps,
                                 batch_size=batch_size, progress=False,
                                 step_callback=record, **settings['optimizer'])
        emit('adaquant_layer_end', {'unit': name, 'mse_before': before, 'mse_after': after})
        del x, y

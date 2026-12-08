"""Reproduce Figure 4 from an archived HMA-DCC checkpoint and fixed validation images."""
import argparse
from collections import Counter
import importlib
import json
from pathlib import Path
import sys


def read_json(path):
    return json.loads(path.read_text())


def extract(args):
    import torch
    import torchvision

    run = args.run / 'attempt001'
    config = read_json(run / 'effective_config.json')
    summary = read_json(run / 'summary.json')
    if (config['arch'], config['n_bits_w'], config['n_bits_a'], config['seed'], config['routing_policy']) != (
        'resnet18', 2, 2, args.model_seed, 'hma'
    ) or summary['status'] != 'completed':
        raise ValueError('Figure 4 requires the designated completed R18 W2A2 seed 1005 run')
    identity = read_json(args.inputs)
    inputs = identity['inputs']
    if (len(inputs) != 500 or len({row['image_id'] for row in inputs}) != 500
        or Counter(row['class_id'] for row in inputs) != {index: 50 for index in range(10)}):
        raise ValueError('Figure 4 canonical subset identity differs')

    code = args.code.resolve()
    sys.path.insert(0, str(code))
    import retained_runtime
    name = 'run_retained_hma' if (code / 'run_retained_hma.py').is_file() else 'main_hma'
    entry = importlib.import_module(name)
    from recorded_data import build_imagenet_data

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    entry.seed_all(config['seed'])
    retained_runtime.configure({
        'data_overrides': str(args.overrides) if args.overrides else '',
        'val_identity_manifest': str(args.validation_manifest),
    })
    _, loader = build_imagenet_data(str(args.dataset), batch_size=64, workers=0)
    data = loader.dataset
    fp = entry.build_model('resnet18')
    entry.load_pretrained_weights(fp, str(args.weights))
    fp = fp.to(device).eval()
    checkpoint = run / 'final_quantized_checkpoint.pt'
    quant = torch.load(checkpoint, map_location=device, weights_only=False)
    if quant.get('format') != 'hma_dcc_quantized_v1':
        raise ValueError('Unsupported owned checkpoint format')
    quant = quant['model'].eval()
    quant.set_quant_state(True, config['act_quant'])

    taps = {}
    def capture(name):
        def hook(_module, _args, out):
            taps[name] = out.detach().flatten(1).cpu()
        return hook

    fp_hook = fp.avgpool.register_forward_hook(capture('fp32'))
    q_hook = quant.model.avgpool.register_forward_hook(capture('w2a2'))
    args.output.mkdir(parents=True, exist_ok=False)
    rows = {'fp32': [], 'w2a2': []}
    try:
        with torch.inference_mode(), (args.output / 'per_image.jsonl').open('w') as stream:
            for record in inputs:
                index = record['index_in_validation_loader']
                image, label = data[index]
                seen = data.loader.last_identity
                if label != record['class_id'] or seen['image_id'] != record['image_id']:
                    raise ValueError('Figure 4 sampled image differs: ' + record['image_id'])
                one = image.unsqueeze(0).to(device)
                taps.clear()
                fp(one);quant(one)
                for name in rows:
                    value = taps[name]
                    if tuple(value.shape) != (1, 512) or not torch.isfinite(value).all():
                        raise ValueError('Invalid GAP embedding')
                    rows[name].append(value)
                stream.write(json.dumps(record) + '\n')
    finally:
        fp_hook.remove();q_hook.remove()
    arrays = {name: torch.cat(values) for name, values in rows.items()}
    torch.save(arrays, args.output / 'paired_gap_features.pt')
    (args.output / 'inputs.json').write_bytes(args.inputs.read_bytes())
    (args.output / 'feature_provenance.json').write_text(json.dumps({
        'run': str(args.run),
        'fp32_path': 'direct unquantized ResNet-18', 'quantized_top1': summary['quantized_top1'],
        'rows_each': 500, 'dimensions': 512, 'model_seed': args.model_seed, 'forward_batch': 1,
        'cuda': torch.version.cuda, 'torch': torch.__version__, 'torchvision': torchvision.__version__,
        'gpu': torch.cuda.get_device_name(device), 'argv': sys.argv,
    }, indent=2) + '\n')


def project(args):
    import numpy as np
    import sklearn
    from sklearn.manifold import TSNE
    import torch
    import matplotlib

    features = torch.load(args.features / 'paired_gap_features.pt', map_location='cpu', weights_only=True)
    labels = np.asarray([r['class_id'] for r in read_json(args.features / 'inputs.json')['inputs']])
    matrices = [features[name].numpy() for name in ('fp32', 'w2a2')]
    if any(a.shape != (500, 512) or not np.isfinite(a).all() for a in matrices):
        raise ValueError('Invalid paired feature matrices')
    solver = TSNE(n_components=2, random_state=args.seed, perplexity=args.perplexity)
    xy = solver.fit_transform(np.vstack(matrices)).reshape(2, 500, 2)
    if not np.isfinite(xy).all():
        raise ValueError('Nonfinite t-SNE coordinates')
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'tsne_coordinates.npz', fp32=xy[0], w2a2=xy[1], labels=labels)
    (args.output / 'projection_provenance.json').write_text(json.dumps({
        'fit': 'joint FP32 followed by W2A2',
        'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__, 'parameters': solver.get_params(),
        'iterations': int(solver.n_iter_), 'kl_divergence': float(solver.kl_divergence_),
        'argv': sys.argv,
    }, indent=2) + '\n')
    plot_coordinates(xy, labels, args.output)


def redraw(args):
    import numpy as np

    with np.load(args.coordinates) as data:
        xy = np.stack([data['fp32'], data['w2a2']])
        labels = data['labels']
    if xy.shape != (2, 500, 2) or labels.shape != (500,) or not np.isfinite(xy).all():
        raise ValueError('Invalid archived t-SNE coordinates')
    args.output.mkdir(parents=True, exist_ok=False)
    plot_coordinates(xy, labels, args.output)


def plot_coordinates(xy, labels, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), layout='constrained')
    colors = plt.get_cmap('tab10')
    for axis, values, title in zip(axes, xy, ('FP32 features', 'HMA-DCC W2A2 features')):
        for label in range(10):
            x, y = values[labels == label].T
            axis.scatter(x, y, s=10, color=colors(label), alpha=.8, label=str(label))
        axis.set(title=title, xlabel='t-SNE dimension 1', ylabel='t-SNE dimension 2', xticks=[], yticks=[])
    axes[1].legend(title='Class', bbox_to_anchor=(1.02, 1), loc='upper left')
    for extension in ('pdf', 'png'):
        figure.savefig(output / f'figure4_gap_tsne.{extension}', dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    gpu = commands.add_parser('extract')
    for flag in ('run', 'code', 'weights', 'inputs', 'dataset', 'validation-manifest', 'output'):
        gpu.add_argument('--' + flag, required=True, type=Path)
    gpu.add_argument('--overrides', type=Path)
    gpu.add_argument('--device', default='cuda:0')
    gpu.add_argument('--model-seed', type=int, default=1005)
    cpu = commands.add_parser('project')
    cpu.add_argument('--features', required=True, type=Path)
    cpu.add_argument('--output', required=True, type=Path)
    cpu.add_argument('--seed', type=int, default=42)
    cpu.add_argument('--perplexity', type=float, default=30)
    saved = commands.add_parser('redraw')
    saved.add_argument('--coordinates', required=True, type=Path)
    saved.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    {'extract': extract, 'project': project, 'redraw': redraw}[args.stage](args)


if __name__ == '__main__':
    main()

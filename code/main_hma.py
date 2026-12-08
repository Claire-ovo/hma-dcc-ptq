import joint_resource_trace as joint
# Isolated original PTQ modules with recording-only hooks and approved radar changes.
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'retained_module_logging'))
import retained_runtime
import recording_hooks
from archive_runtime import Archive
from recorded_validation import validate_with_records
from recorded_data import save_calibration_records
import main_hma_dcc as native_radar
import hubconf
import argparse
import builtins
import copy
import hashlib
import inspect
import json
import math
import os
import random
import time
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recorded_data import build_imagenet_data
from models.mnasnet import mnasnet
from models.mobilenetv2 import mobilenetv2
from models.regnet import regnetx_600m, regnetx_3200m
from models.resnet import resnet18, resnet50
from quant.block_recon import block_reconstruction
import retained_resource_metrics as resource_metrics
from quant.layer_recon import layer_reconstruction
from quant.quant_block import BaseQuantBlock
from quant.quant_layer import QuantModule
from quant.quant_model import QuantModel
from quant.set_weight_quantize_params import get_init, set_weight_quantize_params


MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "resnet18": resnet18,
    "resnet50": resnet50,
    "mobilenetv2": mobilenetv2,
    "mnasnet": mnasnet,
    "regnetx_600m": regnetx_600m,
    "regnetx_600mf": regnetx_600m,
    "regnetx_3200m": regnetx_3200m,
}


def seed_all(seed: int = 1029) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def _validate_original(val_loader, model, device, print_freq: int = 100) -> float:
    model.eval()
    top1 = AverageMeter()
    with torch.no_grad():
        for i, (images, target) in enumerate(val_loader):
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            output = model(images)
            if not torch.isfinite(output).all():
                raise FloatingPointError("Validation logits contain nonfinite values.")
            acc1, = accuracy(output, target, topk=(1,))
            top1.update(acc1.item(), images.size(0))
            if i % print_freq == 0:
                print(f"Validation [{i}/{len(val_loader)}] Acc@1 {top1.val:.3f} ({top1.avg:.3f})")
    print(f"Final Acc@1 {top1.avg:.3f}")
    return float(top1.avg)


def get_train_samples(train_loader, num_samples: int):
    train_data, targets = [], []
    # 累计真实样本数，不假设每个批次大小都相同。
    collected = 0
    for batch in train_loader:
        train_data.append(batch[0])
        targets.append(batch[1])
        collected += batch[0].size(0)
        if collected >= num_samples:
            break
    if collected < num_samples:
        raise ValueError(f"Calibration set has only {collected} samples; requested {num_samples}.")
    images, labels = torch.cat(train_data, dim=0)[:num_samples], torch.cat(targets, dim=0)[:num_samples]
    save_calibration_records(train_loader,images,labels)
    return images,labels


def build_model(arch: str) -> nn.Module:
    if arch not in MODEL_REGISTRY:
        valid = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unsupported architecture '{arch}'. Available choices: {valid}")
    return MODEL_REGISTRY[arch]()


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def strip_module_prefix(state_dict):
    clean_state_dict = {}
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        clean_state_dict[clean_key] = value
    return clean_state_dict


def load_pretrained_weights(model: nn.Module, weight_path: str) -> None:
    if not weight_path:
        raise ValueError("--weight-path is required for reproducible ImageNet evaluation.")
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    # 严格加载预训练参数，避免出现未初始化的模型权重。
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    state_dict = strip_module_prefix(extract_state_dict(checkpoint))
    if not isinstance(state_dict, dict):
        raise TypeError("The checkpoint must be a state dict or contain a state_dict/model entry.")
    model.load_state_dict(state_dict, strict=True)
    print(f"Loaded pretrained weights with strict matching from: {weight_path}")


def set_quant_state_robust(module, weight_quant: bool = False, act_quant: bool = False) -> None:
    if hasattr(module, "set_quant_state"):
        module.set_quant_state(weight_quant, act_quant)
    for child in module.children():
        set_quant_state_robust(child, weight_quant, act_quant)


def matches_head_name(full_name: str, head_name: str) -> bool:
    return full_name == head_name or full_name.endswith(f".{head_name}")


def is_fc_head(full_name: str) -> bool:
    return matches_head_name(full_name, "fc")


def is_classifier_head(full_name: str) -> bool:
    return matches_head_name(full_name, "classifier")


def should_skip_for_hma(full_name: str, protect_head: bool) -> bool:
    if is_fc_head(full_name):
        return True
    if protect_head and is_classifier_head(full_name):
        return True
    return False


def should_skip_reconstruction(full_name: str, protect_head: bool) -> bool:
    if not protect_head:
        return False
    return is_fc_head(full_name) or is_classifier_head(full_name)


def block_curvature_from_trace(trace_dict, block_name):
    # 公式(6)：取本块内卷积核的最大绝对 Hessian 迹代理值。
    # 必须使用完整层级前缀，避免 features.1 错配 features.10。
    prefix = block_name + "."
    values = [v for key, v in trace_dict.items() if key == block_name or key.startswith(prefix)]
    return max(values) if values else 0.0


def extract_hybrid_metrics(q_model,fp_model,clean_fp_model,cali_data,cali_target,batch_size,threshold,protect_head,hessian_samples,act_quant,return_details=False):
    native_arch=retained_runtime.value('native_arch','resnet18')
    route=native_radar.extract_hybrid_metrics(q_model,fp_model,cali_data,cali_target,batch_size=batch_size,arch=native_arch)
    details=recording_hooks.ACTIVE.last_radar_details
    for name,row in details.items():row['route']='Sensitive' if route[name] else 'Robust'
    return (route,details) if return_details else route


def validate_model(loader,model,device,print_freq=100):
    return validate_with_records(_validate_original,loader,model,device,print_freq)


def select_routing_policy(routing_details, policy, threshold, seed):
    # 消融接口不改变 HMA 主方法；单指标或随机路由仅用于受控对照。
    names = list(routing_details)
    if policy == "random":
        hma_count = sum(item["hma_score"] >= threshold for item in routing_details.values())
        chosen = set(random.Random(seed).sample(names, hma_count))
    else:
        chosen = set()
    selected = {}
    for name, item in routing_details.items():
        if policy == "uniform":
            sensitive = True  # Equal iteration counts must be supplied explicitly.
        elif policy == "hma":
            sensitive = item["hma_score"] >= threshold
        elif policy == "curvature":
            sensitive = item["curvature_normalized"] >= threshold
        elif policy == "perturbation":
            sensitive = item["perturbation_normalized"] >= threshold
        elif policy == "random":
            sensitive = name in chosen
        else:
            raise ValueError(f"Unknown routing policy: {policy}")
        selected[name] = sensitive
        item["selected_route"] = "Sensitive" if sensitive else "Robust"
    return selected


def reconstruct_model(
    qnn,
    fp_model,
    routing_table,
    cali_data,
    args,
):
    budgets = json.load(open(args.budget_json)) if args.budget_json else None
    actual_units = []
    expected_units = []
    def collect_units(module, prefix=""):
        for name, child in module.named_children():
            full_name = prefix + "." + name if prefix else name
            if should_skip_reconstruction(full_name, args.protect_head):
                continue
            if isinstance(child, (QuantModule, BaseQuantBlock)):
                expected_units.append(full_name)
            else:
                collect_units(child, full_name)
    collect_units(qnn)
    if budgets is not None and (set(budgets) != set(expected_units) or
            not all(type(v) is int and v > 0 for v in budgets.values())):
        raise ValueError("Budgets must cover exactly the executed reconstruction units with positive integers.")
    def recon_model_topology(cur_model: nn.Module, cur_fp_model: nn.Module, prefix=""):
        for (name, module), (_, fp_module) in zip(cur_model.named_children(), cur_fp_model.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            if should_skip_reconstruction(full_name, args.protect_head):
                print(f"[Recon] {full_name:<24} | skipped head module")
                continue

            cur_kwargs = dict(
                cali_data=cali_data,
                batch_size=args.batch_size,
                weight=args.recon_weight,
                lr=args.recon_lr,
                b_range=(args.b_start, args.b_end),
                warmup=args.warmup,
                opt_mode=args.opt_mode,
                input_prob=args.input_prob,
                keep_gpu=args.cache_device == "cuda",
                lamb_r=args.pd_lambda_denom, T=args.pd_temperature,
                bn_lr=args.bn_lr, lamb_c=args.bn_constraint,
                asym=args.asym,
                act_quant=args.act_quant,
                use_infonce=False,
                infonce_lambda=0.0,
                infonce_tau=args.infonce_tau,
            )

            # 公式(12)、(16)：敏感块用长预算数值重建，鲁棒块用短预算对比校准。
            is_sensitive = routing_table.get(full_name, True)
            if is_sensitive:
                cur_kwargs["iters"] = args.iters_sensitive
                cur_kwargs["use_infonce"] = False
                cur_kwargs["infonce_lambda"] = 0.0
            else:
                cur_kwargs["iters"] = args.iters_robust
                # gamma=0 表示完全关闭对比分支，不能仍然构建 Memory Bank。
                cur_kwargs["use_infonce"] = args.infonce_lambda > 0.0
                cur_kwargs["infonce_lambda"] = args.infonce_lambda

            if is_fc_head(full_name):
                cur_kwargs["iters"] = args.iters_robust
                cur_kwargs["use_infonce"] = False
                cur_kwargs["infonce_lambda"] = 0.0

            if isinstance(module, (QuantModule, BaseQuantBlock)):
                actual_units.append(full_name)
                if budgets is not None:
                    if full_name not in budgets or type(budgets[full_name]) is not int or budgets[full_name] <= 0:
                        raise ValueError("Missing/invalid budget for " + full_name)
                    cur_kwargs["iters"] = budgets[full_name]
                resource_metrics.CURRENT_UNIT = full_name
                status = f"ON (lambda={cur_kwargs['infonce_lambda']})" if cur_kwargs["use_infonce"] else "OFF"
                print(f"[Recon] {full_name:<24} | iters={cur_kwargs['iters']:<6} | InfoNCE={status}")

                if isinstance(module, QuantModule):
                    valid_keys = inspect.signature(layer_reconstruction).parameters.keys()
                    safe_kwargs = {key: value for key, value in cur_kwargs.items() if key in valid_keys}
                    layer_reconstruction(qnn, fp_model, module, fp_module, **safe_kwargs)
                else:
                    valid_keys = inspect.signature(block_reconstruction).parameters.keys()
                    safe_kwargs = {key: value for key, value in cur_kwargs.items() if key in valid_keys}
                    block_reconstruction(qnn, fp_model, module, fp_module, **safe_kwargs)
            else:
                recon_model_topology(module, fp_module, full_name)

    recon_model_topology(qnn, fp_model)
    if budgets is not None and set(budgets) != set(actual_units):
        raise ValueError("Budget names do not match executed reconstruction units.")


def file_sha256(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_summary(args, summary) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(
        args.output_dir,
        f"hmadcc_{args.arch}_W{args.n_bits_w}A{args.n_bits_a}_seed{args.seed}.json",
    )
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Saved summary to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="HMA-DCC ImageNet post-training quantization")
    parser.add_argument("--arch", default="resnet18", choices=sorted(MODEL_REGISTRY.keys()))
    parser.add_argument("--data-dir", required=True, help="Path to the ImageNet directory containing train/ and val/.")
    parser.add_argument("--weight-path", required=True, help="Path to the pretrained FP32 checkpoint.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated summaries.")
    parser.add_argument("--n-bits-w", default=2, type=int, help="Weight quantization bit-width.")
    parser.add_argument("--n-bits-a", default=2, type=int, help="Activation quantization bit-width.")
    parser.add_argument("--diagnostic-bitwidth-policy", choices=["target"],
                        help="Use the target precision in Phase 1, as in the recovered Table I runs.")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--num-calibration-samples", default=1024, type=int)
    parser.add_argument("--seed", default=1005, type=int)
    parser.add_argument("--hma-threshold", default=0.4, type=float, help="Hard-routing threshold for HMA scores.")
    parser.add_argument("--routing-policy", default="hma",
                        choices=["hma", "curvature", "perturbation", "random", "uniform"],
                        help="Diagnostic routing ablation; hma is the paper method.")
    parser.add_argument("--iters-sensitive", default=20000, type=int)
    parser.add_argument("--iters-robust", default=5000, type=int)
    parser.add_argument("--infonce-lambda", default=0.1, type=float)
    parser.add_argument("--infonce-tau", default=0.1, type=float)
    parser.add_argument("--hessian-samples", default=20, type=int)
    parser.add_argument("--recon-weight", default=0.01, type=float)
    parser.add_argument("--recon-lr", default=4e-5, type=float)
    parser.add_argument("--b-start", default=20, type=float)
    parser.add_argument("--b-end", default=2, type=float)
    parser.add_argument("--warmup", default=0.2, type=float)
    parser.add_argument("--opt-mode", default="mse", choices=["mse"])
    parser.add_argument("--input-prob", default=0.5, type=float)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--device", default="cuda", help="CUDA device used for calibration, e.g. cuda or cuda:0.")
    quant_group = parser.add_mutually_exclusive_group()
    quant_group.add_argument("--asym", dest="asym", action="store_true", default=True)
    quant_group.add_argument("--symmetric", dest="asym", action="store_false")
    act_group = parser.add_mutually_exclusive_group()
    act_group.add_argument("--act-quant", dest="act_quant", action="store_true", default=True)
    act_group.add_argument("--disable-act-quant", dest="act_quant", action="store_false")
    head_group = parser.add_mutually_exclusive_group()
    head_group.add_argument(
        "--protect-head", dest="protect_head", action="store_true", default=True,
        help="Skip classifier reconstruction; enabled in the paper's final ResNet-18 operating point.",
    )
    head_group.add_argument(
        "--no-protect-head", dest="protect_head", action="store_false",
        help="Head-off comparison in paper Table VII.",
    )
    parser.add_argument("--calibration-manifest", default="")
    parser.add_argument("--calibration-tensor", default="", help="Previously exported exact calibration tensor bundle.")
    parser.add_argument("--routing-json", default="", help="Exact block -> boolean route saved by discovery.")
    parser.add_argument("--budget-json", default="", help="Exact block -> positive integer iteration budget.")
    parser.add_argument("--discovery-only", action="store_true")
    parser.add_argument("--save-quantized-checkpoint", default="")
    parser.add_argument('--pd-lambda-denom',type=float,default=.2)
    parser.add_argument('--pd-temperature',type=float,default=7.)
    parser.add_argument('--bn-lr',type=float,default=.001)
    parser.add_argument('--bn-constraint',type=float,default=.02)
    parser.add_argument('--bn-iters',type=int,default=500)
    parser.add_argument('--rounding-lr',type=float,default=.003)
    parser.add_argument('--cache-device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--data-overrides',default='')
    parser.add_argument('--val-identity-manifest',default='')
    parser.add_argument('--train-identity-manifest',default='')
    parser.add_argument('--expected-weight-sha',default='')
    parser.add_argument('--purpose',choices=['paper_run','engineering_pilot'],default='paper_run')
    parser.add_argument('--prepare-only',action='store_true')
    # The short form uses the archived ResNet-18 W2A2 configuration.
    if sys.argv[1:] in (['--seed', '1005'], ['--seed', '1005', '--prepare-only']):
        root = Path(__file__).resolve().parent.parent
        data = Path(os.environ.get('IMAGENET_ROOT', root / 'data/imagenet')).resolve()
        if not all((data / split).is_dir() for split in ('train', 'val')):
            parser.error('Set IMAGENET_ROOT to the ImageNet-1K train/val parent directory')
        import time
        argv = json.loads((root / 'reproduction/inputs/r18_seed1005_command.json').read_text())['argv'][1:]
        for key, value in {
            '--data-dir': data, '--data-overrides': os.environ.get('IMAGENET_OVERRIDES', ''),
            '--weight-path': root / 'reproduction/weights/resnet18_imagenet.pth.tar',
            '--val-identity-manifest': root / 'reproduction/inputs/validation_content_group.tsv.gz',
            '--train-identity-manifest': root / 'reproduction/inputs/r18_calibration_samples.json',
            '--output-dir': root / 'outputs' / f'resnet18_w2a2_seed1005_{time.time_ns()}',
        }.items():
            argv[argv.index(key) + 1] = str(value)
        if '--prepare-only' in sys.argv:
            argv.append('--prepare-only')
        return parser.parse_args(argv)
    return parser.parse_args()


def validate_experiment_args(args):
    if args.batch_size <= 0 or args.num_calibration_samples <= 0 or args.workers < 0:
        raise ValueError("Batch/sample counts must be positive and workers nonnegative.")
    if args.n_bits_w not in {2, 4} or args.n_bits_a not in {2, 4}:
        raise ValueError("The submitted experiment matrix supports W/A bits in {2,4}.")
    if args.routing_policy == "uniform" and args.iters_sensitive != args.iters_robust:
        raise ValueError("Uniform routing requires equal branch iteration budgets.")
    if args.hessian_samples <= 0:
        raise ValueError("--hessian-samples must be positive.")
    if not (0 <= args.hma_threshold <= 1):
        raise ValueError("--hma-threshold must be between 0 and 1.")
    if not (0 <= args.input_prob <= 1):
        raise ValueError("--input-prob must be between 0 and 1.")
    if args.infonce_lambda < 0 or args.infonce_tau <= 0:
        raise ValueError("InfoNCE weight must be nonnegative and temperature positive.")
    if args.iters_sensitive <= 0 or args.iters_robust <= 0:
        raise ValueError("Reconstruction iteration counts must be positive.")
    # 论文采用非对称 W/A fake quantization，不提供未经实现的对称模式。
    if not args.asym:
        raise ValueError("--symmetric is not implemented by UniformAffineQuantizer; use --asym.")
    if not args.act_quant:
        raise ValueError("--disable-act-quant is not supported by this W2A2 reconstruction pipeline.")


def _execute(args):
    os.makedirs(args.output_dir, exist_ok=True)
    if list(__import__('pathlib').Path(args.output_dir).glob('hmadcc_*.json')) or os.path.exists(os.path.join(args.output_dir, 'discovery.json')):
        raise FileExistsError("Use a fresh output directory; existing scientific results are not overwritten.")
    pipeline_start = time.perf_counter()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("HMA-DCC calibration currently expects a CUDA device because reconstruction uses CUDA tensors.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    if device.index is not None:
        torch.cuda.set_device(device.index)

    print("HMA-DCC ImageNet PTQ")
    print(f"Architecture: {args.arch}")
    print(f"Quantization: W{args.n_bits_w}A{args.n_bits_a}")
    print(f"Calibration samples: {args.num_calibration_samples}")
    print(f"HMA hard-routing threshold: {args.hma_threshold}")
    print(f"Hessian estimation samples: {args.hessian_samples}")
    print(f"Head protection: {'enabled' if args.protect_head else 'disabled'}")

    train_loader, test_loader = build_imagenet_data(
        batch_size=args.batch_size,
        workers=args.workers,
        data_path=args.data_dir,
        calibration_manifest=args.calibration_manifest,
    )

    cnn = build_model(args.arch)
    load_pretrained_weights(cnn, args.weight_path)
    clean_fp_model = copy.deepcopy(cnn)
    fp_model_base = copy.deepcopy(cnn)
    cnn = cnn.to(device).eval()
    fp_model_base = fp_model_base.to(device).eval()

    wq_params = {"n_bits": args.n_bits_w, "channel_wise": True, "scale_method": "mse"}
    aq_params = {
        "n_bits": args.n_bits_a,
        "channel_wise": False,
        "scale_method": "mse",
        "leaf_param": True,
        "prob": args.input_prob,
    }

    fp_model = QuantModel(model=fp_model_base, weight_quant_params=wq_params, act_quant_params=aq_params, is_fusing=False)
    fp_model.set_quant_state(False, False)

    print("\n[Step 0] Evaluating the FP32 reference model")
    fp32_acc = validate_model(test_loader, fp_model, device)

    qnn = QuantModel(model=cnn, weight_quant_params=wq_params, act_quant_params=aq_params)
    # 论文 IV-A：首末层 8 bit，最终预测输出的激活量化关闭。
    qnn.set_first_last_layer_to_8bit()
    qnn.disable_network_output_quantization()

    if args.calibration_tensor:
        bundle = torch.load(args.calibration_tensor, map_location="cpu", weights_only=True)
        cali_data, cali_target = bundle["images"], bundle["labels"]
        if len(cali_data) != args.num_calibration_samples or len(cali_target) != len(cali_data):
            raise ValueError("Calibration tensor length must match the requested count.")
    else:
        cali_data, cali_target = get_train_samples(train_loader, num_samples=args.num_calibration_samples)
    tensor_path = os.path.join(args.output_dir, "calibration_tensor.pt")
    torch.save({"images": cali_data, "labels": cali_target}, tensor_path)
    calibration_identity = {
        "count": len(cali_data), "class_to_idx": train_loader.dataset.class_to_idx,
    }
    recording_hooks.bind_models(qnn,fp_model)
    if args.prepare_only:
        print('Prepared exact calibration tensors; no calibration executed',flush=True)
        return
    set_weight_quantize_params(qnn)
    if args.diagnostic_bitwidth_policy == "target":
        quantizer_widths = [
            {"module": name, "weight_bits": module.weight_quantizer.n_bits,
             "activation_bits": module.act_quantizer.n_bits,
             "activation_disabled": module.disable_act_quant}
            for name, module in qnn.named_modules() if isinstance(module, QuantModule)
        ]
        recording_hooks.ACTIVE.archive.emit("diagnostic_precision", {
            "policy": "target", "nominal_weight_bits": args.n_bits_w,
            "nominal_activation_bits": args.n_bits_a, "modules": quantizer_widths,
        })

    torch.cuda.synchronize(device)
    if joint.ACTIVE is None:
        torch.cuda.reset_peak_memory_stats(device)
    joint.mark("phase1_curvature")
    phase1_start = time.perf_counter()
    if args.routing_json:
        discovery = json.load(open(args.routing_json))
        if discovery["calibration_identity"] != calibration_identity or discovery["arch"] != args.arch:
            raise ValueError("Frozen route/input identity mismatch.")
        if discovery["weight_bits"] != args.n_bits_w or discovery["activation_bits"] != args.n_bits_a or discovery["protect_head"] != args.protect_head:
            raise ValueError("Frozen route quantization/head protocol mismatch.")
        routing_details = discovery["details"]
        routing_table = discovery["route"]
        if set(routing_table) != set(routing_details) or not all(type(v) is bool for v in routing_table.values()):
            raise ValueError("Frozen route must map every discovered block to a boolean.")
    else:
        routing_table, routing_details = extract_hybrid_metrics(
            qnn,
            fp_model,
            clean_fp_model,
            cali_data,
            cali_target,
            batch_size=args.batch_size,
            threshold=args.hma_threshold,
            protect_head=args.protect_head,
            hessian_samples=args.hessian_samples,
            act_quant=args.act_quant,
            return_details=True,
        )
        # 可选路由消融复用相同诊断结果，主方法保持 HMA Max 融合。
        routing_table = select_routing_policy(
            routing_details, args.routing_policy, args.hma_threshold, args.seed
        )
    torch.cuda.synchronize(device)
    phase1_seconds = time.perf_counter() - phase1_start
    phase1_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    joint.mark("between_phases")
    if joint.ACTIVE is not None:
        phase1_peak_mb = joint.ACTIVE.summary(["phase1_curvature", "phase1_perturbation"])["peak_allocated_MiB"]

    discovery = {"arch": args.arch, "weight_bits": args.n_bits_w, "activation_bits": args.n_bits_a,
                 "protect_head": args.protect_head, "calibration_identity": calibration_identity,
                 "route": routing_table, "details": routing_details,
                 "diagnostic_scope": "first calibration batch for Hessian and perturbation; labels used for Hessian"}
    with open(os.path.join(args.output_dir, "discovery.json"), "w") as f:
        json.dump(discovery, f, indent=2)
    if args.discovery_only:
        return
    resource_metrics.reset()
    builtins.GLOBAL_CALIBRATION_FLOPS = 0.0
    if joint.ACTIVE is None:
        torch.cuda.reset_peak_memory_stats(device)
    joint.mark("phase2_calibration")
    torch.cuda.synchronize(device)
    start_time = time.perf_counter()

    print("\n[Step 1] Running HMA-DCC block-wise calibration")
    reconstruct_model(qnn, fp_model, routing_table, cali_data, args)

    torch.cuda.synchronize(device)
    wall_clock_time = time.perf_counter() - start_time
    peak_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    total_flops = getattr(builtins, "GLOBAL_CALIBRATION_FLOPS", 0.0)

    joint.mark("final_validation_and_checkpoint")
    print("\n[Step 2] Evaluating the quantized model")
    qnn.set_quant_state(weight_quant=True, act_quant=args.act_quant)
    final_acc = validate_model(test_loader, qnn, device)

    acc_drop = fp32_acc - final_acc
    summary = {
        "arch": args.arch,
        "weight_bits": args.n_bits_w,
        "activation_bits": args.n_bits_a,
        "seed": args.seed,
        "num_calibration_samples": args.num_calibration_samples,
        "hma_threshold": args.hma_threshold,
        "routing_policy": args.routing_policy,
        "iters_sensitive": args.iters_sensitive,
        "iters_robust": args.iters_robust,
        "infonce_lambda": args.infonce_lambda,
        "infonce_tau": args.infonce_tau,
        "hessian_samples": args.hessian_samples,
        "recon_weight": args.recon_weight,
        "recon_lr": args.recon_lr,
        "b_range": [args.b_start, args.b_end],
        "warmup": args.warmup,
        "opt_mode": args.opt_mode,
        "input_prob": args.input_prob,
        "asymmetric_quantization": args.asym,
        "activation_quantization": args.act_quant,
        "protect_head": args.protect_head,
        "routing_table": routing_details,
        "actual_route": routing_table,
        "actual_unit_budgets": {k: v["iterations"] for k, v in resource_metrics.EVENTS.items()},
        "routing_sensitive_count": sum(routing_table.values()),
        "routing_robust_count": len(routing_table) - sum(routing_table.values()),
        "hessian_diagnostic_uses_labels": True,
        "fp32_top1": fp32_acc,
        "fp32_reference_definition": "original PTQ QuantModel(is_fusing=False), quantization disabled",
        "paper_fp32_display": {"resnet18":"71.01","resnet50":"76.63","mobilenetv2":"72.62","regnetx_600mf":"73.52","regnetx_600m":"73.52","regnetx_3200m":"78.46","mnasnet":"76.52"}[args.arch],
        "measured_fp32_display": f"{fp32_acc:.2f}",
        "fp32_discrepancy_handling": "user approved retaining paper and measured values separately",
        "quantized_top1": final_acc,
        "accuracy_drop": acc_drop,
        # 保留字段名；失效的 THOP 估计明确标为不可用。
        "calibration_flops": total_flops,
        "calibration_flops_scope": "retained legacy THOP estimate; known coverage gaps, not a complete actual operation count",
        "optimization_cost": resource_metrics.report(),
        "peak_memory_mb": peak_memory,
        "wall_time_seconds": wall_clock_time,
        "phase1_wall_time_seconds": phase1_seconds,
        "phase1_peak_memory_mb": phase1_peak_mb,
        "phase2_wall_time_seconds": wall_clock_time,
        "phase2_peak_memory_mb": peak_memory,
        "phase1_and_phase2_wall_time_seconds": phase1_seconds + wall_clock_time,
        "phase1_and_phase2_peak_memory_mb": max(phase1_peak_mb, peak_memory),
        "complete_pipeline_flops_measured": False,
        "calibration_identity": calibration_identity,
        "phase1_reused": bool(args.routing_json),
        "configuration": vars(args),
        "pipeline_wall_time_before_checkpoint_seconds": time.perf_counter() - pipeline_start,
        "pipeline_scope": "argument validation through final validation; excludes checkpoint serialization",
        "energy_joules": None,
        "validation_count": len(test_loader.dataset),
        "quantization_protocol": "first/last weight 8bit; penultimate activation 8bit; output activation disabled",
    }
    if args.save_quantized_checkpoint:
        checkpoint_parent = os.path.dirname(os.path.abspath(args.save_quantized_checkpoint))
        os.makedirs(checkpoint_parent, exist_ok=True)
        torch.save({"format": "hma_dcc_quantized_v1", "arch": args.arch, "model": qnn,
                    "configuration": vars(args)}, args.save_quantized_checkpoint)

    print("\n" + "=" * 72)
    print("HMA-DCC Result")
    print("-" * 72)
    print(f"FP32 Top-1          : {fp32_acc:.2f}%")
    print(f"Quantized Top-1     : {final_acc:.2f}%")
    print(f"Accuracy drop       : {acc_drop:.2f}%")
    print("Complete calibration FLOPs: unavailable; see optimization_cost for the measured operator scope")
    print(f"Peak memory         : {peak_memory:.2f} MB")
    print(f"Phase-2 wall time   : {wall_clock_time / 3600:.2f} h ({wall_clock_time:.2f} s)")
    print(f"Phase-1 wall time   : {phase1_seconds / 3600:.2f} h ({phase1_seconds:.2f} s)")
    print(f"Phase-1+2 wall time : {(phase1_seconds + wall_clock_time) / 3600:.2f} h")
    print("=" * 72 + "\n")

    save_summary(args, summary)
    return summary


def main():
    args=parse_args();validate_experiment_args(args)
    if args.purpose=='paper_run' and (args.bn_iters!=500 or args.iters_sensitive!=20000 or args.iters_robust!=5000) and not args.prepare_only:
        raise ValueError('Nondefault budgets require engineering_pilot or a reviewed explicit ablation manifest')
    if args.purpose=='paper_run' and not args.protect_head:
        raise ValueError('Head-off runs require a reviewed TableVII manifest, not a main-run alias')
    if (args.n_bits_w, args.n_bits_a) != (2, 2) and (
        args.diagnostic_bitwidth_policy != 'target' or args.routing_policy != 'hma'
        or args.routing_json or not args.train_identity_manifest
    ):
        raise ValueError('Non-W2A2 HMA requires the confirmed target-precision diagnostic and canonical inputs')
    if args.purpose=='paper_run' and args.routing_policy!='hma':raise ValueError('Ablation protocols require their own reviewed manifests')
    if args.input_prob==1.:raise ValueError('Original retained backend has no input_prob=1 branch; keep original .5 until a separately reviewed fix')
    if args.expected_weight_sha and file_sha256(args.weight_path)!=args.expected_weight_sha:raise ValueError('Pretrained weight SHA mismatch')
    if args.purpose=='paper_run' and not args.prepare_only and (not args.train_identity_manifest):raise ValueError('Formal run requires its calibration sample list')
    if not args.save_quantized_checkpoint and not args.prepare_only:args.save_quantized_checkpoint=str(Path(args.output_dir)/'final_quantized_checkpoint.pt')
    native_arch='regnetx_600m' if args.arch=='regnetx_600mf' else args.arch
    retained_runtime.configure({'bn_iters':args.bn_iters,'rounding_lr':args.rounding_lr,'hessian_samples':args.hessian_samples,'hma_threshold':args.hma_threshold,'native_arch':native_arch,'data_overrides':args.data_overrides,'val_identity_manifest':args.val_identity_manifest,'train_identity_manifest':args.train_identity_manifest})
    hubconf.WEIGHTS_DIR=str(Path(args.weight_path).resolve().parent)
    seed_all(args.seed)
    enabled=os.environ.get('HMA_JOINT_RESOURCE_TRACE')=='1'
    if enabled and (args.prepare_only or args.discovery_only or args.routing_json):
        raise ValueError('Joint resource trace requires an executed two-phase run')
    archive=Archive(args.output_dir,{**vars(args),'joint_resource_trace':enabled},Path(__file__).parent)
    try:
        with recording_hooks.recording(archive), joint.recording(archive,args.device,enabled) as trace:
            summary=_execute(args)
        if trace is not None:
            phase1=["phase1_curvature","phase1_perturbation"]
            summary["joint_resources"]={
                "phase1":trace.summary(phase1),
                "phase2":trace.summary(["phase2_calibration"]),
                "phase1_to_phase2":trace.summary([*phase1,"between_phases","phase2_calibration"]),
                "executed_run":trace.summary([row["phase"] for row in trace.rows]),
            }
        archive.finish('prepared' if args.prepare_only else 'discovered' if args.discovery_only else 'completed',summary or {'calibration_executed':False,'purpose':args.purpose})
    except BaseException as error:
        import traceback
        (archive.root/'traceback.txt').write_text(traceback.format_exc())
        archive.finish('failed',{'error_type':type(error).__name__});raise

if __name__ == '__main__':
    short = sys.argv[1:] in (['--seed', '1005'], ['--seed', '1005', '--prepare-only'])
    if short and os.environ.get('PYTHONHASHSEED') != '1005':
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, 'PYTHONHASHSEED': '1005'})
    main()

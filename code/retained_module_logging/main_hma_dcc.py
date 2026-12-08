import recording_hooks as _audit
import retained_runtime as _runtime
from approved_alignment import fp_inputs_for_diagnostic
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import random
import time
import builtins
import hubconf  # noqa: F401
import copy
import inspect

from quant.quant_layer import QuantModule
from quant.quant_block import BaseQuantBlock
from quant.quant_model import QuantModel
from quant.set_weight_quantize_params import set_weight_quantize_params, get_init
from quant.block_recon import block_reconstruction
from quant.layer_recon import layer_reconstruction
from data.imagenet import build_imagenet_data


def seed_all(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0;
        self.avg = 0;
        self.sum = 0;
        self.count = 0

    def update(self, val, n=1):
        self.val = val;
        self.sum += val * n;
        self.count += n;
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


@torch.no_grad()
def validate_model(val_loader, model, device=None, print_freq=100):
    if device is None:
        device = next(model.parameters()).device
    else:
        model.to(device)
    top1 = AverageMeter('Acc@1', ':6.2f')
    model.eval()
    for i, (images, target) in enumerate(val_loader):
        images, target = images.to(device), target.to(device)
        output = model(images)
        acc1, _ = accuracy(output, target, topk=(1, 5))
        top1.update(acc1[0], images.size(0))
        if i % print_freq == 0:
            print(f'Test: [{i}/{len(val_loader)}] Acc@1 {top1.val:.3f} ({top1.avg:.3f})')
    print(f' * Final Acc@1 {top1.avg:.3f}')
    return top1.avg


def get_train_samples(train_loader, num_samples):
    train_data, target = [], []
    for batch in train_loader:
        train_data.append(batch[0])
        target.append(batch[1])
        if len(train_data) * batch[0].size(0) >= num_samples: break
    return torch.cat(train_data, dim=0)[:num_samples], torch.cat(target, dim=0)[:num_samples]


def set_quant_state_robust(module, weight_quant=False, act_quant=False):
    if hasattr(module, 'set_quant_state'):
        module.set_quant_state(weight_quant, act_quant)
    for m in module.modules():
        if hasattr(m, 'set_quant_state'):
            m.set_quant_state(weight_quant, act_quant)


# =================================================================================================
# Phase 1: 混合度量感知雷达 (Hessian Curvature + Block-wise Zero-Shot Perturbation)
# =================================================================================================
def extract_hybrid_metrics(q_model, fp_model, cali_data, cali_target, batch_size=32, arch='resnet18'):
    device = next(fp_model.parameters()).device
    metric_dict = {}

    print("\n[=== Phase 1: 提取混合度量敏感度 (HMA-Radar) ===]")

    clean_fp_model = eval('hubconf.{}(pretrained=True)'.format(arch)).to(device).eval()
    for param in clean_fp_model.parameters():
        param.requires_grad = True

    clean_fp_model.zero_grad()
    logits = clean_fp_model(cali_data[:batch_size].to(device))
    loss = F.cross_entropy(logits, cali_target[:batch_size].to(device))

    conv_params = {}
    for name, mod in clean_fp_model.named_modules():
        if isinstance(mod, nn.Conv2d) and 'fc' not in name:
            conv_params['model.' + name] = mod.weight

    grads = torch.autograd.grad(loss, list(conv_params.values()), create_graph=True, allow_unused=True)

    used_conv_params, used_grads = {}, []
    for (name, param), g in zip(conv_params.items(), grads):
        if g is not None:
            used_conv_params[name] = param
            used_grads.append(g)

    max_iter = _runtime.value('hessian_samples',20)
    trace_dict = {name: 0.0 for name in used_conv_params.keys()}
    for i in range(max_iter):
        _audit.radar_probe_start(i)
        v = [torch.randint_like(p, high=2, device=device, dtype=torch.float32) * 2 - 1 for p in
             used_conv_params.values()]
        grad_v_prod = sum([torch.sum(g * v_i) for g, v_i in zip(used_grads, v)])
        Hvp = torch.autograd.grad(grad_v_prod, list(used_conv_params.values()), retain_graph=True, allow_unused=True)
        for idx, name in enumerate(used_conv_params.keys()):
            if Hvp[idx] is not None:
                trace_dict[name] += torch.sum(Hvp[idx] * v[idx]).item()
                _audit.radar_probe_value(name,i,Hvp[idx],v[idx])

    for name in trace_dict:
        trace_dict[name] = abs(trace_dict[name] / max_iter)

    # Release only completed temporary derivative tensors; no PTQ component removed.
    del clean_fp_model, used_grads, used_conv_params, grads, logits, loss, grad_v_prod, Hvp, v, g, conv_params
    torch.cuda.empty_cache()

    def evaluate_topology(cur_model, cur_fp_model, prefix=''):
        for (name, module), (_, fp_module) in zip(cur_model.named_children(), cur_fp_model.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if 'fc' in full_name: continue

            if isinstance(module, (BaseQuantBlock, QuantModule)):
                block_traces = [v for k, v in trace_dict.items() if k == full_name or k.startswith(full_name+'.')]
                hessian_score = max(block_traces) if block_traces else 0.0

                cached_inps = fp_inputs_for_diagnostic(fp_model, fp_module, cali_data, batch_size=batch_size, keep_gpu=True)
                cur_inp = cached_inps[:batch_size].to(device)

                with torch.no_grad():
                    fp_out = fp_module(cur_inp)

                set_quant_state_robust(module, True, True)
                with torch.no_grad():
                    _ = module(cur_inp)

                for mod in module.modules():
                    if isinstance(mod, QuantModule) and mod.weight_quantizer.delta is None:
                        mod.weight_quantizer.init_quantization_scale(mod.weight, channel_wise=True)

                with torch.no_grad():
                    q_out = module(cur_inp)

                perturb_score = F.mse_loss(q_out, fp_out).item()
                set_quant_state_robust(module, False, False)

                metric_dict[full_name] = {'hessian': hessian_score, 'perturb': perturb_score}
            else:
                evaluate_topology(module, fp_module, full_name)

    import sys
    recorder = sys.modules.get("joint_resource_trace")
    if recorder is not None:
        recorder.mark("phase1_perturbation")
    with torch.no_grad():
        evaluate_topology(q_model, fp_model)

    h_vals = [m['hessian'] for m in metric_dict.values()]
    p_vals = [m['perturb'] for m in metric_dict.values()]
    h_min, h_max = min(h_vals), max(h_vals)
    p_min, p_max = min(p_vals), max(p_vals)

    routing_table = {}
    print(f"\n{'-' * 85}")
    print(
        f"{'Block Name':<20} | {'Curvature (H)':<13} | {'Perturbation (P)':<16} | {'Hybrid Score':<12} | {'Decision'}")
    print(f"{'-' * 85}")

    for name, metrics in metric_dict.items():
        h_norm = (metrics['hessian'] - h_min) / (h_max - h_min + 1e-8)
        p_norm = (metrics['perturb'] - p_min) / (p_max - p_min + 1e-8)
        hybrid_score = max(h_norm, p_norm)

        is_sensitive = hybrid_score >= _runtime.value('hma_threshold',0.4)
        decision = "Sensitive (Fidelity)" if is_sensitive else "Robust (Semantic)"
        routing_table[name] = is_sensitive

        print(f"{name:<20} | {h_norm:<13.4f} | {p_norm:<16.4f} | {hybrid_score:<12.4f} | {decision}")

    print(f"{'-' * 85}")
    _audit.radar_result(locals())
    return routing_table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Native HMA-DCC (Using Official BRECQ Reconstructors)')
    parser.add_argument('--seed', default=1005, type=int)
    parser.add_argument('--arch', default='resnet18', type=str)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--data_path', default='/dataset/ILSVRC/Data/CLS-LOC', type=str)
    parser.add_argument('--n_bits_w', default=2, type=int)
    parser.add_argument('--n_bits_a', default=2, type=int)
    parser.add_argument('--num_samples', default=1024, type=int)

    parser.add_argument('--iters_sensitive', default=20000, type=int, help='承重墙迭代上限')
    parser.add_argument('--iters_robust', default=5000, type=int, help='盆地区迭代上限')
    parser.add_argument('--infonce_lambda', default=0.1, type=float, help='鲁棒区语义对齐权重')

    args = parser.parse_args()
    seed_all(args.seed)

    train_loader, test_loader = build_imagenet_data(batch_size=args.batch_size, workers=4, data_path=args.data_path)
    cnn = eval('hubconf.{}(pretrained=True)'.format(args.arch)).cuda().eval()
    fp_model = copy.deepcopy(cnn).cuda().eval()

    wq_params = {'n_bits': args.n_bits_w, 'channel_wise': True, 'scale_method': 'mse'}
    aq_params = {'n_bits': args.n_bits_a, 'channel_wise': False, 'scale_method': 'mse', 'leaf_param': True, 'prob': 0.5}

    fp_model = QuantModel(model=fp_model, weight_quant_params=wq_params, act_quant_params=aq_params, is_fusing=False)
    fp_model.set_quant_state(False, False)

    print("\n[=== 步骤 0: 评估全精度 (FP32) 模型先验精度 ===]")
    fp32_acc = validate_model(test_loader, fp_model)
    print(f"[-] 全精度模型基准 Top-1 精度: {fp32_acc:.2f}%")

    qnn = QuantModel(model=cnn, weight_quant_params=wq_params, act_quant_params=aq_params)
    qnn.set_first_last_layer_to_8bit()
    qnn.disable_network_output_quantization()
    cali_data, cali_target = get_train_samples(train_loader, num_samples=args.num_samples)
    set_weight_quantize_params(qnn)

    # 1. 动态雷达扫描，提取混合策略
    routing_table = extract_hybrid_metrics(qnn, fp_model, cali_data, cali_target, batch_size=args.batch_size,
                                           arch=args.arch)

    builtins.GLOBAL_CALIBRATION_FLOPS = 0.0
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    print("\n[=== Phase 2: 启动 Native HMA-DCC 动态逐块校准 ===]")


    def recon_model_topology(cur_model: nn.Module, cur_fp_model: nn.Module, prefix=''):
        for (name, module), (_, fp_module) in zip(cur_model.named_children(), cur_fp_model.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            # 【绝杀修复】：补齐了 Plan D 中所有原生需要的配置参数！
            cur_kwargs = dict(
                cali_data=cali_data,
                batch_size=args.batch_size,
                weight=0.01,
                lr=4e-5,
                b_range=(20, 2),
                warmup=0.2,
                opt_mode='mse',
                input_prob=0.5,  # <-- 解决 drop_inp 报错的核心
                keep_gpu=True,  # <-- 极大加速运算
                asym=True,
                act_quant=True,
                use_infonce=False,
                infonce_lambda=0.0,
                infonce_tau=0.1
            )

            is_sensitive = routing_table.get(full_name, True)
            if is_sensitive:
                cur_kwargs['iters'] = args.iters_sensitive
                cur_kwargs['use_infonce'] = False
                cur_kwargs['infonce_lambda'] = 0.0
            else:
                cur_kwargs['iters'] = args.iters_robust
                cur_kwargs['use_infonce'] = True
                cur_kwargs['infonce_lambda'] = args.infonce_lambda

            if 'fc' in full_name:
                cur_kwargs['iters'] = args.iters_robust
                cur_kwargs['use_infonce'] = False

            if isinstance(module, (QuantModule, BaseQuantBlock)):
                status = f"ON (λ={cur_kwargs['infonce_lambda']})" if cur_kwargs['use_infonce'] else "OFF"
                print(f"[-] Recon: {full_name:<20} | Iters: {cur_kwargs['iters']:<5} | InfoNCE: {status}")

                if isinstance(module, QuantModule):
                    valid_keys = inspect.signature(layer_reconstruction).parameters.keys()
                    safe_kwargs = {k: v for k, v in cur_kwargs.items() if k in valid_keys}
                    layer_reconstruction(qnn, fp_model, module, fp_module, **safe_kwargs)
                else:
                    valid_keys = inspect.signature(block_reconstruction).parameters.keys()
                    safe_kwargs = {k: v for k, v in cur_kwargs.items() if k in valid_keys}
                    block_reconstruction(qnn, fp_model, module, fp_module, **safe_kwargs)
            else:
                recon_model_topology(module, fp_module, full_name)


    recon_model_topology(qnn, fp_model)

    end_time = time.time()
    wall_clock_time = end_time - start_time
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    total_flops = getattr(builtins, 'GLOBAL_CALIBRATION_FLOPS', 0.0)

    print("\n[-] 全网验证: 评估量化后模型最终精度...")
    qnn.set_quant_state(weight_quant=True, act_quant=True)
    final_acc = validate_model(test_loader, qnn)

    acc_drop = fp32_acc - final_acc

    print("\n" + "=" * 65)
    print(f"最终实验结果 (Native HMA-DCC)")
    print("-" * 65)
    print(f"理论计算复杂度 (Total FLOPs): {total_flops / 1e12:.4f} TFLOPs")
    print(f"内存开销 (Peak VRAM)      : {peak_memory:.2f} MB")
    print(f"实际运行时间 (Wall Time)  : {wall_clock_time / 3600:.2f} 小时 ({wall_clock_time:.2f} 秒)")
    print("-" * 65)
    print(f"全精度模型 (FP32) 精度    : {fp32_acc:.2f}%")
    print(f"★ 混合量化后 (W2A2) 精度 : {final_acc:.2f}%")
    print(f"▼ 绝对精度损失 (Acc Drop) : {acc_drop:.2f}%")
    print("=" * 65 + "\n")
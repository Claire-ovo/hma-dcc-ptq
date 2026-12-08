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
from thop import profile

from quant.quant_layer import QuantModule
from quant.quant_block import BaseQuantBlock
from quant.quant_model import QuantModel
from quant.set_weight_quantize_params import set_weight_quantize_params
from quant.adaptive_rounding import AdaRoundQuantizer
from data.imagenet import build_imagenet_data


def seed_all(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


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
    batch_time = AverageMeter('Time', ':6.3f')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(len(val_loader), [batch_time, top1, top5], prefix='Test: ')
    model.eval()
    end = time.time()
    for i, (images, target) in enumerate(val_loader):
        images = images.to(device)
        target = target.to(device)
        output = model(images)
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        top1.update(acc1[0], images.size(0))
        top5.update(acc5[0], images.size(0))
        batch_time.update(time.time() - end)
        end = time.time()
        if i % print_freq == 0:
            progress.display(i)
    print(' * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'.format(top1=top1, top5=top5))
    return top1.avg


def get_train_samples(train_loader, num_samples):
    train_data, target = [], []
    for batch in train_loader:
        train_data.append(batch[0])
        target.append(batch[1])
        if len(train_data) * batch[0].size(0) >= num_samples:
            break
    return torch.cat(train_data, dim=0)[:num_samples], torch.cat(target, dim=0)[:num_samples]


class LinearTempDecay:
    def __init__(self, t_max: int, rel_start_decay: float = 0.2, start_b: int = 20, end_b: int = 2):
        self.t_max = t_max
        self.start_decay = rel_start_decay * t_max
        self.start_b = start_b
        self.end_b = end_b

    def __call__(self, t):
        if t < self.start_decay:
            return self.start_b
        else:
            rel_t = (t - self.start_decay) / (self.t_max - self.start_decay)
            return self.end_b + (self.start_b - self.end_b) * max(0.0, (1 - rel_t))


def global_reconstruction(qnn: QuantModel, fp_model: QuantModel, cali_data: torch.Tensor, args):
    """
    Naive One-Shot 核心优化逻辑
    """
    device = next(qnn.parameters()).device
    batch_size = args.batch_size
    iters = args.iters_w
    sz = cali_data.size(0)

    # 1. 强制开启全网络的量化状态
    qnn.set_quant_state(weight_quant=True, act_quant=True)
    fp_model.set_quant_state(weight_quant=False, act_quant=False)

    for para in qnn.parameters():
        para.requires_grad = False

    # 2. 预计算全精度模型的最终输出 (Global Static Memory)
    print("[-] 正在预计算全网络 FP32 最终输出...")
    cached_fp_outs = []
    with torch.no_grad():
        for i in range(0, sz, batch_size):
            batch = cali_data[i:i + batch_size].to(device)
            cached_fp_outs.append(fp_model(batch).cpu())
    cached_fp_outs = torch.cat(cached_fp_outs, dim=0)

    # 3. 全局参数收集 (收集整个网络所有的 alpha 和 delta)
    w_para, a_para = [], []
    print("[-] 正在收集全局量化参数...")
    for name, module in qnn.named_modules():
        # 替换权重为 AdaRoundQuantizer
        if isinstance(module, QuantModule):
            module.weight_quantizer = AdaRoundQuantizer(uaq=module.weight_quantizer,
                                                        round_mode='learned_hard_sigmoid',
                                                        weight_tensor=module.org_weight.data)
            module.weight_quantizer.soft_targets = True
            w_para.append(module.weight_quantizer.alpha)

        # 激活步长设为可学习
        if isinstance(module, (QuantModule, BaseQuantBlock)):
            if module.act_quantizer.delta is not None:
                module.act_quantizer.delta = torch.nn.Parameter(torch.tensor(module.act_quantizer.delta))
                a_para.append(module.act_quantizer.delta)
            module.act_quantizer.is_training = True

    # 4. 全局优化器
    w_opt = torch.optim.Adam(w_para, lr=args.weight_lr) if len(w_para) > 0 else None
    a_opt = torch.optim.Adam(a_para, lr=args.lr) if len(a_para) > 0 else None
    a_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(a_opt, T_max=iters, eta_min=0.) if a_opt else None

    temp_decay = LinearTempDecay(iters, rel_start_decay=args.warmup, start_b=args.b_start, end_b=args.b_end)

    # 5. FLOPs 统计
    try:
        print("[-] 正在统计理论计算复杂度 (FLOPs)...")
        with torch.no_grad():
            dummy_inp = cali_data[0:1].to(device)
            temp_qnn = copy.deepcopy(qnn)
            macs_qnn, _ = profile(temp_qnn, inputs=(dummy_inp,), verbose=False)
            del temp_qnn

            # 单次迭代开销：量化网络前向(1次) + 量化网络反向(按前向2倍算)
            flops_per_sample_per_iter = (macs_qnn * 3) * 2
            total_flops = flops_per_sample_per_iter * batch_size * iters
            builtins.GLOBAL_CALIBRATION_FLOPS = total_flops
    except Exception as e:
        print(f"[警告] FLOPs 统计跳过或出错: {e}")

    # 6. 全局 One-Shot 优化循环
    print(f"[-] 开始全局 One-Shot 联合优化 ({iters} Iterations)...")
    for i in range(iters):
        idx = torch.randint(0, sz, (batch_size,))
        cur_inp = cali_data[idx].to(device)
        fp_out = cached_fp_outs[idx].to(device)

        if w_opt: w_opt.zero_grad()
        if a_opt: a_opt.zero_grad()

        # 端到端前向传播
        q_out = qnn(cur_inp)

        # 核心：网络末端全局 MSE 损失
        rec_loss = F.mse_loss(q_out, fp_out)

        # 全局 AdaRound 正则化惩罚
        b = temp_decay(i)
        round_loss = 0
        if b > 0:
            for module in qnn.modules():
                if isinstance(module, QuantModule):
                    round_vals = module.weight_quantizer.get_soft_targets()
                    round_loss += args.weight * (1 - ((round_vals - .5).abs() * 2).pow(b)).sum()

        loss = rec_loss + round_loss

        if i % args.log_interval == 0:
            print(
                f'Iter {i}/{iters} | Total Loss: {loss.item():.9g} (MSE: {rec_loss.item():.9g}, Round: {round_loss if isinstance(round_loss, int) else round_loss.item():.9g}) | b={b:.9g}')

        loss.backward()
        if w_opt: w_opt.step()
        if a_opt: a_opt.step()
        if a_scheduler: a_scheduler.step()

    torch.cuda.empty_cache()

    # 恢复状态
    for module in qnn.modules():
        if isinstance(module, QuantModule):
            module.weight_quantizer.soft_targets = False
        if isinstance(module, (QuantModule, BaseQuantBlock)):
            module.act_quantizer.is_training = False
            module.trained = True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Naive One-Shot PTQ',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--seed', default=1005, type=int)
    parser.add_argument('--arch', default='resnet18', type=str)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--data_path', default='/dataset/ILSVRC/Data/CLS-LOC', type=str)
    parser.add_argument('--n_bits_w', default=2, type=int)
    parser.add_argument('--channel_wise', default=True)
    parser.add_argument('--n_bits_a', default=2, type=int)
    parser.add_argument('--disable_8bit_head_stem', action='store_true')
    parser.add_argument('--num_samples', default=1024, type=int)
    parser.add_argument('--iters_w', default=20000, type=int)
    parser.add_argument('--weight', default=0.01, type=float)
    parser.add_argument('--b_start', default=20, type=int)
    parser.add_argument('--b_end', default=2, type=int)
    parser.add_argument('--warmup', default=0.2, type=float)
    parser.add_argument('--lr', default=4e-5, type=float)
    parser.add_argument('--weight_lr', default=3e-3, type=float)
    parser.add_argument('--log_interval', default=500, type=int)
    parser.add_argument('--init_wmode', default='mse', type=str)
    parser.add_argument('--init_amode', default='mse', type=str)
    parser.add_argument('--prob', default=0.5, type=float)

    args = parser.parse_args()
    seed_all(args.seed)

    train_loader, test_loader = build_imagenet_data(batch_size=args.batch_size, workers=args.workers,
                                                    data_path=args.data_path)

    # 加载模型
    cnn = getattr(hubconf, args.arch)(pretrained=True)
    cnn.cuda().eval()
    fp_model = copy.deepcopy(cnn).cuda().eval()

    wq_params = {'n_bits': args.n_bits_w, 'channel_wise': args.channel_wise, 'scale_method': args.init_wmode}
    aq_params = {'n_bits': args.n_bits_a, 'channel_wise': False, 'scale_method': args.init_amode, 'leaf_param': True,
                 'prob': args.prob}

    fp_model = QuantModel(model=fp_model, weight_quant_params=wq_params, act_quant_params=aq_params, is_fusing=False)
    fp_model.cuda().eval()
    fp_model.set_quant_state(False, False)

    qnn = QuantModel(model=cnn, weight_quant_params=wq_params, act_quant_params=aq_params)
    qnn.cuda().eval()

    if not args.disable_8bit_head_stem:
        qnn.set_first_last_layer_to_8bit()
    qnn.disable_network_output_quantization()

    cali_data, _ = get_train_samples(train_loader, num_samples=args.num_samples)

    set_weight_quantize_params(qnn)

    # ================= 性能评估初始化 =================
    builtins.GLOBAL_CALIBRATION_FLOPS = 0.0
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    print("\n[-] 实验方法: Naive One-Shot PTQ (End-to-End MSE)")
    print("[-] 预设: 预期极快，但 W2A2 精度极低 (流形坍塌)")

    # 核心：执行全局一次性校准
    global_reconstruction(qnn, fp_model, cali_data, args)

    # ================= 性能评估结算 =================
    end_time = time.time()
    wall_clock_time = end_time - start_time
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    total_flops = getattr(builtins, 'GLOBAL_CALIBRATION_FLOPS', 0.0)

    qnn.set_quant_state(weight_quant=True, act_quant=True)

    print("\n[-] 正在评估量化后(PTQ)模型最终精度...")
    final_acc = validate_model(test_loader, qnn)

    print("\n" + "=" * 60)
    print("最终实验结果及性能统计 (Naive One-Shot)")
    print("=" * 60)
    print(f"数据集: ImageNet (ILSVRC2012)")
    print(f"模型: {args.arch} | 量化配置: W{args.n_bits_w}A{args.n_bits_a}")
    print("-" * 60)
    print(f"理论计算复杂度 (Total FLOPs): {total_flops / 1e12:.4f} TFLOPs")
    print(f"内存开销 (Peak VRAM): {peak_memory:.2f} MB")
    print(f"实际运行时间 (Wall-clock Time): {wall_clock_time / 3600:.2f} 小时 ({wall_clock_time:.2f} 秒)")
    print("-" * 60)
    print(f"量化模型精度: Top-1={final_acc:.2f}%")
    print("=" * 60 + "\n")
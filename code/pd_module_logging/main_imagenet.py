import numpy as np
import torch
import torch.nn as nn
import argparse
import os
import random
import time
import builtins  # 用于存储全局 FLOPs
import hubconf  # noqa: F401
import copy
from quant import (
    block_reconstruction,
    layer_reconstruction,
    BaseQuantBlock,
    QuantModule,
    QuantModel,
    set_weight_quantize_params,
)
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
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, top1, top5],
        prefix='Test: ')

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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='running parameters',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--seed', default=1005, type=int)
    # [修复1] 扩充网络架构白名单
    parser.add_argument('--arch', default='resnet18', type=str,
                        choices=['resnet18', 'resnet50', 'mobilenetv2', 'mnasnet', 'regnetx_600m', 'regnetx_3200m'])
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--workers', default=4, type=int)
    parser.add_argument('--data_path', default='/datasets-to-imagenet', type=str)

    parser.add_argument('--n_bits_w', default=4, type=int)
    parser.add_argument('--channel_wise', default=True)
    parser.add_argument('--n_bits_a', default=4, type=int)
    parser.add_argument('--disable_8bit_head_stem', action='store_true')

    parser.add_argument('--num_samples', default=1024, type=int)
    parser.add_argument('--iters_w', default=20000, type=int)
    parser.add_argument('--weight', default=0.01, type=float)
    parser.add_argument('--keep_cpu', action='store_true')

    parser.add_argument('--b_start', default=20, type=int)
    parser.add_argument('--b_end', default=2, type=int)
    parser.add_argument('--warmup', default=0.2, type=float)

    parser.add_argument('--lr', default=4e-5, type=float)

    parser.add_argument('--init_wmode', default='mse', type=str, choices=['minmax', 'mse', 'minmax_scale'])
    parser.add_argument('--init_amode', default='mse', type=str, choices=['minmax', 'mse', 'minmax_scale'])

    parser.add_argument('--prob', default=0.5, type=float)
    parser.add_argument('--input_prob', default=0.5, type=float)
    parser.add_argument('--lamb_r', default=0.1, type=float)
    parser.add_argument('--T', default=4.0, type=float)
    parser.add_argument('--bn_lr', default=1e-3, type=float)
    parser.add_argument('--lamb_c', default=0.02, type=float)
    args = parser.parse_args()

    seed_all(args.seed)

    train_loader, test_loader = build_imagenet_data(batch_size=args.batch_size, workers=args.workers,
                                                    data_path=args.data_path)

    # [修复2] 优先加载本地权重，防止下载失败
    weight_dir = 'weights'
    weight_path = os.path.join(weight_dir, f'{args.arch}_imagenet.pth.tar')

    cnn = eval('hubconf.{}(pretrained=False)'.format(args.arch))
    if os.path.exists(weight_path):
        checkpoint = torch.load(weight_path, map_location='cpu')
        cnn.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
        print(f"[-] 成功加载本地权重: {weight_path}")
    else:
        cnn = eval('hubconf.{}(pretrained=True)'.format(args.arch))
        print("[-] 未找到本地权重，已通过 hub 下载")

    cnn.cuda()
    cnn.eval()
    fp_model = copy.deepcopy(cnn)
    fp_model.cuda()
    fp_model.eval()

    wq_params = {'n_bits': args.n_bits_w, 'channel_wise': args.channel_wise, 'scale_method': args.init_wmode}
    aq_params = {'n_bits': args.n_bits_a, 'channel_wise': False, 'scale_method': args.init_amode, 'leaf_param': True,
                 'prob': args.prob}

    # 这是原版极其关键的封装代码，不要动
    fp_model = QuantModel(model=fp_model, weight_quant_params=wq_params, act_quant_params=aq_params, is_fusing=False)
    fp_model.cuda()
    fp_model.eval()
    fp_model.set_quant_state(False, False)

    qnn = QuantModel(model=cnn, weight_quant_params=wq_params, act_quant_params=aq_params)
    qnn.cuda()
    qnn.eval()
    if not args.disable_8bit_head_stem:
        print('Setting the first and the last layer to 8-bit')
        qnn.set_first_last_layer_to_8bit()

    qnn.disable_network_output_quantization()
    print('the quantized model is below!')
    print(qnn)

    cali_data, cali_target = get_train_samples(train_loader, num_samples=args.num_samples)
    device = next(qnn.parameters()).device

    kwargs = dict(cali_data=cali_data, iters=args.iters_w, weight=args.weight,
                  b_range=(args.b_start, args.b_end), warmup=args.warmup, opt_mode='mse',
                  lr=args.lr, input_prob=args.input_prob, keep_gpu=not args.keep_cpu,
                  lamb_r=args.lamb_r, T=args.T, bn_lr=args.bn_lr, lamb_c=args.lamb_c)

    set_weight_quantize_params(qnn)


    def set_weight_act_quantize_params(module, fp_module):
        if isinstance(module, QuantModule):
            layer_reconstruction(qnn, fp_model, module, fp_module, **kwargs)
        elif isinstance(module, BaseQuantBlock):
            block_reconstruction(qnn, fp_model, module, fp_module, **kwargs)
        else:
            raise NotImplementedError


    def recon_model(model: nn.Module, fp_model: nn.Module):
        for (name, module), (_, fp_module) in zip(model.named_children(), fp_model.named_children()):
            if isinstance(module, QuantModule):
                print('Reconstruction for layer {}'.format(name))
                set_weight_act_quantize_params(module, fp_module)
            elif isinstance(module, BaseQuantBlock):
                print('Reconstruction for block {}'.format(name))
                set_weight_act_quantize_params(module, fp_module)
            else:
                recon_model(module, fp_module)


    # 初始化统计环境
    builtins.GLOBAL_CALIBRATION_FLOPS = 0.0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    print("\n[-] 开始执行 PD-Quant 量化校准...")
    recon_model(qnn, fp_model)

    end_time = time.time()
    wall_clock_time = end_time - start_time
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    total_flops = getattr(builtins, 'GLOBAL_CALIBRATION_FLOPS', 0.0)

    qnn.set_quant_state(weight_quant=True, act_quant=True)

    print("\n[-] 正在评估全精度(FP32)模型基准精度...")
    fp_model.set_quant_state(weight_quant=False, act_quant=False)
    fp_acc = validate_model(test_loader, fp_model)

    print("[-] 正在评估量化后(PTQ)模型最终精度...")
    final_acc = validate_model(test_loader, qnn)

    # [修复3] 强制解包 Tensor 防止报错
    if isinstance(fp_acc, torch.Tensor): fp_acc = fp_acc.item()
    if isinstance(final_acc, torch.Tensor): final_acc = final_acc.item()

    print("\n" + "=" * 65)
    print("最终实验结果 (PD-Quant 真实开销统计)")
    print("-" * 65)
    print(f"理论计算复杂度 (Total FLOPs): {total_flops / 1e12:.4f} TFLOPs")
    print(f"内存开销 (Peak VRAM)      : {peak_memory:.2f} MB")
    print(f"实际运行时间 (Wall Time)  : {wall_clock_time / 3600:.2f} 小时 ({wall_clock_time:.2f} 秒)")
    print("-" * 65)
    print(f"全精度模型 (FP32) 精度    : {fp_acc:.2f}%")
    # [修复4] 动态位宽显示
    print(f"★ 量化后模型 (W{args.n_bits_w}A{args.n_bits_a}) 精度 : {final_acc:.2f}%")
    if fp_acc > 0:
        print(f"▼ 绝对精度损失 (Acc Drop) : {fp_acc - final_acc:.2f}%")
    print("=" * 65 + "\n")
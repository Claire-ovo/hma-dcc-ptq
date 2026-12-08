import brecq_runtime as _brecq_config
import brecq_recording_hooks as _brecq_audit
import torch
import linklink as link
from quant.quant_layer import QuantModule, StraightThrough, lp_loss
from quant.quant_model import QuantModel
from quant.block_recon import LinearTempDecay
from quant.adaptive_rounding import AdaRoundQuantizer
from quant.data_utils import save_grad_data, save_inp_oup_data


def layer_reconstruction(model: QuantModel, layer: QuantModule, cali_data: torch.Tensor,
                         batch_size: int = 32, iters: int = 20000, weight: float = 0.001, opt_mode: str = 'mse',
                         asym: bool = False, include_act_func: bool = True, b_range: tuple = (20, 2),
                         warmup: float = 0.0, act_quant: bool = False, lr: float = 4e-5, p: float = 2.0,
                         multi_gpu: bool = False):
    _brecq_audit.enter(locals())
    model.set_quant_state(False, False)
    layer.set_quant_state(True, act_quant)
    round_mode = 'learned_hard_sigmoid'

    if not include_act_func:
        org_act_func = layer.activation_function
        layer.activation_function = StraightThrough()

    if not act_quant:
        layer.weight_quantizer = AdaRoundQuantizer(uaq=layer.weight_quantizer, round_mode=round_mode,
                                                   weight_tensor=layer.org_weight.data)
        layer.weight_quantizer.soft_targets = True

        opt_params = [layer.weight_quantizer.alpha]
        optimizer = torch.optim.Adam(opt_params, lr=_brecq_config.value('weight_lr',0.001))
        scheduler = None
    else:
        opt_params = [layer.act_quantizer.delta]
        optimizer = torch.optim.Adam(opt_params, lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=0.)

    loss_mode = 'none' if act_quant else 'relaxation'
    rec_loss = opt_mode

    loss_func = LossFunction(layer, round_loss=loss_mode, weight=weight,
                             max_count=iters, rec_loss=rec_loss, b_range=b_range,
                             decay_start=0, warmup=warmup, p=p)

    cached_inps, cached_outs = save_inp_oup_data(model, layer, cali_data, asym, act_quant, batch_size)
    if opt_mode != 'mse':
        cached_grads = save_grad_data(model, layer, cali_data, act_quant, batch_size=batch_size)
    else:
        cached_grads = None
    device = 'cuda'

    # =========================================================
    # [修正]：脱离 thop，使用底层张量维度精确测算 MACs
    # =========================================================
    try:
        import builtins
        import math

        with torch.no_grad():
            macs_local = 0.0

            # 定义前向传播钩子，动态截获特征图尺寸
            def compute_macs(module, inp, out):
                if hasattr(module, 'org_weight'):
                    # MACs = 权重参数总数 (C_out * C_in * K_h * K_w) * 输出特征图的面积 (H_out * W_out)
                    spatial_area = math.prod(out.shape[2:]) if len(out.shape) > 2 else 1
                    module.__macs__ = module.org_weight.numel() * spatial_area

            hooks = []
            # 遍历并注册钩子到所有 QuantModule
            for m in layer.modules():
                if type(m).__name__ == 'QuantModule':
                    hooks.append(m.register_forward_hook(compute_macs))

            # 执行一次单样本的纯净 FP32 前向传播以触发钩子
            dummy_inp = cached_inps[0:1].to(device)
            layer.set_quant_state(False, False)
            _ = layer(dummy_inp)
            layer.set_quant_state(True, act_quant)

            # 累加局部模块内所有的 MACs
            for m in layer.modules():
                if type(m).__name__ == 'QuantModule':
                    macs_local += getattr(m, '__macs__', 0.0)

            # 清理钩子，防止内存泄漏
            for h in hooks:
                h.remove()

            # BRECQ 仅在局部计算误差。前向传播 1 次，反向估算 2 次，共 3 倍开销。
            # macs_local 是一张图像的计算量，乘以 batch_size 得到单次迭代开销。
            flops_local_iter = macs_local * 3 * batch_size
            current_stage_flops = flops_local_iter * iters

            if hasattr(builtins, 'GLOBAL_CALIBRATION_FLOPS'):
                builtins.GLOBAL_CALIBRATION_FLOPS += current_stage_flops

            print(
                f"    [FLOPs 统计] 局部单样本 MACs: {macs_local / 1e6:.2f}M | 阶段计入: {current_stage_flops / 1e12:.4f} TFLOPs")

    except Exception as e:
        print(f"FLOPs 统计警告: {e}")

    _brecq_audit.caches(locals())
    for i in range(iters):
        _brecq_audit.step_start(locals())
        idx = torch.randperm(cached_inps.size(0))[:batch_size]
        cur_inp = cached_inps[idx]
        cur_out = cached_outs[idx]
        cur_grad = cached_grads[idx] if opt_mode != 'mse' else None

        optimizer.zero_grad()
        out_quant = layer(cur_inp)

        err = loss_func(out_quant, cur_out, cur_grad)
        err.backward(retain_graph=True)
        if multi_gpu:
            for p in opt_params:
                link.allreduce(p.grad)
        optimizer.step()
        if scheduler:
            scheduler.step()
        _brecq_audit.step_end(locals())

    torch.cuda.empty_cache()

    layer.weight_quantizer.soft_targets = False

    if not include_act_func:
        layer.activation_function = org_act_func
    _brecq_audit.complete(locals())


class LossFunction:
    def __init__(self,
                 layer: QuantModule,
                 round_loss: str = 'relaxation',
                 weight: float = 1.,
                 rec_loss: str = 'mse',
                 max_count: int = 2000,
                 b_range: tuple = (10, 2),
                 decay_start: float = 0.0,
                 warmup: float = 0.0,
                 p: float = 2.):

        self.layer = layer
        self.round_loss = round_loss
        self.weight = weight
        self.rec_loss = rec_loss
        self.loss_start = max_count * warmup
        self.p = p

        self.temp_decay = LinearTempDecay(max_count, rel_start_decay=warmup + (1 - warmup) * decay_start,
                                          start_b=b_range[0], end_b=b_range[1])
        self.count = 0

    def __call__(self, pred, tgt, grad=None):
        self.count += 1
        if self.rec_loss == 'mse':
            rec_loss = lp_loss(pred, tgt, p=self.p)
        elif self.rec_loss == 'fisher_diag':
            rec_loss = ((pred - tgt).pow(2) * grad.pow(2)).sum(1).mean()
        elif self.rec_loss == 'fisher_full':
            a = (pred - tgt).abs()
            grad = grad.abs()
            batch_dotprod = torch.sum(a * grad, (1, 2, 3)).view(-1, 1, 1, 1)
            rec_loss = (batch_dotprod * a * grad).mean() / 100
        else:
            raise ValueError('Not supported reconstruction loss function: {}'.format(self.rec_loss))

        b = self.temp_decay(self.count)
        if self.count < self.loss_start or self.round_loss == 'none':
            b = round_loss = 0
        elif self.round_loss == 'relaxation':
            round_loss = 0
            round_vals = self.layer.weight_quantizer.get_soft_targets()
            round_loss += self.weight * (1 - ((round_vals - .5).abs() * 2).pow(b)).sum()
        else:
            raise NotImplementedError

        total_loss = rec_loss + round_loss
        if self.count % 500 == 0:
            print('Total loss:\t{:.3f} (rec:{:.3f}, round:{:.3f})\tb={:.2f}\tcount={}'.format(
                float(total_loss), float(rec_loss), float(round_loss), b, self.count))
        _brecq_audit.loss_components(locals())
        return total_loss
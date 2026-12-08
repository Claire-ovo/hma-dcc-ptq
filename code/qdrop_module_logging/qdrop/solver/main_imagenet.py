import numpy as np  # noqa: F401
import copy
import time
import torch
import torch.nn as nn
import logging
import argparse
import builtins  # [新增] 用于跨文件全局统计 FLOPs
import imagenet_utils
from recon import reconstruction
from fold_bn import search_fold_and_remove_bn, StraightThrough
from qdrop.model import load_model, specials
from qdrop.quantization.state import enable_calibration_woquantization, enable_quantization, disable_all
from qdrop.quantization.quantized_module import QuantizedLayer, QuantizedBlock
from qdrop.quantization.fake_quant import QuantizeBase
from qdrop.quantization.observer import ObserverBase

logger = logging.getLogger('qdrop')
logging.basicConfig(level=logging.INFO, format='%(message)s')


def quantize_model(model, config_quant):
    def replace_module(module, w_qconfig, a_qconfig, qoutput=True):
        childs = list(iter(module.named_children()))
        st, ed = 0, len(childs)
        prev_quantmodule = None
        while (st < ed):
            tmp_qoutput = qoutput if st == ed - 1 else True
            name, child_module = childs[st][0], childs[st][1]
            if type(child_module) in specials:
                setattr(module, name, specials[type(child_module)](child_module, w_qconfig, a_qconfig, tmp_qoutput))
            elif isinstance(child_module, (nn.Conv2d, nn.Linear)):
                setattr(module, name, QuantizedLayer(child_module, None, w_qconfig, a_qconfig, qoutput=tmp_qoutput))
                prev_quantmodule = getattr(module, name)
            elif isinstance(child_module, (nn.ReLU, nn.ReLU6)):
                if prev_quantmodule is not None:
                    prev_quantmodule.activation = child_module
                    setattr(module, name, StraightThrough())
                else:
                    pass
            elif isinstance(child_module, StraightThrough):
                pass
            else:
                replace_module(child_module, w_qconfig, a_qconfig, tmp_qoutput)
            st += 1

    replace_module(model, config_quant.w_qconfig, config_quant.a_qconfig, qoutput=False)
    w_list, a_list = [], []
    for name, module in model.named_modules():
        if isinstance(module, QuantizeBase) and 'weight' in name:
            w_list.append(module)
        if isinstance(module, QuantizeBase) and 'act' in name:
            a_list.append(module)
    w_list[0].set_bit(8)
    w_list[-1].set_bit(8)
    a_list[-1].set_bit(8)
    logger.info('finish quantize model:\n{}'.format(str(model)))
    return model


def get_cali_data(train_loader, num_samples):
    cali_data = []
    for batch in train_loader:
        cali_data.append(batch[0])
        if len(cali_data) * batch[0].size(0) >= num_samples:
            break
    return torch.cat(cali_data, dim=0)[:num_samples]


# ================= [新增] 接收 model_path 参数 =================
def main(config_path, n_bits_w=None, n_bits_a=None, data_path=None, model_path=None, seed=None):
    config = imagenet_utils.parse_config(config_path)

    # 强制覆盖数据路径
    if data_path is not None and hasattr(config, 'data'):
        config.data.path = data_path
        logger.info(f"==> Overriding Dataset Path to: {data_path}")

    # [新增] 强制覆盖模型权重路径
    if model_path is not None and hasattr(config, 'model'):
        config.model.path = model_path
        logger.info(f"==> Overriding Model Path to: {model_path}")

    if hasattr(config, 'quant'):
        if n_bits_w is not None and hasattr(config.quant, 'w_qconfig'):
            config.quant.w_qconfig.bit = n_bits_w
            logger.info(f"==> Overriding Weight Bit-width to: W{n_bits_w}")
        if n_bits_a is not None and hasattr(config.quant, 'a_qconfig'):
            config.quant.a_qconfig.bit = n_bits_a
            logger.info(f"==> Overriding Activation Bit-width to: A{n_bits_a}")

    # Prefer an explicit seed argument; fall back to config.process.seed if not provided
    try:
        seed_to_use = seed if seed is not None else (config.process.seed if hasattr(config, 'process') and 'seed' in config.process else None)
    except Exception:
        seed_to_use = seed if seed is not None else None
    if seed_to_use is None:
        imagenet_utils.set_seed()
    else:
        imagenet_utils.set_seed(seed_to_use)

    train_loader, val_loader = imagenet_utils.load_data(**config.data)
    cali_data = get_cali_data(train_loader, config.quant.calibrate)

    # 加载模型时将使用覆盖后的路径
    model = load_model(config.model)
    search_fold_and_remove_bn(model)
    if hasattr(config, 'quant'):
        model = quantize_model(model, config.quant)
    model.cuda()
    model.eval()
    fp_model = copy.deepcopy(model)
    disable_all(fp_model)
    for name, module in model.named_modules():
        if isinstance(module, ObserverBase):
            module.set_name(name)

    builtins.GLOBAL_CALIBRATION_FLOPS = 0.0
    torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    with torch.no_grad():
        st = time.time()
        enable_calibration_woquantization(model, quantizer_type='act_fake_quant')
        model(cali_data[: 256].cuda())
        enable_calibration_woquantization(model, quantizer_type='weight_fake_quant')
        model(cali_data[: 2].cuda())
        ed = time.time()
        logger.info('the calibration time is {}'.format(ed - st))

    if hasattr(config.quant, 'recon'):
        enable_quantization(model)

        def recon_model(module: nn.Module, fp_module: nn.Module):
            for name, child_module in module.named_children():
                if isinstance(child_module, (QuantizedLayer, QuantizedBlock)):
                    logger.info('begin reconstruction for module:\n{}'.format(str(child_module)))
                    reconstruction(model, fp_model, child_module, getattr(fp_module, name), cali_data,
                                   config.quant.recon)
                else:
                    recon_model(child_module, getattr(fp_module, name))

        recon_model(model, fp_model)

    end_time = time.time()
    wall_clock_time = end_time - start_time
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    total_flops = getattr(builtins, 'GLOBAL_CALIBRATION_FLOPS', 0.0)

    print("\n" + "=" * 65)
    print(f"开销统计结果 (QDrop 基线 - W{n_bits_w}A{n_bits_a})")
    print("-" * 65)
    print(f"理论计算复杂度 (Total FLOPs): {total_flops / 1e12:.4f} TFLOPs")
    print(f"内存开销 (Peak VRAM)      : {peak_memory:.2f} MB")
    print(f"实际运行时间 (Wall Time)  : {wall_clock_time / 3600:.2f} 小时 ({wall_clock_time:.2f} 秒)")
    print("=" * 65 + "\n")

    enable_quantization(model)
    imagenet_utils.validate_model(val_loader, model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='configuration',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--config', default='config.yaml', type=str)
    parser.add_argument('--n_bits_w', default=None, type=int)
    parser.add_argument('--n_bits_a', default=None, type=int)
    parser.add_argument('--data_path', default=None, type=str)
    # [新增] 命令行权重路径参数
    parser.add_argument('--model_path', default=None, type=str, help='Path to pretrained model weight')

    parser.add_argument("--seed", type=int, default=1005, help="random seed for calibration")
    args = parser.parse_args()
    import random
    random.seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    main(args.config, args.n_bits_w, args.n_bits_a, args.data_path, args.model_path, seed=args.seed)
import torch
from collections import OrderedDict

# 导入 PD-Quant 本地定义的网络结构
from models.resnet import resnet18 as _resnet18
from models.resnet import resnet50 as _resnet50
from models.mobilenetv2 import mobilenetv2 as _mobilenetv2
from models.mnasnet import mnasnet as _mnasnet
from models.regnet import regnetx_600m as _regnetx_600m
from models.regnet import regnetx_3200m as _regnetx_3200m

dependencies = ['torch']

# ==============================================================================
# 统一本地权重路径 (已修改为你服务器上的绝对路径)
WEIGHTS_DIR = 'weights'
# ==============================================================================

def resnet18(pretrained=False, **kwargs):
    model = _resnet18(**kwargs)
    if pretrained:
        print("\n[!!!] 正在加载本地 BRECQ 祖传 71.01% 高配版 ResNet-18 权重...")
        checkpoint = torch.load(f'{WEIGHTS_DIR}/resnet18_imagenet.pth.tar', map_location='cpu')
        model.load_state_dict(checkpoint)
    return model

def resnet50(pretrained=False, **kwargs):
    model = _resnet50(**kwargs)
    if pretrained:
        print("\n[!!!] 正在加载本地高配版 ResNet-50 权重...")
        checkpoint = torch.load(f'{WEIGHTS_DIR}/resnet50_imagenet.pth.tar', map_location='cpu')
        model.load_state_dict(checkpoint)
    return model

def mobilenetv2(pretrained=False, **kwargs):
    model = _mobilenetv2(**kwargs)
    if pretrained:
        print("\n[!!!] 正在加载本地高配版 MobileNetV2 权重...")
        checkpoint = torch.load(f'{WEIGHTS_DIR}/mobilenetv2.pth.tar', map_location='cpu')
        # MobileNetV2 的 checkpoint 字典结构通常嵌套在 'model' key 下
        model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
    return model

def mnasnet(pretrained=False, **kwargs):
    model = _mnasnet(**kwargs)
    if pretrained:
        print("\n[!!!] 正在加载本地高配版 MNasNet 权重...")
        checkpoint = torch.load(f'{WEIGHTS_DIR}/mnasnet.pth.tar', map_location='cpu')
        model.load_state_dict(checkpoint)
    return model

def regnetx_600m(pretrained=False, **kwargs):
    model = _regnetx_600m(**kwargs)
    if pretrained:
        print("\n[!!!] 正在加载本地高配版 RegNetX-600M 权重...")
        checkpoint = torch.load(f'{WEIGHTS_DIR}/regnet_600m.pth.tar', map_location='cpu')
        model.load_state_dict(checkpoint)
    return model

def regnetx_3200m(pretrained=False, **kwargs):
    model = _regnetx_3200m(**kwargs)
    if pretrained:
        print("\n[!!!] 正在加载本地高配版 RegNetX-3.2G 权重...")
        checkpoint = torch.load(f'{WEIGHTS_DIR}/regnet_3200m.pth.tar', map_location='cpu')
        model.load_state_dict(checkpoint)
    return model
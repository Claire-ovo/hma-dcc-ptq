import torch
from models.resnet import resnet18,resnet50
from models.mobilenetv2 import mobilenetv2
from models.mnasnet import mnasnet
from models.regnet import regnetx_600m,regnetx_3200m
from archive_runtime import sha256
REGISTRY={'resnet18':resnet18,'resnet50':resnet50,'mobilenetv2':mobilenetv2,'mnasnet':mnasnet,'regnetx_600mf':regnetx_600m,'regnetx_3200m':regnetx_3200m}
def load_model(arch,weight,expected_sha=None):
 actual=sha256(weight) if expected_sha else None
 if expected_sha and actual!=expected_sha:raise ValueError('FP weights SHA mismatch')
 model=REGISTRY[arch]();state=torch.load(weight,map_location='cpu',weights_only=True)
 for key in ['state_dict','model']:
  if isinstance(state,dict) and key in state and isinstance(state[key],dict):state=state[key];break
 state={k.removeprefix('module.'):v for k,v in state.items()};model.load_state_dict(state,strict=True)
 model.eval();return model

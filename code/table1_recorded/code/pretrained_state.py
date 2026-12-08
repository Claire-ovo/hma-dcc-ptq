"""Strict decoding of the verified BRECQ checkpoint containers; no weight changes."""
import torch

def load_weights(model,path):
 checkpoint=torch.load(path,map_location='cpu',weights_only=True);state=checkpoint;container='direct_state_dict'
 if isinstance(checkpoint,dict):
  for key in ['state_dict','model']:
   if key in checkpoint and isinstance(checkpoint[key],dict):state=checkpoint[key];container=key;break
 if not isinstance(state,dict) or not state or not all(isinstance(k,str) and torch.is_tensor(v) for k,v in state.items()):raise TypeError('Expected a tensor state dict or a state_dict/model container')
 clean={};stripped=False
 for key,value in state.items():
  name=key[7:] if key.startswith('module.') else key
  if name in clean:raise ValueError('Ambiguous pretrained parameter key: '+name)
  clean[name]=value;stripped|=name!=key
 model.load_state_dict(clean,strict=True)
 return {'container':container,'module_prefix_removed':stripped,'parameter_tensors':len(clean),'strict_load':True}

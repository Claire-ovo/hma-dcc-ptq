"""User-confirmed changes only: FP diagnostic start and head selection helpers."""
import torch

def is_head(name):return any(part in {'fc','classifier'} for part in name.split('.'))

@torch.no_grad()
def fp_inputs_for_diagnostic(fp_model,fp_module,cali_data,batch_size,keep_gpu=True):
 device=next(fp_model.parameters()).device;fp_model.set_quant_state(False,False);batches=[]
 class InputCaptured(Exception):pass
 def capture(_,inputs):batches.append(inputs[0].detach().cpu());raise InputCaptured()
 handle=fp_module.register_forward_pre_hook(capture)
 try:
  for i in range(0,len(cali_data),batch_size):
   try:fp_model(cali_data[i:i+batch_size].to(device))
   except InputCaptured:pass
   else:raise RuntimeError('FP diagnostic target was not visited')
 finally:handle.remove()
 result=torch.cat(batches);return result.to(device) if keep_gpu else result

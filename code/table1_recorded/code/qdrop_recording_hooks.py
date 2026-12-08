"""Passive QDrop records; native reconstruction and observer statements stay intact."""
import contextlib
import torch
from archive_runtime import StepBuffer
from quantization_observer import QuantizationObserver
ACTIVE=None


@contextlib.contextmanager
def recording(archive):
 global ACTIVE
 if ACTIVE is not None:raise RuntimeError('Nested QDrop recording')
 ACTIVE={'archive':archive,'names':{},'buffer':None,'loss':None,'quantizers':QuantizationObserver(archive)}
 try:yield
 finally:
  try:
   if ACTIVE['buffer'] is not None:ACTIVE['buffer'].flush()
   ACTIVE['quantizers'].flush();archive.flush()
  finally:ACTIVE=None

def bind(model):
 if ACTIVE is not None:ACTIVE['names']={id(module):name for name,module in model.named_modules()}

def enter(scope):
 if ACTIVE is None:return
 if ACTIVE['buffer'] is not None:ACTIVE['buffer'].flush()
 module=scope['module'];unit=next(name for name,value in scope['model'].named_modules() if value is module);config=scope['config']
 ACTIVE.update(unit=unit,loss=None)
 ACTIVE['buffer']=StepBuffer(ACTIVE['archive'],unit,['total_loss','reconstruction_loss','rounding_loss','rounding_temperature','weight_lr_before_step','activation_lr_before_step','activation_lr_after_scheduler','gradient_norm'],128)
 fields=['batch_size','iters','scale_lr','weight','warm_up','b_range','keep_gpu','round_mode','drop_prob']
 ACTIVE['archive'].emit('reconstruction_units',{'event':'start','unit':unit,'effective_function_parameters':{name:getattr(config,name) for name in fields}})


def caches(scope):
 if ACTIVE is None:return
 arc=ACTIVE['archive'];unit=ACTIVE['unit'];values={name:scope[name] for name in ['quant_inp','fp_inp','fp_oup']}
 for name,value in values.items():arc.save_tensor('cached_tensors/'+unit+'_'+name+'.pt',value.detach().cpu())


def step_start(scope):
 if ACTIVE is None:return
 ACTIVE['w_lr']=scope['w_opt'].param_groups[0]['lr'];ACTIVE['a_lr']=scope['a_opt'].param_groups[0]['lr'] if scope['a_opt'] else 0.

def loss_components(scope):
 if ACTIVE is None:return
 ACTIVE['loss']={name:scope[name].detach() if torch.is_tensor(scope[name]) else scope[name] for name in ['rec_loss','round_loss','b','total_loss']}

def step_end(scope):
 if ACTIVE is None:return
 parts=ACTIVE['loss'];grads=[]
 for name in ['w_opt','a_opt']:
  optimizer=scope[name]
  if optimizer:grads.extend(p.grad.detach().square().sum() for g in optimizer.param_groups for p in g['params'] if p.grad is not None)
 norm=torch.stack(grads).sum().sqrt() if grads else 0.
 after=scope['a_opt'].param_groups[0]['lr'] if scope['a_opt'] else 0.
 ACTIVE['buffer'].add(scope['i']+1,[scope['err'],parts['rec_loss'],parts['round_loss'],parts['b'],ACTIVE['w_lr'],ACTIVE['a_lr'],after,norm],scope['idx'])

def complete(scope):
 if ACTIVE is None:return
 ACTIVE['buffer'].flush();arc=ACTIVE['archive'];unit=ACTIVE['unit']
 arc.save_tensor('blocks/'+unit+'.pt',{'unit':unit,'module':scope['module'],'completed_iterations':scope['config'].iters})
 arc.emit('reconstruction_units',{'event':'complete','unit':unit,'steps':scope['config'].iters})

def quantizer_candidate(observer,search,index,zp,minimum,maximum,error):
 if ACTIVE is None:return
 name=ACTIVE['names'].get(id(observer),getattr(observer,'name','unbound'))
 ACTIVE['quantizers'].record(name,search,index,zp,minimum,maximum,error)

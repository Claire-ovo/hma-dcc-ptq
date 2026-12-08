"""Passive BRECQ observer; original optimization statements remain unchanged."""
import contextlib, hashlib
import torch
from archive_runtime import StepBuffer, rng_state

ACTIVE=None

class CandidateBuffer:
 def __init__(self,archive):self.archive=archive;self.rows=[];self.part=0;self.name=None
 def add(self,name,channel,index,minimum,maximum,error):
  if self.rows and self.name!=name:self.flush()
  self.name=name;self.rows.append((channel,index,minimum.detach(),maximum.detach(),error.detach()))
  if len(self.rows)>=2048:self.flush()
 def flush(self):
  if not self.rows:return
  r=self.rows
  self.archive.save_tensor(f'quantizer_search/candidates_{self.part:06d}.pt',{'quantizer':self.name,'channel':torch.tensor([x[0] for x in r]),'range_index':torch.tensor([x[1] for x in r]),'minimum':torch.stack([x[2] for x in r]).cpu(),'maximum':torch.stack([x[3] for x in r]).cpu(),'error':torch.stack([x[4] for x in r]).cpu()})
  self.archive.emit('quantizer_search_chunks',{'part':self.part,'quantizer':self.name,'candidates':len(r)})
  self.part+=1;self.rows=[]

@contextlib.contextmanager
def recording(archive):
 global ACTIVE
 if ACTIVE is not None:raise RuntimeError('Nested BRECQ recorder')
 ACTIVE={'archive':archive,'buffer':None,'loss':None,'channels':{},'names':{},'candidates':CandidateBuffer(archive)}
 try:yield
 finally:
  if ACTIVE['buffer'] is not None:ACTIVE['buffer'].flush()
  ACTIVE['candidates'].flush()
  archive.flush();ACTIVE=None

def identity(tensor):
 t=tensor.detach().cpu().contiguous()
 return {'shape':list(t.shape),'dtype':str(t.dtype),'sha256':hashlib.sha256(t.numpy().tobytes()).hexdigest()}

def bind(model):
 if ACTIVE is not None:ACTIVE['names']={id(module):name for name,module in model.named_modules()}

def channel(quantizer,index):
 if ACTIVE is not None:ACTIVE['channels'][id(quantizer)]=index

def quantizer_candidate(quantizer,index,minimum,maximum,error):
 if ACTIVE is None:return
 name=ACTIVE['names'].get(id(quantizer),'unbound');c=ACTIVE['channels'].get(id(quantizer))
 ACTIVE['candidates'].add(name,-1 if c is None else c,index,minimum,maximum,error)

def enter(scope):
 if ACTIVE is None:return
 if ACTIVE['buffer'] is not None:ACTIVE['buffer'].flush()
 module=scope.get('block',scope.get('layer'));name=next(n for n,m in scope['model'].named_modules() if m is module)
 phase='activation' if scope['act_quant'] else 'weight';unit=phase+':'+name
 ACTIVE.update(unit=unit,model_name=name,phase=phase,loss=None)
 ACTIVE['buffer']=StepBuffer(ACTIVE['archive'],unit,['total_loss','reconstruction_loss','rounding_loss','rounding_temperature','optimizer_lr_before_step','optimizer_lr_after_scheduler','gradient_norm'],128)
 keys=['batch_size','iters','weight','opt_mode','asym','include_act_func','b_range','warmup','act_quant','lr','p','multi_gpu']
 ACTIVE['archive'].emit('reconstruction_units',{'event':'start','unit':unit,'parameters':{k:scope[k] for k in keys}})
 ACTIVE['archive'].save_tensor('rng/'+unit.replace(':','_')+'_start.pt',rng_state())

def caches(scope):
 if ACTIVE is None:return
 arc=ACTIVE['archive'];unit=ACTIVE['unit']
 arc.emit('cached_tensor_identities',{'unit':unit,**{k:identity(scope[k]) for k in ['cached_inps','cached_outs','cached_grads'] if torch.is_tensor(scope.get(k))}})
 for key in ['cached_inps','cached_outs','cached_grads']:
  if torch.is_tensor(scope.get(key)):arc.save_tensor('cached_tensors/'+unit.replace(':','_')+'_'+key+'.pt',scope[key].detach().cpu())

def step_start(scope):
 if ACTIVE is None:return
 ACTIVE['lr_before']=scope['optimizer'].param_groups[0]['lr']
 state=rng_state()
 # randperm in this backend uses the CPU generator; preserve CPU and CUDA state.
 ACTIVE['archive'].emit('optimization_rng',{'unit':ACTIVE['unit'],'step':scope['i']+1,'cpu_state_before_step_hex':state['torch_cpu'].numpy().tobytes().hex(),'cuda_state_before_step_hex':[s.cpu().numpy().tobytes().hex() for s in state['torch_cuda']]})

def loss_components(scope):
 if ACTIVE is None:return
 ACTIVE['loss']={k:v.detach() if torch.is_tensor(v) else v for k,v in scope.items() if k in ['rec_loss','round_loss','b','total_loss']}

def step_end(scope):
 if ACTIVE is None:return
 parts=ACTIVE['loss'];grads=[p.grad.detach().pow(2).sum() for group in scope['optimizer'].param_groups for p in group['params'] if p.grad is not None]
 norm=torch.stack(grads).sum().sqrt() if grads else 0.
 ACTIVE['buffer'].add(scope['i']+1,[scope['err'],parts['rec_loss'],parts['round_loss'],parts['b'],ACTIVE['lr_before'],scope['optimizer'].param_groups[0]['lr'],norm],scope['idx'])

def complete(scope):
 if ACTIVE is None:return
 ACTIVE['buffer'].flush();module=scope.get('block',scope.get('layer'));unit=ACTIVE['unit'];arc=ACTIVE['archive']
 arc.save_tensor('blocks/'+unit.replace(':','_')+'.pt',{'unit':unit,'module':module,'completed_iterations':scope['iters'],'rng':rng_state()})
 arc.emit('reconstruction_units',{'event':'complete','unit':unit,'steps':scope['iters']})

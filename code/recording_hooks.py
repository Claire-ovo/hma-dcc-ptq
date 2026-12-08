"""Passive records for retained PTQ modules: no algorithm, loss or RNG mutations."""
import contextlib,hashlib,time
import torch
from archive_runtime import StepBuffer,rng_state
from quantization_observer import QuantizationObserver
ACTIVE=None

def _identity(tensor):
 t=tensor.detach().cpu().contiguous();digest=hashlib.sha256(memoryview(t.numpy()).cast('B')).hexdigest()
 return {'shape':list(t.shape),'dtype':str(t.dtype),'sha256':digest}

class Recorder:
 def __init__(self,archive,flush_rows=128):
  self.archive=archive;self.flush_rows=flush_rows;self.unit='unbound';self.last_losses={};self.buffer=None;self.bn_buffer=None;self.bn_index=0;self.step_rng=None;self.lrs={};self.quantizer_observer=QuantizationObserver(archive)
 def flush(self):
  if self.buffer:self.buffer.flush()
  if self.bn_buffer:self.bn_buffer.flush()
  self.quantizer_observer.flush();self.archive.flush()

@contextlib.contextmanager
def recording(archive,flush_rows=128):
 global ACTIVE
 if ACTIVE is not None:raise RuntimeError('Recorder already active')
 ACTIVE=Recorder(archive,flush_rows)
 try:yield ACTIVE
 finally:
  try:ACTIVE.flush()
  finally:ACTIVE=None

def bind_models(qmodel,fpmodel):
 if ACTIVE is None:return
 for role,model in [('quantized',qmodel),('full_precision',fpmodel)]:
  for name,module in model.named_modules():module.audit_name=role+'.'+name

def enter_reconstruction(scope):
 if ACTIVE is None:return
 ACTIVE.flush();module=scope.get('block',scope.get('layer'));model=scope['model']
 ACTIVE.unit=next((n for n,m in model.named_modules() if m is module),'unknown');ACTIVE.bn_index=0
 import retained_resource_metrics
 retained_resource_metrics.EVENTS[ACTIVE.unit]={'iterations':scope['iters'],'recorded_optimization_steps':0}
 ACTIVE.buffer=StepBuffer(ACTIVE.archive,ACTIVE.unit,['total_loss','reconstruction_loss','PD_loss','rounding_loss','scaled_InfoNCE_loss','rounding_temperature','weight_lr_before_step','activation_lr_before_step','gradient_norm'],ACTIVE.flush_rows)
 keys=['batch_size','iters','weight','opt_mode','b_range','warmup','p','lr','input_prob','keep_gpu','lamb_r','T','bn_lr','lamb_c','use_infonce','infonce_lambda','infonce_tau']
 ACTIVE.archive.emit('reconstruction_units',{'event':'start','unit':ACTIVE.unit,'effective_function_parameters':{k:scope[k] for k in keys if k in scope}})
 ACTIVE.archive.save_tensor('rng/'+ACTIVE.unit+'_start.pt',rng_state())

def caches_ready(scope):
 if ACTIVE is None:return
 row={'unit':ACTIVE.unit}
 for key in ['cached_inps','cached_outs','cached_output','cur_syms']:
  value=scope.get(key)
  if torch.is_tensor(value):row[key]=_identity(value)
 ACTIVE.archive.emit('cached_tensor_identities',row)
 bank=scope.get('cached_v_f')
 if torch.is_tensor(bank):ACTIVE.archive.save_tensor('memory_banks/'+ACTIVE.unit+'.pt',bank.detach().cpu())

def step_start(scope):
 if ACTIVE is None:return
 ACTIVE.step_rng=[torch.cuda.get_rng_state(i).numpy().tobytes().hex() for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
 ACTIVE.lrs={k:scope[k].param_groups[0]['lr'] if scope.get(k) else 0. for k in ['w_opt','a_opt']}

def loss_components(owner,scope):
 if ACTIVE is None:return
 ACTIVE.last_losses[id(owner)]={k:v.detach() if torch.is_tensor(v) else v for k,v in scope.items() if k in ['rec_loss','pd_loss','round_loss','total_loss','b']}

def optimization_step(scope):
 if ACTIVE is None:return
 import retained_resource_metrics
 if ACTIVE.unit in retained_resource_metrics.EVENTS:retained_resource_metrics.EVENTS[ACTIVE.unit]['recorded_optimization_steps']+=1
 owner=scope['loss_func'];parts=ACTIVE.last_losses[id(owner)];total=scope['err'];nce=scope.get('infonce_loss_val',0.) if scope.get('use_infonce') else 0.
 grads=[]
 for key in ['w_opt','a_opt']:
  opt=scope.get(key)
  if opt:
   grads.extend(p.grad.detach().square().sum() for group in opt.param_groups for p in group['params'] if p.grad is not None)
 norm=torch.stack(grads).sum().sqrt() if grads else torch.zeros((),device=total.device)
 ACTIVE.buffer.add(owner.count,[total,parts['rec_loss'],parts['pd_loss'],parts['round_loss'],nce,parts['b'],ACTIVE.lrs['w_opt'],ACTIVE.lrs['a_opt'],norm],scope['idx'])
 ACTIVE.archive.emit('optimization_rng',{'unit':ACTIVE.unit,'step':owner.count,'cuda_state_before_step_hex':ACTIVE.step_rng})

def finish_reconstruction(scope):
 if ACTIVE is None:return
 ACTIVE.flush();module=scope.get('block',scope.get('layer'))
 ACTIVE.archive.save_tensor('blocks/'+ACTIVE.unit+'.pt',{'unit':ACTIVE.unit,'module':module,'completed_iterations':scope['iters'],'rng':rng_state()})
 ACTIVE.archive.emit('reconstruction_units',{'event':'complete','unit':ACTIVE.unit,'steps':scope['iters']})

def bn_start(scope):
 if ACTIVE is None:return
 if ACTIVE.bn_buffer:ACTIVE.bn_buffer.flush()
 ACTIVE.bn_index+=1
 ACTIVE.bn_buffer=StepBuffer(ACTIVE.archive,ACTIVE.unit+f'.BN_batch{ACTIVE.bn_index-1}',['total_loss','BN_mean_loss','BN_std_loss','input_constraint_loss','input_optimizer_lr_after_step'],ACTIVE.flush_rows)
 ACTIVE.archive.emit('bn_correction_batches',{'unit':ACTIVE.unit,'batch':ACTIVE.bn_index-1,'iterations':scope['iters'],'bn_lr':scope['self'].bn_lr,'constraint_lamb':scope['self'].lamb,'input':_identity(scope['model_input'])})
 ACTIVE.archive.save_tensor(f'rng/{ACTIVE.unit}_BN_batch{ACTIVE.bn_index-1}.pt',rng_state())

def bn_step(scope):
 if ACTIVE is None:return
 ACTIVE.bn_buffer.add(scope['iter']+1,[scope['total_loss'],scope['mean_loss'],scope['std_loss'],scope['constraint_loss'],scope['optimizer'].param_groups[0]['lr']],torch.empty(0,dtype=torch.int64))

def bn_end(scope):
 if ACTIVE is None:return
 ACTIVE.bn_buffer.flush();ACTIVE.archive.emit('bn_correction_outputs',{'unit':ACTIVE.unit,'batch':ACTIVE.bn_index-1,'corrected_input':_identity(scope['para_input']),'corrected_output':_identity(scope['out_fp'])})

def quantizer_candidate(quantizer,search,index,zp,minimum,maximum,error):
 if ACTIVE is None:return
 ACTIVE.quantizer_observer.record(getattr(quantizer,'audit_name','unbound'),search,index,zp,minimum,maximum,error)

def radar_probe_start(index):
 if ACTIVE is not None:ACTIVE.archive.save_tensor(f'rng/radar_probe_{index:03d}.pt',rng_state())

def radar_probe_value(name,index,hvp,vector):
 if ACTIVE is None:return
 with torch.no_grad():value=float((hvp.detach()*vector.detach()).sum())
 ACTIVE.archive.emit('hutchinson_probes',{'probe':index,'convolution_weight':name,'z_H_z':value})

def radar_result(scope):
 if ACTIVE is None:return
 details={}
 for name,row in scope['metric_dict'].items():
  h=(row['hessian']-scope['h_min'])/(scope['h_max']-scope['h_min']+1e-8);p=(row['perturb']-scope['p_min'])/(scope['p_max']-scope['p_min']+1e-8)
  details[name]={'curvature_raw':row['hessian'],'perturbation_raw':row['perturb'],'curvature_normalized':h,'perturbation_normalized':p,'hma_score':max(h,p),'sensitive':scope['routing_table'][name]}
  ACTIVE.archive.emit('routing_details',{'unit':name,**details[name]})
 ACTIVE.archive.emit('curvature_aggregates',{'conv_abs_mean_trace':scope['trace_dict'],'probes':scope['max_iter']})
 ACTIVE.last_radar_details=details

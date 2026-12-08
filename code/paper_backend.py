"""HMA equations (4),(6)-(16): explicit pure reconstruction/rounding/InfoNCE.
The recovered PD/BN-correction paths are deliberately not called by this module.
"""
import copy,hashlib,math,time
import torch
import torch.nn.functional as F
from quant.quant_model import QuantModel
from quant.quant_layer import QuantModule,UniformAffineQuantizer
from quant.quant_block import BaseQuantBlock
from quant.adaptive_rounding import AdaRoundQuantizer
from archive_runtime import StepBuffer,rng_state,restore_rng
from quantization_observer import QuantizationObserver,set_active

class CaptureComplete(Exception):pass

def is_head(name):return any(part in {'fc','classifier'} for part in name.split('.'))
def units(model,protect_head=True):
 result={}
 def visit(module,prefix=''):
  for name,child in module.named_children():
   full=f'{prefix}.{name}' if prefix else name
   if protect_head and is_head(full):continue
   if isinstance(child,(QuantModule,BaseQuantBlock)):result[full]=child
   else:visit(child,full)
 visit(model);return result

def assign_names(model,prefix=''):
 for name,module in model.named_modules():
  if isinstance(module,UniformAffineQuantizer):module.audit_name=prefix+name

def tensor_identity(tensor):
 tensor=tensor.detach().cpu().contiguous();view=memoryview(tensor.numpy()).cast('B');digest=hashlib.sha256()
 for i in range(0,len(view),1024*1024):digest.update(view[i:i+1024*1024])
 return {'shape':list(tensor.shape),'dtype':str(tensor.dtype),'sha256':digest.hexdigest()}

@torch.no_grad()
def capture(model,module,images,batch_size,device,outputs=True):
 """Stop at the requested unit; never retain whole-network activation graphs."""
 ins=[];outs=[]
 if outputs:
  def hook(_,inputs,result):
   ins.append(inputs[0].detach().cpu().clone());outs.append(result.detach().cpu().clone());raise CaptureComplete()
  handle=module.register_forward_hook(hook)
 else:
  def hook(_,inputs):ins.append(inputs[0].detach().cpu().clone());raise CaptureComplete()
  handle=module.register_forward_pre_hook(hook)
 try:
  for start in range(0,len(images),batch_size):
   try:model(images[start:start+batch_size].to(device))
   except CaptureComplete:pass
   else:raise RuntimeError('Requested unit not executed')
 finally:handle.remove()
 return torch.cat(ins),torch.cat(outs) if outputs else None

@torch.no_grad()
def initialize_weights(model):
 for module in model.modules():
  if isinstance(module,QuantModule):
   q=module.weight_quantizer
   if not isinstance(q,UniformAffineQuantizer):continue
   q.delta,q.zero_point=q.init_quantization_scale(module.org_weight,channel_wise=True);q.set_inited(True)

@torch.no_grad()
def initialize_activations(module,inputs,batch_size,device):
 qs=[m for m in module.modules() if isinstance(m,UniformAffineQuantizer) and m.leaf_param]
 for q in qs:q.set_inited(False)
 module.set_quant_state(True,True)
 for start in range(0,len(inputs),batch_size):module(inputs[start:start+batch_size].to(device))
 for q in qs:q.set_inited(True)


def make_quant_model(model,args,diagnostic=False):
 w={'n_bits':2 if diagnostic else args.n_bits_w,'channel_wise':True,'scale_method':'mse','search_steps':args.search_steps,'search_exponent':args.search_exponent,'ema_decay':args.ema_decay}
 a={**w,'n_bits':2 if diagnostic else args.n_bits_a,'channel_wise':False,'leaf_param':True,'prob':1.0}
 q=QuantModel(model=model,weight_quant_params=w,act_quant_params=a,is_fusing=True)
 q.set_first_last_layer_to_8bit();q.disable_network_output_quantization();assign_names(q,'radar.' if diagnostic else 'calibration.')
 return q


def diagnostics(clean_teacher,images,labels,args,archive):
 raise RuntimeError('Unapproved algorithm rewrite: use retained-module baseline after user review')
 device=next(clean_teacher.parameters()).device;n=min(args.diagnostic_samples,len(images));inputs=images[:n].to(device);targets=labels[:n].to(device)
 fp=copy.deepcopy(clean_teacher).eval()
 for p in fp.parameters():p.requires_grad_(True)
 params={name+'.weight':m.weight for name,m in fp.named_modules() if isinstance(m,torch.nn.Conv2d)}
 names=list(params);values=list(params.values());logits=fp(inputs);loss=F.cross_entropy(logits,targets)
 grads=torch.autograd.grad(loss,values,create_graph=True);traces=torch.zeros(len(values),device=device)
 started=time.monotonic()
 try:
  for probe in range(args.hessian_samples):
   archive.save_tensor(f'rng/radar_probe_{probe:03d}.pt',rng_state())
   vectors=[torch.randint_like(p,high=2,dtype=torch.float32)*2-1 for p in values]
   scalar=sum((g*v).sum() for g,v in zip(grads,vectors));hvp=torch.autograd.grad(scalar,values,retain_graph=True,allow_unused=True)
   dots=torch.stack([(h*v).sum() if h is not None else torch.zeros((),device=device) for h,v in zip(hvp,vectors)])
   traces+=dots
   for name,value in zip(names,dots.detach().cpu().tolist()):archive.emit('hutchinson_probes',{'probe':probe,'conv_weight':name,'z_H_z':value,'sample_count':n})
   print(f'Radar Hutchinson probe {probe+1}/{args.hessian_samples}',flush=True)
  raw_trace=dict(zip(names,(traces/args.hessian_samples).abs().detach().cpu().tolist()))
 finally:
  del grads,logits,loss,fp,values,params
  if 'hvp' in locals():del hvp,scalar,vectors,dots
  if device.type=='cuda':torch.cuda.empty_cache()
 archive.emit('phase_resources',{'phase':'radar_curvature','wall_seconds':time.monotonic()-started})
 # Independently initialized W2A2 diagnostic copy; the calibration copy is untouched.
 radar=make_quant_model(copy.deepcopy(clean_teacher),args,diagnostic=True).to(device).eval();radar.set_quant_state(False,False)
 observer=QuantizationObserver(archive,args.search_log_chunk);set_active(observer)
 scores={};teacher_units={name:module for name,module in clean_teacher.named_modules()}
 try:
  initialize_weights(radar)
  # A non-fused quant wrapper preserves the matching full-precision unit boundaries.
  teacher=QuantModel(copy.deepcopy(clean_teacher),is_fusing=False).to(device).eval();teacher.set_quant_state(False,False)
  for name,module in units(radar,True).items():
   teacher_module=teacher.get_submodule(name);fp_inputs,fp_outputs=capture(teacher,teacher_module,images[:n],args.batch_size,device)
   iq=UniformAffineQuantizer(n_bits=2,channel_wise=False,scale_method='mse',search_steps=args.search_steps,search_exponent=args.search_exponent,ema_decay=args.ema_decay).to(device);iq.audit_name='radar.input.'+name
   x=fp_inputs.to(device);iq.delta,iq.zero_point=iq.init_quantization_scale(x,False);iq.set_inited(True)
   qinputs=iq(x);initialize_activations(module,qinputs,args.batch_size,device)
   with torch.no_grad():perturb=float(F.mse_loss(module(qinputs),fp_outputs.to(device)))
   prefix=name.removeprefix('model.')
   members={k:v for k,v in raw_trace.items() if k.startswith(prefix+'.') or k==prefix+'.weight'}
   curvature=max(members.values(),default=0.0);scores[name]={'curvature_raw':curvature,'perturbation_raw':perturb,'conv_trace_members':members}
   archive.emit('radar_raw',{'unit':name,**scores[name],'input':tensor_identity(fp_inputs),'target':tensor_identity(fp_outputs),'diagnostic_weight_bits':'2, except first/last8 per IV-A','diagnostic_input_bits':2})
   module.set_quant_state(False,False);del x,qinputs,fp_inputs,fp_outputs,iq
  hs=[r['curvature_raw'] for r in scores.values()];ps=[r['perturbation_raw'] for r in scores.values()]
  for name,row in scores.items():
   h=(row['curvature_raw']-min(hs))/(max(hs)-min(hs)+args.metric_epsilon);p=(row['perturbation_raw']-min(ps))/(max(ps)-min(ps)+args.metric_epsilon)
   row.update(curvature_normalized=h,perturbation_normalized=p,hma_score=max(h,p));row['sensitive']=max(h,p)>=args.hma_threshold
   archive.emit('routing',{'unit':name,**row,'comparison':'>=','threshold':args.hma_threshold})
  return scores
 finally:
  observer.flush();set_active(None);del radar
  if device.type=='cuda':torch.cuda.empty_cache()

class FrozenSuffix(torch.nn.Module):
 def __init__(self,teacher,block_name):super().__init__();self.teacher=teacher;self.block_name=block_name
 def forward(self,act,images):
  def replace(_,inputs,output):return act
  handle=self.teacher.get_submodule(self.block_name).register_forward_hook(replace)
  try:output=self.teacher(images)
  finally:handle.remove()
  return F.normalize(output.flatten(1),dim=1)


def reconstruction_terms(pred,target,modules,step,iters,args):
 # Eq4 Frobenius squared per image, averaged across images; Eq7 alone normalizes elements.
 rec=(pred-target).square().flatten(1).sum(1).mean()
 warm=iters*args.warmup
 temperature=args.b_start if step<warm else args.b_end+(args.b_start-args.b_end)*max(0.,1-(step-warm)/(iters-warm))
 rounding=torch.zeros((),device=pred.device)
 if step>=warm:
  for module in modules:
   soft=module.weight_quantizer.get_soft_targets();rounding+=args.rounding_weight*(1-(2*(soft-.5).abs()).pow(temperature)).sum()
 return rec,rounding,temperature


def reconstruct(qmodel,fpteacher,images,routing,args,archive,only_units=None,resume_state=None):
 raise RuntimeError('Unapproved algorithm rewrite: PD and BN correction must be retained')
 device=next(qmodel.parameters()).device
 for p in qmodel.parameters():p.requires_grad_(False)
 for p in fpteacher.parameters():p.requires_grad_(False)
 selected=units(qmodel,args.protect_head)
 if only_units is not None:selected={n:m for n,m in selected.items() if n in only_units}
 observer=QuantizationObserver(archive,args.search_log_chunk);set_active(observer)
 if resume_state is None:
  initialize_weights(qmodel);qmodel.set_quant_state(False,False)
 # Quantizer ranges initialized once with streaming CPU-backed calibration data.
 if resume_state is None:
  for n,module in units(qmodel,protect_head=False).items():
   inp,_=capture(qmodel,module,images,args.batch_size,device,outputs=False);initialize_activations(module,inp,args.batch_size,device);module.set_quant_state(False,False);del inp
 qmodel.set_quant_state(True,True)
 completed=list(resume_state.get("completed_units",[])) if resume_state else []
 resume_rng_pending=resume_state is not None
 try:
  for name,block in selected.items():
   if name in completed:continue
   sensitive=routing.get(name,{'sensitive':False})['sensitive'];iters=args.iters_sensitive if sensitive else args.iters_robust
   if args.uniform_iterations is not None:iters=args.uniform_iterations
   if args.pilot_iterations is not None:iters=args.pilot_iterations
   use_nce=(not sensitive) and args.infonce_weight>0 and not is_head(name)
   archive.save_tensor('rng/'+name+'_start.pt',rng_state())
   archive.emit('blocks',{'event':'start','unit':name,'iterations':iters,'sensitive':sensitive,'infonce':use_nce,'head':is_head(name),'protect_head':args.protect_head})
   fpblock=fpteacher.get_submodule(name)
   cached_inp,_=capture(qmodel,block,images,args.batch_size,device,outputs=False)
   _,cached_out=capture(fpteacher,fpblock,images,args.batch_size,device)
   archive.emit('caches',{'unit':name,'quantized_upstream_input':tensor_identity(cached_inp),'pristine_fp_target':tensor_identity(cached_out),'BN_input_correction':False})
   quant_modules=[m for m in block.modules() if isinstance(m,QuantModule)]
   ws=[];acts=[]
   for m in quant_modules:
    if not isinstance(m.weight_quantizer,AdaRoundQuantizer):m.weight_quantizer=AdaRoundQuantizer(m.weight_quantizer,m.org_weight,round_mode='learned_hard_sigmoid')
    m.weight_quantizer.soft_targets=True;m.weight_quantizer.alpha.requires_grad_(True);ws.append(m.weight_quantizer.alpha)
   for m in block.modules():
    if isinstance(m,UniformAffineQuantizer) and m.leaf_param:
     if not isinstance(m.delta,torch.nn.Parameter):m.delta=torch.nn.Parameter(torch.as_tensor(m.delta,device=device).detach().clone())
     m.delta.requires_grad_(True);acts.append(m.delta)
   wopt=torch.optim.Adam(ws,lr=args.rounding_lr) if ws else None;aopt=torch.optim.Adam(acts,lr=args.activation_lr) if acts else None
   scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(aopt,T_max=iters,eta_min=0.) if aopt else None
   suffix=FrozenSuffix(fpteacher,name);bank=None
   if use_nce:
    with torch.no_grad():
     bank=torch.cat([suffix(cached_out[i:i+args.batch_size].to(device),images[i:i+args.batch_size].to(device)).cpu() for i in range(0,len(images),args.batch_size)]).to(device)
    archive.save_tensor('memory_banks/'+name+'.pt',bank.cpu());archive.emit('memory_banks',{'unit':name,**tensor_identity(bank),'negative_count':len(images)-1,'labels_used':False})
   columns=['total_loss','reconstruction_loss','rounding_loss','scaled_InfoNCE_loss','rounding_temperature','rounding_lr','activation_lr','gradient_norm']
   buffer=StepBuffer(archive,name,columns,args.log_flush_rows)
   first_step=1
   if resume_state and resume_state.get('unit')==name:
    first_step=resume_state['step']+1
    if wopt:wopt.load_state_dict(resume_state['weight_optimizer'])
    if aopt:aopt.load_state_dict(resume_state['activation_optimizer'])
    if scheduler:scheduler.load_state_dict(resume_state['scheduler'])
   if resume_rng_pending:
    restore_rng(resume_state['rng']);resume_rng_pending=False
   archive.emit('blocks',{'event':'optimization_range','unit':name,'first_step':first_step,'last_step':iters,'resumed':first_step>1})
   try:
    for step in range(first_step,iters+1):
     idx=torch.randint(0,len(images),(args.batch_size,));x=cached_inp[idx].to(device);target=cached_out[idx].to(device)
     if wopt:wopt.zero_grad(set_to_none=True)
     if aopt:aopt.zero_grad(set_to_none=True)
     pred=block(x);rec,round_loss,b=reconstruction_terms(pred,target,quant_modules,step,iters,args)
     nce=torch.zeros((),device=device)
     if use_nce:
      query=suffix(pred,images[idx].to(device));nce=args.infonce_weight*F.cross_entropy(query@bank.T/args.infonce_tau,idx.to(device))
     total=rec+round_loss+nce;total.backward()
     optparams=ws+acts;gradnorm=torch.stack([p.grad.detach().square().sum() for p in optparams if p.grad is not None]).sum().sqrt()
     if not torch.isfinite(total) or not torch.isfinite(gradnorm):raise FloatingPointError(f'Nonfinite at {name} step{step}')
     wl=wopt.param_groups[0]['lr'] if wopt else 0.;al=aopt.param_groups[0]['lr'] if aopt else 0.
     if wopt:wopt.step()
     if aopt:aopt.step()
     if scheduler:scheduler.step()
     buffer.add(step,[total,rec,round_loss,nce,b,wl,al,gradnorm],idx)
     if step%args.checkpoint_interval==0:
      buffer.flush();archive.save_tensor('restart_latest.pt',{'model':qmodel,'unit':name,'step':step,'completed_units':completed,'weight_optimizer':wopt.state_dict() if wopt else None,'activation_optimizer':aopt.state_dict() if aopt else None,'scheduler':scheduler.state_dict() if scheduler else None,'rng':rng_state()})
     if step%500==0 or step==iters:print(f'{name} {step}/{iters} loss={float(total.detach()):.6g}',flush=True)
   finally:buffer.flush()
   for m in quant_modules:m.weight_quantizer.soft_targets=False
   for p in block.parameters():p.requires_grad_(False)
   completed.append(name);archive.save_tensor('blocks/'+name+'.pt',{'unit':name,'model_block':block,'completed_steps':iters,'rng':rng_state()})
   archive.save_tensor('restart_latest.pt',{'model':qmodel,'completed_units':completed,'next_unit_after':name,'rng':rng_state()})
   archive.emit('blocks',{'event':'complete','unit':name,'iterations':iters,'infonce':use_nce})
   del cached_inp,cached_out,bank,suffix,wopt,aopt,scheduler,ws,acts,buffer
   if device.type=='cuda':torch.cuda.empty_cache()
  return completed
 finally:observer.flush();set_active(None)

# User-authorized hold: this experimental rewrite is not approved for calibration.
PROTOTYPE_REJECTED_BY_USER = True

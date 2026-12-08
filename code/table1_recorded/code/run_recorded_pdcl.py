"""Recorded recovered PD-Quant or CL-Calib; run each method in its own process."""
from pathlib import Path
import argparse,copy,importlib,json,os,sys,time,traceback,types
import torch
import recording_hooks,pdcl_runtime,retained_runtime
import joint_resource_trace as joint
from archive_runtime import Archive,rng_state,restore_rng,sha256
from recorded_data import build_imagenet_data,save_calibration_records
from recorded_validation import validate_with_records
from pretrained_state import load_weights

CODE=Path(__file__).resolve().parent

def backend(method):
 folder=CODE/(method+'_module_logging')
 if method not in ['pd','cl']:raise ValueError('Unknown recorded baseline')
 for name in ['quant','models','hubconf','main_imagenet']:
  old=sys.modules.get(name)
  if old is not None and getattr(old,'__file__',None) and not Path(old.__file__).resolve().is_relative_to(folder.resolve()):raise RuntimeError('Use a fresh process for each backend: '+name)
 sys.path.insert(0,str(folder))
 return types.SimpleNamespace(original=importlib.import_module('main_imagenet'),hub=importlib.import_module('hubconf'),
  QuantModel=importlib.import_module('quant.quant_model').QuantModel,QuantModule=importlib.import_module('quant.quant_layer').QuantModule,
  BaseQuantBlock=importlib.import_module('quant.quant_block').BaseQuantBlock,layer=importlib.import_module('quant.layer_recon').layer_reconstruction,
  block=importlib.import_module('quant.block_recon').block_reconstruction,initialize=importlib.import_module('quant.set_weight_quantize_params').set_weight_quantize_params)

def arguments():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--method',choices=['pd','cl'],required=True)
 p.add_argument('--arch',choices=['resnet18','resnet50','mobilenetv2','mnasnet','regnetx_600m','regnetx_3200m'],required=True)
 for name in ['data-dir','weight-path','output-dir','val-identity-manifest']:p.add_argument('--'+name,required=True)
 p.add_argument('--expected-weight-sha', default='')
 p.add_argument('--weight-bits',type=int,choices=[2,4],default=2);p.add_argument('--activation-bits',type=int,choices=[2,4],default=2)
 p.add_argument('--seed',type=int,default=1005);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--workers',type=int,default=4);p.add_argument('--num-samples',type=int,default=1024)
 p.add_argument('--iterations',type=int,default=20000);p.add_argument('--weight-lr',type=float,default=.003);p.add_argument('--activation-lr',type=float,default=.00004)
 p.add_argument('--rounding-weight',type=float,default=.01);p.add_argument('--b-start',type=float,default=20);p.add_argument('--b-end',type=float,default=2);p.add_argument('--warmup',type=float,default=.2);p.add_argument('--reconstruction-p',type=float,default=2)
 p.add_argument('--activation-drop-prob',type=float,default=.5);p.add_argument('--input-prob',type=float,default=.5);p.add_argument('--cache-device',choices=['cuda','cpu'],default='cuda')
 p.add_argument('--pd-lambda-denom',type=float,default=.1);p.add_argument('--pd-temperature',type=float,default=4)
 p.add_argument('--bn-lr',type=float,default=.001);p.add_argument('--bn-constraint',type=float,default=.02);p.add_argument('--bn-iters',type=int,default=500)
 p.add_argument('--cl-lambda',type=float,default=1);p.add_argument('--cl-temperature',type=float,default=.1);p.add_argument('--cl-negative-count',type=int,default=None)
 p.add_argument('--quantizer-search-steps',type=int,default=100);p.add_argument('--quantizer-lp',type=float,default=2.4)
 p.add_argument('--data-overrides',default='');p.add_argument('--train-identity-manifest',default='');p.add_argument('--prepared-source-run',default='')
 p.add_argument('--purpose',choices=['engineering_pilot','paper_run'],default='engineering_pilot');p.add_argument('--prepare-only',action='store_true');p.add_argument('--device',default='cuda:0')
 return p.parse_args()

def validate_args(a):
 if min(a.batch_size,a.num_samples,a.iterations,a.bn_iters,a.quantizer_search_steps)<=0 or a.workers<0 or a.num_samples%a.batch_size:raise ValueError('Invalid batch/sample/iteration counts')
 if min(a.weight_lr,a.activation_lr,a.pd_lambda_denom,a.pd_temperature,a.bn_lr,a.bn_constraint,a.quantizer_lp,a.cl_temperature)<=0:raise ValueError('Invalid positive parameter')
 if a.cl_lambda<0 or a.reconstruction_p<=0 or not 0<=a.warmup<1 or not 0<=a.input_prob<=1 or not 0<=a.activation_drop_prob<=1:raise ValueError('Invalid objective parameter')
 if a.cl_negative_count is not None and a.cl_negative_count<1:raise ValueError('CL negative count must be positive or omitted')
 if a.method=='cl' and a.input_prob==1:raise ValueError('Recovered CL branch requires input_prob below1')
 if a.expected_weight_sha and sha256(a.weight_path)!=a.expected_weight_sha:raise ValueError('Pretrained weight SHA mismatch')
 if a.purpose=='paper_run':
  expected={'batch_size':64,'num_samples':1024,'iterations':20000,'weight_lr':.003,'activation_lr':.00004,'rounding_weight':.01,'b_start':20,'b_end':2,'warmup':.2,'reconstruction_p':2,'activation_drop_prob':.5,'input_prob':.5,'cache_device':'cuda','pd_lambda_denom':.1,'pd_temperature':4,'bn_lr':.001,'bn_constraint':.02,'bn_iters':500,'quantizer_search_steps':100,'quantizer_lp':2.4,'cl_lambda':1,'cl_temperature':.1,'cl_negative_count':None}
  if any(getattr(a,k)!=v for k,v in expected.items()):raise ValueError('Unreviewed PD/CL paper profile')
  if not a.prepare_only:
   if not (a.train_identity_manifest and a.prepared_source_run):
    raise ValueError('Paper calibration requires canonical and prepared input data')


def validation(b,phase,loader,model,device):
 recording_hooks.ACTIVE.validation_index=0 if phase=='FP32_before' else 1
 return float(validate_with_records(b.original.validate_model,loader,model,device))

def reconstruct(b,q,fp,data,a):
 kwargs={'cali_data':data,'batch_size':a.batch_size,'iters':a.iterations,'weight':a.rounding_weight,'b_range':(a.b_start,a.b_end),'warmup':a.warmup,'p':a.reconstruction_p,'opt_mode':'mse','lr':a.activation_lr,'input_prob':a.input_prob,'keep_gpu':a.cache_device=='cuda','lamb_r':a.pd_lambda_denom,'T':a.pd_temperature,'bn_lr':a.bn_lr,'lamb_c':a.bn_constraint}
 if a.method=='cl':kwargs.update(use_cl_calib=True,cl_lambda=a.cl_lambda,cl_tau=a.cl_temperature,cl_num_neg=a.cl_negative_count)
 units=[]
 def walk(qnode,fnode,prefix=''):
  qchildren=list(qnode.named_children());fchildren=list(fnode.named_children())
  if [n for n,_ in qchildren]!=[n for n,_ in fchildren]:raise ValueError('Quantized/FP topology mismatch')
  for (name,module),(_,fmodule) in zip(qchildren,fchildren):
   full=prefix+'.'+name if prefix else name
   if isinstance(module,(b.QuantModule,b.BaseQuantBlock)):
    (b.layer if isinstance(module,b.QuantModule) else b.block)(q,fp,module,fmodule,**kwargs);units.append(full)
   else:walk(module,fmodule,full)
 walk(q,fp)
 if not units or len(units)!=len(set(units)):raise RuntimeError('Incomplete or duplicate baseline reconstruction units')
 return units

def execute(b,a,arc):
 device=torch.device(a.device)
 if device.type!='cuda' or not torch.cuda.is_available():raise ValueError('Recovered calibration requires CUDA')
 torch.cuda.set_device(device)
 retained_runtime.configure({'data_overrides':a.data_overrides,'val_identity_manifest':a.val_identity_manifest,'train_identity_manifest':a.train_identity_manifest})
 pdcl_runtime.configure({'weight_lr':a.weight_lr,'bn_iters':a.bn_iters,'quantizer_steps':a.quantizer_search_steps,'quantizer_lp':a.quantizer_lp})
 train,val=build_imagenet_data(a.data_dir,batch_size=a.batch_size,workers=a.workers)
 cnn=getattr(b.hub,a.arch)(pretrained=False);identity=load_weights(cnn,a.weight_path)
 arc.emit('pretrained_container',{'weight_file_sha256':a.expected_weight_sha,**identity})
 cnn=cnn.to(device).eval();fp_cnn=copy.deepcopy(cnn)
 wp={'n_bits':a.weight_bits,'channel_wise':True,'scale_method':'mse'};ap={'n_bits':a.activation_bits,'channel_wise':False,'scale_method':'mse','leaf_param':True,'prob':a.activation_drop_prob}
 fp=b.QuantModel(fp_cnn,wp,ap,is_fusing=False).to(device).eval();fp.set_quant_state(False,False)
 q=b.QuantModel(cnn,wp,ap).to(device).eval();q.set_first_last_layer_to_8bit();q.disable_network_output_quantization()
 policy=[]
 for name,module in q.named_modules():
  if isinstance(module,b.QuantModule):policy.append({'unit':name,'weight_bits':module.weight_quantizer.n_bits,'activation_bits':module.act_quantizer.n_bits,'activation_disabled':module.disable_act_quant})
  elif isinstance(module,b.BaseQuantBlock):policy.append({'unit':name,'block_activation_bits':module.act_quantizer.n_bits})
 arc.emit('quantization_policy',{'modules':policy,'source':'actual instantiated native quantizers; no inferred first/last-layer convention'})
 before=rng_state();fp_top1=validation(b,'FP32_before',val,fp,device);restore_rng(before)
 data,labels=b.original.get_train_samples(train,a.num_samples);save_calibration_records(train,data,labels);arc.save_tensor('calibration_tensor.pt',{'images':data,'labels':labels})
 if a.prepared_source_run:
  prepared=torch.load(Path(a.prepared_source_run)/'calibration_tensor.pt',map_location='cpu',weights_only=True)
  if not torch.equal(data,prepared['images']) or not torch.equal(labels,prepared['labels']):raise ValueError('Prepared baseline calibration inputs differ')
 if a.prepare_only:return {'method':a.method,'prepared':True,'seed':a.seed}
 joint.mark("native_initialization")
 recording_hooks.bind_models(q,fp);b.initialize(q)
 joint.mark("joint_reconstruction")
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 units=reconstruct(b,q,fp,data,a)
 torch.cuda.synchronize();seconds=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/1024**2
 joint.mark("final_validation_and_checkpoint")
 q.set_quant_state(True,True);top1=validation(b,'quantized_final',val,q,device)
 arc.save_tensor('final_quantized_checkpoint.pt',{'format':'pdcl_quantized_v1','method':a.method,'model':q,'effective_config':vars(a)})
 return {'method':a.method,'architecture':a.arch,'seed':a.seed,'weight_bits':a.weight_bits,'activation_bits':a.activation_bits,'fp32_top1':fp_top1,'quantized_top1':top1,'units':units,'main_steps':len(units)*a.iterations,'BN_steps':len(units)*(a.num_samples//a.batch_size)*a.bn_iters,'calibration_seconds':seconds,'peak_memory_mib':peak,'head_policy':'original baseline reconstructs stem and classifier; retain original first/last quantization policy','resource_comparison_accepted':False}

def main():
 a=arguments();validate_args(a);b=backend(a.method);b.original.seed_all(a.seed)
 enabled=os.environ.get("HMA_JOINT_RESOURCE_TRACE")=="1" and not a.prepare_only
 arc=Archive(a.output_dir,{**vars(a),**({"joint_resource_trace":True} if enabled else {})})
 try:
  with recording_hooks.recording(arc), joint.recording(arc,a.device,enabled) as trace:
   result=execute(b,a,arc)
  if trace is not None:
   result["joint_resources"]={
    "native_calibration_sequence":trace.summary(['native_initialization', 'joint_reconstruction']),
    "executed_run":trace.summary([row["phase"] for row in trace.rows]),
   }
  arc.finish('prepared' if a.prepare_only else 'completed',result);print(json.dumps(result),flush=True)
 except BaseException as error:
  (arc.root/'traceback.txt').write_text(traceback.format_exc());arc.finish('failed',{'error_type':type(error).__name__});raise

if __name__=='__main__':main()

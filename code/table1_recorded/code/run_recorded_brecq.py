"""Recovered BRECQ two-phase calibration with complete passive records."""
from pathlib import Path
import sys
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE/'brecq_module_logging'))
import argparse,copy,json,os,random,time,traceback
import numpy as np
import torch
import hubconf
import main_imagenet as original
from quant.quant_model import QuantModel
from quant.quant_layer import QuantModule
from quant.quant_block import BaseQuantBlock
from quant.layer_recon import layer_reconstruction
from quant.block_recon import block_reconstruction
import brecq_runtime,brecq_recording_hooks,recording_hooks,retained_runtime
from recorded_data import build_imagenet_data,save_calibration_records
from recorded_validation import validate_with_records
import joint_resource_trace as joint
from archive_runtime import Archive,rng_state,restore_rng,sha256
from pretrained_state import load_weights

def arguments():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--arch',choices=['resnet18','resnet50','mobilenetv2','mnasnet','regnetx_600m','regnetx_3200m'],required=True)
 for key in ['data-dir','weight-path','output-dir']:p.add_argument('--'+key,required=True)
 p.add_argument('--expected-weight-sha', default='')
 p.add_argument('--seed',type=int,default=1005);p.add_argument('--weight-bits',type=int,choices=[2,4],default=2);p.add_argument('--activation-bits',type=int,choices=[2,4],default=2)
 p.add_argument('--batch-size',type=int,default=64);p.add_argument('--reconstruction-batch-size',type=int,default=64);p.add_argument('--workers',type=int,default=4)
 p.add_argument('--num-samples',type=int,default=1024);p.add_argument('--initialization-samples',type=int,default=64)
 p.add_argument('--weight-iters',type=int,default=20000);p.add_argument('--activation-iters',type=int,default=5000)
 p.add_argument('--weight-lr',type=float,default=.003);p.add_argument('--activation-lr',type=float,default=.00004)
 p.add_argument('--rounding-weight',type=float,default=.01);p.add_argument('--b-start',type=float,default=20);p.add_argument('--b-end',type=float,default=2);p.add_argument('--warmup',type=float,default=.2)
 p.add_argument('--weight-loss-p',type=float,default=2);p.add_argument('--activation-loss-p',type=float,default=2.4)
 p.add_argument('--quantizer-search-steps',type=int,default=80);p.add_argument('--quantizer-shrink-step',type=float,default=.01);p.add_argument('--quantizer-lp',type=float,default=2.4)
 p.add_argument('--data-overrides',default='');p.add_argument('--val-identity-manifest',required=True);p.add_argument('--train-identity-manifest',default='')
 p.add_argument('--prepared-source-run',default='');p.add_argument('--prepare-only',action='store_true')
 p.add_argument('--device',default='cuda:0');p.add_argument('--purpose',choices=['paper_run','engineering_pilot'],default='engineering_pilot')
 return p.parse_args()

def validate_args(a):
 if min(a.batch_size,a.reconstruction_batch_size,a.num_samples,a.initialization_samples,a.weight_iters,a.activation_iters,a.quantizer_search_steps)<=0 or a.workers<0:raise ValueError('Invalid counts')
 if a.num_samples%a.reconstruction_batch_size or a.num_samples%a.batch_size:raise ValueError('Use complete calibration batches for original BRECQ')
 if a.initialization_samples>a.num_samples:raise ValueError('Initialization exceeds calibration inputs')
 if min(a.weight_lr,a.activation_lr,a.weight_loss_p,a.activation_loss_p,a.quantizer_lp)<=0:raise ValueError('Invalid optimization parameter')
 if not 0<a.quantizer_shrink_step*(a.quantizer_search_steps-1)<1:raise ValueError('Quantizer search must retain a positive range')
 if a.expected_weight_sha and sha256(a.weight_path)!=a.expected_weight_sha:raise ValueError('Pretrained weight SHA mismatch')
 if a.purpose=='paper_run':
  expected={'batch_size':64,'reconstruction_batch_size':64,'num_samples':1024,'initialization_samples':64,'weight_iters':20000,'activation_iters':5000,'weight_lr':.003,'activation_lr':.00004,'rounding_weight':.01,'b_start':20,'b_end':2,'warmup':.2,'weight_loss_p':2,'activation_loss_p':2.4,'quantizer_search_steps':80,'quantizer_shrink_step':.01,'quantizer_lp':2.4}
  if any(getattr(a,k)!=v for k,v in expected.items()):raise ValueError('Unreviewed BRECQ paper settings')
  if not a.prepare_only:
   if not a.train_identity_manifest or not a.prepared_source_run:raise ValueError('Paper calibration requires canonical and prepared input gates')


def validation(arc,phase,loader,model,device):
 # The shared observer's existing names are retained with an explicit semantic map.
 index={'FP32_before':0,'weight_only':2,'quantized_final':1}[phase]
 recording_hooks.ACTIVE.validation_index=index
 arc.emit('validation_phase_mapping',{'semantic_phase':phase,'stored_phase':phase if index in [0,1] else 'validation_2'})
 return float(validate_with_records(original.validate_model,loader,model,device))

def reconstruct(model,data,args,activation):
 expected=[];executed=[]
 def walk(module,prefix=''):
  for name,child in module.named_children():
   full=prefix+'.'+name if prefix else name
   if isinstance(child,(QuantModule,BaseQuantBlock)):
    if child.ignore_reconstruction:continue
    expected.append(full)
    kwargs={'cali_data':data,'batch_size':args.reconstruction_batch_size,'iters':args.activation_iters if activation else args.weight_iters,'act_quant':activation,'opt_mode':'mse','multi_gpu':False}
    if activation:kwargs.update(lr=args.activation_lr,p=args.activation_loss_p)
    else:kwargs.update(weight=args.rounding_weight,asym=True,b_range=(args.b_start,args.b_end),warmup=args.warmup,p=args.weight_loss_p)
    (layer_reconstruction if isinstance(child,QuantModule) else block_reconstruction)(model,child,**kwargs);executed.append(full)
   else:walk(child,full)
 walk(model)
 if executed!=expected or not executed:raise RuntimeError('BRECQ reconstruction topology incomplete')
 return executed

def execute(a,arc):
 device=torch.device(a.device)
 if device.type!='cuda' or not torch.cuda.is_available():raise ValueError('Recovered BRECQ requires CUDA')
 torch.cuda.set_device(device)
 retained_runtime.configure({'data_overrides':a.data_overrides,'val_identity_manifest':a.val_identity_manifest,'train_identity_manifest':a.train_identity_manifest})
 brecq_runtime.configure({'weight_lr':a.weight_lr,'quantizer_steps':a.quantizer_search_steps,'quantizer_shrink_step':a.quantizer_shrink_step,'quantizer_lp':a.quantizer_lp})
 train,val=build_imagenet_data(a.data_dir,batch_size=a.batch_size,workers=a.workers)
 cnn=getattr(hubconf,a.arch)(pretrained=False)
 identity=load_weights(cnn,a.weight_path);arc.emit('pretrained_container',{'weight_file_sha256':a.expected_weight_sha,**identity});cnn=cnn.to(device).eval()
 # BRECQ originally samples before any full FP validation. The additional FP
 # evidence pass must not consume the RNG that selects its calibration inputs.
 before=rng_state();fp=validation(arc,'FP32_before',val,cnn,device);restore_rng(before)
 qnn=QuantModel(cnn,{'n_bits':a.weight_bits,'channel_wise':True,'scale_method':'mse'},{'n_bits':a.activation_bits,'channel_wise':False,'scale_method':'mse','leaf_param':True}).to(device).eval()
 qnn.set_first_last_layer_to_8bit();brecq_recording_hooks.bind(qnn)
 data=original.get_train_samples(train,a.num_samples)
 labels=torch.tensor([r['identity']['label'] for r in train.records[:len(data)]],dtype=torch.long)
 save_calibration_records(train,data,labels);arc.save_tensor('calibration_tensor.pt',{'images':data,'labels':labels})
 if a.prepared_source_run:
  prepared=torch.load(Path(a.prepared_source_run)/'calibration_tensor.pt',map_location='cpu',weights_only=True)
  if not torch.equal(data,prepared['images']) or not torch.equal(labels,prepared['labels']):raise ValueError('Prepared native calibration tensor mismatch')
 if a.prepare_only:return {'prepared':True,'method':'BRECQ','seed':a.seed}
 joint.mark("weight_initialization")
 qnn.set_quant_state(True,False);_=qnn(data[:a.initialization_samples].to(device))
 joint.mark("weight_reconstruction")
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 weights=reconstruct(qnn,data,a,False)
 torch.cuda.synchronize();weight_seconds=time.perf_counter()-start;weight_peak=torch.cuda.max_memory_allocated()/1024**2
 joint.mark("weight_validation_and_activation_initialization")
 qnn.set_quant_state(True,False);weight_top1=validation(arc,'weight_only',val,qnn,device)
 qnn.set_quant_state(True,True)
 with torch.no_grad():_=qnn(data[:a.initialization_samples].to(device))
 qnn.disable_network_output_quantization()
 joint.mark("activation_reconstruction")
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 activations=reconstruct(qnn,data,a,True)
 torch.cuda.synchronize();activation_seconds=time.perf_counter()-start;activation_peak=torch.cuda.max_memory_allocated()/1024**2
 if weights!=activations:raise RuntimeError('Two-phase reconstruction topology differs')
 joint.mark("final_validation_and_checkpoint")
 qnn.set_quant_state(True,True);top1=validation(arc,'quantized_final',val,qnn,device)
 arc.save_tensor('final_quantized_checkpoint.pt',{'format':'brecq_quantized_v1','model':qnn,'effective_config':vars(a)})
 return {'method':'BRECQ','architecture':a.arch,'seed':a.seed,'weight_bits':a.weight_bits,'activation_bits':a.activation_bits,'fp32_top1':fp,'weight_only_top1':weight_top1,'quantized_top1':top1,'weight_units':weights,'activation_units':activations,'weight_steps':len(weights)*a.weight_iters,'activation_steps':len(activations)*a.activation_iters,'weight_calibration_seconds':weight_seconds,'activation_calibration_seconds':activation_seconds,'weight_peak_mib':weight_peak,'activation_peak_mib':activation_peak,'profiler_comparison_accepted':False,'head_policy':'original BRECQ: ignore stem reconstruction, retain classifier reconstruction; first/last precision policy unchanged'}

def main():
 a=arguments();validate_args(a)
 original.seed_all(a.seed)
 enabled=os.environ.get("HMA_JOINT_RESOURCE_TRACE")=="1" and not a.prepare_only
 arc=Archive(a.output_dir,{**vars(a),**({"joint_resource_trace":True} if enabled else {})})
 try:
  with recording_hooks.recording(arc),brecq_recording_hooks.recording(arc), joint.recording(arc,a.device,enabled) as trace:
   result=execute(a,arc)
  if trace is not None:
   result["joint_resources"]={
    "native_calibration_sequence":trace.summary(['weight_initialization', 'weight_reconstruction', 'weight_validation_and_activation_initialization', 'activation_reconstruction']),
    "executed_run":trace.summary([row["phase"] for row in trace.rows]),
   }
  arc.finish('prepared' if a.prepare_only else 'completed',result);print(json.dumps(result),flush=True)
 except BaseException as error:
  (arc.root/'traceback.txt').write_text(traceback.format_exc());arc.finish('failed',{'error_type':type(error).__name__});raise

if __name__=='__main__':main()

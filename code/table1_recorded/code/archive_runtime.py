"""Write experiment settings, numerical logs and checkpoints."""
import gzip,hashlib,importlib.metadata,json,os,platform,random,shlex,sys,time
from pathlib import Path
import numpy as np
import torch


def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def tensor_identity(tensor):
 value = tensor.detach().cpu().contiguous()
 digest = hashlib.sha256(memoryview(value.numpy()).cast('B')).hexdigest()
 return {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': digest}


def record_fields(value):
 if isinstance(value,dict):
  return {key:record_fields(item) for key,item in value.items()
          if 'sha256' not in key.lower() and key not in
          {'expected_weight_sha','source_identity','prepared_input_identity_verified',
           'all_logits_bitwise_identical','all_50000x1000_logits_bitwise_identical'}}
 if isinstance(value,list):
  return [record_fields(item) for item in value]
 return value


def atomic_json(path,data):
 path=Path(path);temp=path.with_name(path.name+'.tmp')
 with temp.open('w',encoding='utf-8') as f:json.dump(record_fields(data),f,ensure_ascii=False,indent=2,allow_nan=False)
 os.replace(temp,path)

def seed_all(seed):
 os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 torch.use_deterministic_algorithms(True)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def rng_state():
 return {'python':random.getstate(),'numpy':np.random.get_state(),'torch_cpu':torch.get_rng_state(),
         'torch_cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

def restore_rng(state):
 random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch_cpu'].cpu())
 if state['torch_cuda']:torch.cuda.set_rng_state_all([s.cpu() for s in state['torch_cuda']])

def environment():
 versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
 release={}
 if Path('/etc/os-release').exists():
  release=dict(line.split('=',1) for line in Path('/etc/os-release').read_text().splitlines() if '=' in line)
 cuda=torch.cuda.is_available(); devices=[{'index':i,'name':torch.cuda.get_device_name(i),'memory_bytes':torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())] if cuda else []
 return {'python':sys.version,'platform':platform.platform(),'os_release':release,'packages':versions,'torch':torch.__version__,
         'cuda_build':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'cuda_usable':cuda,'devices':devices,
         'python_hash_seed':os.environ.get('PYTHONHASHSEED'),'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG'),'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
         'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
         'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32}

class Archive:
 def __init__(self,root,config):
  self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False);self.start=time.monotonic();self.streams={};self.counts={};self.closed=False
  self.logs_only=os.environ.get('PTQ_ARCHIVE_LOGS_ONLY')=='1'
  if self.logs_only:config={**config,'archive_output':'numerical_logs'}
  atomic_json(self.root/'effective_config.json',config);atomic_json(self.root/'command.json',{'argv':sys.argv,'shell_display':shlex.join([sys.executable]+sys.argv),'execution_cwd':str(Path.cwd())})
  env=environment();atomic_json(self.root/'environment.json',env)
  (self.root/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in sorted(env['packages'].items(),key=lambda p:p[0].lower()))+'\n')
  self.emit('events',{'event':'run_start','time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
 def emit(self,name,row):
  if self.closed:raise RuntimeError('Archive already closed')
  if name in {'calibration_source_verification', 'prepared_input_identity_gate'}:return
  if name not in self.streams:self.streams[name]=gzip.open(self.root/(name+'.jsonl.gz'),'at',encoding='utf-8');self.counts[name]=0
  data={'elapsed_seconds':time.monotonic()-self.start,**row};text=json.dumps(record_fields(data),ensure_ascii=False,allow_nan=False,separators=(',',':'))
  self.streams[name].write(text+'\n');self.counts[name]+=1
 def flush(self):
  for f in self.streams.values():f.flush()
 def save_tensor(self,name,value):
  if self.logs_only:
   if name.startswith(('cached_tensors/','blocks/','memory_banks/')) or name=='final_quantized_checkpoint.pt':return
   if name=='calibration_tensor.pt' and os.environ.get('PTQ_ARCHIVE_PREPARATION')!='1':return
  path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.tmp');torch.save(value,temp);os.replace(temp,path)
 def finish(self,status,summary):
  if self.closed:return
  self.emit('events',{'event':'run_end','status':status});self.flush()
  for f in self.streams.values():f.close()
  atomic_json(self.root/'summary.json',{'status':status,'wall_seconds':time.monotonic()-self.start,'record_counts':self.counts,**summary})
  self.closed=True

class StepBuffer:
 """Batch GPU scalar transfers; one row per executed step, no sampling or drops."""
 def __init__(self,archive,unit,columns,flush_rows=128):self.archive=archive;self.unit=unit;self.columns=columns;self.flush_rows=flush_rows;self.metrics=[];self.indices=[];self.steps=[];self.times=[]
 def add(self,step,metrics,indices):
  self.metrics.append(torch.stack([x.detach().float() if torch.is_tensor(x) else torch.tensor(float(x),device=metrics[0].device) for x in metrics]));self.indices.append(indices.detach().cpu().tolist());self.steps.append(step);self.times.append(time.monotonic()-self.archive.start)
  if len(self.metrics)>=self.flush_rows:self.flush()
 def flush(self):
  if not self.metrics:return
  values=torch.stack(self.metrics).cpu().tolist()
  for step,vs,ix,stamp in zip(self.steps,values,self.indices,self.times):self.archive.emit('optimization_steps',{'unit':self.unit,'step':step,'step_observed_elapsed_seconds':stamp,'sample_indices':ix,**dict(zip(self.columns,vs))})
  self.metrics.clear();self.indices.clear();self.steps.clear();self.times.clear();self.archive.flush()

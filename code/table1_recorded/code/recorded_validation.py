import numpy as np
import torch
from pathlib import Path
import recording_hooks

def validate_with_records(original,loader,model,device,print_freq=100):
 if recording_hooks.ACTIVE is None:return original(loader,model,device,print_freq)
 arc=recording_hooks.ACTIVE.archive;index=getattr(recording_hooks.ACTIVE,'validation_index',0);recording_hooks.ACTIVE.validation_index=index+1;phase='FP32_before' if index==0 else 'quantized_final' if index==1 else f'validation_{index}'
 samples=loader.dataset.samples;n=len(samples);logits=None
 if not arc.logs_only:logits=np.lib.format.open_memmap(arc.root/(phase+'_logits.npy'),mode='w+',dtype=np.float32,shape=(n,1000))
 cursor=0;correct1=correct5=0;batch=0
 def observe(_,inputs,output):
  nonlocal cursor,correct1,correct5,batch
  array=output.detach().cpu().numpy()
  if not np.isfinite(array).all():raise FloatingPointError('Nonfinite validation logits')
  _,pred=output.detach().topk(5,1,True,True);rows=pred.cpu().tolist();c1=c5=0
  if logits is not None:logits[cursor:cursor+len(rows)]=array
  for offset,top5 in enumerate(rows):
   path,label=samples[cursor+offset];rel=Path(path).relative_to(Path(loader.dataset.root).parent).as_posix()
   c1+=top5[0]==label;c5+=label in top5
   arc.emit(phase+'_predictions',{'index':cursor+offset,'image_id':rel,'label':label,'top5':top5})
  correct1+=c1;correct5+=c5;cursor+=len(rows);arc.emit(phase+'_batches',{'batch':batch,'n':len(rows),'correct1':c1,'correct5':c5,'cumulative_n':cursor});batch+=1
 handle=model.register_forward_hook(observe)
 try:value=original(loader,model,device,print_freq)
 finally:
  handle.remove()
  if logits is not None:logits.flush()
 if cursor!=50000 or abs(float(value)-100*correct1/cursor)>.0001:raise RuntimeError('Validation coverage/aggregation mismatch')
 arc.emit('validation_summaries',{'phase':phase,'n':cursor,'correct1':correct1,'correct5':correct5,'top1':100*correct1/cursor});return value

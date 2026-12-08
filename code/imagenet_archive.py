"""Exact-image evidence, the recovered preprocessing, and full ImageNet validation."""
from pathlib import Path
import io,hashlib,json,os
import numpy as np
from PIL import Image
import torch
from torchvision import datasets,transforms
from archive_runtime import atomic_json,rng_state,sha256

NORMALIZE=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
def val_transform():return transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),NORMALIZE])
def train_transform():return transforms.Compose([transforms.RandomResizedCrop(224),transforms.RandomHorizontalFlip(),transforms.ToTensor(),NORMALIZE])

class EvidenceImages(torch.utils.data.Dataset):
 def __init__(self,root,transform,override_root=None):
  self.root=Path(root);self.base=datasets.ImageFolder(str(root));self.transform=transform;self.override_root=Path(override_root) if override_root else None
 def __len__(self):return len(self.base.samples)
 def __getitem__(self,index):
  name,target=self.base.samples[index];original=Path(name);override=self.override_root/self.root.name/original.relative_to(self.root) if self.override_root else None
  raw=(override if override is not None and override.is_file() else original).read_bytes()
  with Image.open(io.BytesIO(raw)) as img:image=self.transform(img.convert('RGB'))
  return image,target,index,Path(name).relative_to(self.root).as_posix(),''

@torch.no_grad()
def validate(model,data_root,device,batch_size,workers,archive,phase='validation',save_logits=True,limit=None,data_overrides=None,validation_identity=None):
 ds=EvidenceImages(Path(data_root)/'val',val_transform(),data_overrides)
 if len(ds)!=50000 or len(ds.base.classes)!=1000:raise ValueError('Requires full ImageNet validation: 1000 classes and 50000 images')
 atomic_json(archive.root/(phase+'_classes.json'),ds.base.class_to_idx)
 loader=torch.utils.data.DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=workers,pin_memory=device.type=='cuda')
 model.eval();correct1=correct5=total=0;logits=None
 if save_logits:logits=np.lib.format.open_memmap(archive.root/(phase+'_logits.npy'),mode='w+',dtype=np.float32,shape=(len(ds),1000))
 for batch,(images,targets,indices,names,digests) in enumerate(loader):
  if limit is not None and batch>=limit:break
  if validation_identity is not None:
   for name,label,digest in zip(names,targets.tolist(),digests):
    if validation_identity.get('val/'+name)!=label:
     raise ValueError('Canonical validation image or label differs: '+name)
  output=model(images.to(device,non_blocking=True)); truth=targets.to(device,non_blocking=True)
  if output.shape[1]!=1000 or not torch.isfinite(output).all():raise FloatingPointError('Invalid final logits')
  scores,pred=output.topk(5,dim=1);pred_cpu=pred.cpu().tolist();sc=scores.cpu().tolist();lab=targets.tolist();ix=indices.tolist()
  c1=int((pred[:,0]==truth).sum());c5=int((pred==truth[:,None]).any(1).sum());correct1+=c1;correct5+=c5;total+=len(lab)
  if logits is not None:logits[ix]=output.cpu().numpy()
  for i,n,d,t,p,s in zip(ix,names,digests,lab,pred_cpu,sc):archive.emit(phase+'_predictions',{'index':i,'image_id':n,'label':t,'top5':p,'top5_scores':s})
  archive.emit(phase+'_batches',{'batch':batch,'n':len(lab),'correct1':c1,'correct5':c5,'cumulative_n':total,'cumulative_correct1':correct1,'cumulative_correct5':correct5})
  if batch%100==0:print(f'{phase}: batch={batch} n={total} top1={100*correct1/total:.4f}',flush=True);archive.flush()
 if logits is not None:logits.flush();del logits
 if limit is None and total!=50000:raise RuntimeError('Validation incomplete')
 summary={'n':total,'correct1':correct1,'correct5':correct5,'top1_percent':100*correct1/total,'top5_percent':100*correct5/total,'full_50000':total==50000}
 atomic_json(archive.root/(phase+'_summary.json'),summary);return summary

def prepare_calibration(data_root,count,seed,root,data_overrides=None):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);dest=root/f'calibration_seed{seed}_n{count}.pt'
 if dest.exists():
  bundle=torch.load(dest,map_location='cpu',weights_only=False)
  if bundle['seed']!=seed or len(bundle['images'])!=count:raise ValueError('Calibration identity mismatch')
  return dest
 ds=EvidenceImages(Path(data_root)/'train',train_transform(),data_overrides);val=datasets.ImageFolder(str(Path(data_root)/'val'))
 if len(ds.base.classes)!=1000 or ds.base.class_to_idx!=val.class_to_idx:raise ValueError('Class mapping mismatch')
 generator=torch.Generator().manual_seed(seed);chosen=torch.randperm(len(ds),generator=generator)[:count].tolist()
 images=[];labels=[];manifest=[];states=[]
 for index in chosen:
  states.append(rng_state());image,target,_,name,digest=ds[index];images.append(image);labels.append(target);manifest.append({'dataset_index':index,'image_id':name,'label':target})
 temp=dest.with_suffix('.tmp');torch.save({'images':torch.stack(images),'labels':torch.tensor(labels),'seed':seed,'manifest':manifest,'augmentation_rng':states,'sampling':'randperm independent CPU generator, then recovered random crop+flip in logged RNG order','classes':ds.base.class_to_idx},temp);os.replace(temp,dest)
 atomic_json(dest.with_suffix('.identity.json'),{'path':dest.name,'count':count,'seed':seed,'manifest':manifest,'classes':ds.base.class_to_idx});return dest

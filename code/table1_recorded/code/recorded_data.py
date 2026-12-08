"""Recovered transforms and sampling, with source-image/augmentation evidence."""
from base64 import b64encode
from pathlib import Path
import io,gzip,hashlib,pickle,json
from PIL import Image
import torch
import retained_runtime
from archive_runtime import tensor_identity
import recording_hooks
from retained_module_logging.data.imagenet import build_imagenet_data as original_build

class CanonicalLoader:
 def __init__(self,root,overrides,expected,strict=True):self.root=Path(root);self.overrides=Path(overrides) if overrides else None;self.expected=expected;self.strict=strict;self.last_identity=None
 def __call__(self,path):
  rel=Path(path).relative_to(self.root);alternate=self.overrides/rel if self.overrides else None;source=alternate if alternate is not None and alternate.is_file() else Path(path);raw=source.read_bytes()
  if self.expected and self.strict and rel.as_posix() not in self.expected:raise ValueError('Canonical image mismatch: '+rel.as_posix())
  self.last_identity={'image_id':rel.as_posix(),'override_used':source!=Path(path)}
  with Image.open(io.BytesIO(raw)) as img:return img.convert('RGB')

class RecordedTrainingImages(torch.utils.data.Dataset):
 def __init__(self,base):self.base=base
 def __len__(self):return len(self.base)
 def __getattr__(self,name):
  if name=='base':raise AttributeError(name)
  return getattr(self.base,name)
 def __getitem__(self,index):
  rng_state = torch.get_rng_state()
  image,label=self.base[index];identity=dict(self.base.loader.last_identity);identity.update(dataset_index=index,label=label)
  return image,label,pickle.dumps({'identity':identity,'augmentation_torch_cpu_rng':rng_state.numpy().tobytes()})

class RecordingLoader:
 def __init__(self,loader):self.loader=loader;self.dataset=loader.dataset;self.records=[]
 def __len__(self):return len(self.loader)
 def __iter__(self):
  self.records=[]
  for images,labels,records in self.loader:
   self.records.extend(pickle.loads(x) for x in records)
   yield images,labels

def build_imagenet_data(data_path='',input_size=224,batch_size=64,workers=4,calibration_manifest=''):
 train,val=original_build(data_path=data_path,input_size=input_size,batch_size=batch_size,workers=workers)
 expected={};manifest=retained_runtime.value('val_identity_manifest','')
 if manifest:
  with gzip.open(manifest,'rt') as f:
   for line in f:
    rel,label=line.rstrip().split('\t')[:2];expected[rel]=int(label)
 root=Path(data_path);overrides=retained_runtime.value('data_overrides','')
 train_manifest=retained_runtime.value('train_identity_manifest','');train_expected=json.loads(Path(train_manifest).read_text()) if train_manifest else {}
 train.dataset.loader=CanonicalLoader(root,overrides,train_expected,strict=False)
 val.dataset.loader=CanonicalLoader(root,overrides,expected)
 if len(val.dataset)!=50000 or len(val.dataset.classes)!=1000 or train.dataset.class_to_idx!=val.dataset.class_to_idx:raise ValueError('Requires canonical ImageNet-1K class map and full50000 validation')
 if calibration_manifest:
  # Existing explicit input-manifest mode, not used by native seeded collection.
  wanted=[x.strip() for x in Path(calibration_manifest).read_text().splitlines() if x.strip()];byname={Path(p).name:(p,y) for p,y in train.dataset.samples};selected=[byname[Path(x).name] for x in wanted]
  train.dataset.samples=selected;train.dataset.imgs=selected;train.dataset.targets=[y for _,y in selected]
 wrapped=RecordedTrainingImages(train.dataset)
 loader=torch.utils.data.DataLoader(wrapped,batch_size=batch_size,shuffle=not calibration_manifest,num_workers=workers,pin_memory=True)
 return RecordingLoader(loader),val

def save_calibration_records(loader,images,labels):
 if recording_hooks.ACTIVE is None:return
 records=loader.records[:len(images)];arc=recording_hooks.ACTIVE.archive
 if len(records)!=len(images):raise RuntimeError('Calibration identities missing')
 expected=loader.dataset.loader.expected
 if expected and any(r['identity']['image_id'] not in expected for r in records):raise ValueError('A sampled image path is absent from the calibration sample list')
 arc.emit('calibration_input',{'count':len(images),'images':tensor_identity(images),'labels':tensor_identity(labels),'manifest':[r['identity'] for r in records]})
 for index, record in enumerate(records):
  state = b64encode(record['augmentation_torch_cpu_rng']).decode('ascii')
  arc.emit('calibration_augmentation_rng', {'index': index, 'torch_cpu_state_base64': state})

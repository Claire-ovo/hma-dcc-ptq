"""Full50k FP32 evidence. Environment mismatch is reported, never silently accepted."""
import argparse,gzip,json,traceback
from pathlib import Path
import torch
from archive_runtime import Archive,sha256
from main_hma import seed_all
from paper_models import REGISTRY,load_model
from imagenet_archive import validate

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--arch',choices=REGISTRY,required=True);p.add_argument('--weight-path',required=True);p.add_argument('--expected-weight-sha', default='')
 p.add_argument('--data-dir',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--seed',type=int,default=1005)
 p.add_argument('--batch-size',type=int,default=64);p.add_argument('--workers',type=int,default=4);p.add_argument('--cpu-threads',type=int,default=4)
 p.add_argument('--data-overrides',default='');p.add_argument('--val-identity-manifest');p.add_argument('--device',default='cuda:0');p.add_argument('--purpose',choices=['environment_preflight','paper_validation'],default='environment_preflight')
 args=p.parse_args();torch.set_num_threads(args.cpu_threads);seed_all(args.seed);device=torch.device(args.device)
 if device.type=='cuda':torch.cuda.set_device(device)
 archive=Archive(args.output_dir,vars(args),Path(__file__).parent)
 try:
  model=load_model(args.arch,args.weight_path,args.expected_weight_sha).to(device)
  identity = None
  if args.val_identity_manifest:
   with gzip.open(args.val_identity_manifest, 'rt') as stream:
    identity = {path: int(label) for path, label in
                (line.rstrip().split('\t') for line in stream)}
   if len(identity) != 50000:
    raise ValueError('Expected canonical ImageNet validation manifest with 50,000 rows')
  summary=validate(model,args.data_dir,device,args.batch_size,args.workers,archive,phase='fp32_validation',data_overrides=args.data_overrides,validation_identity=identity)
  env=json.loads((archive.root/'environment.json').read_text());pretty=env['os_release'].get('PRETTY_NAME','').strip('"')
  summary.update(observed_os=pretty,environment_policy='user_authorized_native_per_server_environment',weight_sha256=sha256(args.weight_path),paper_acceptance='accuracy_verified_other_checks_pending',purpose=args.purpose)
  archive.finish('completed',summary);print(json.dumps(summary),flush=True)
 except BaseException as e:
  (archive.root/'traceback.txt').write_text(traceback.format_exc());archive.finish('failed',{'error_type':type(e).__name__});raise
if __name__=='__main__':main()

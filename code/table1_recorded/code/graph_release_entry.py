"""Apply the selected graph-release policy during reconstruction."""
import argparse
import json
import runpy
import sys
from pathlib import Path


def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
 p.add_argument('--threshold-sweep',action='store_true')
 args,remaining=p.parse_known_args()
 purpose=remaining[remaining.index('--purpose')+1] if '--purpose' in remaining else 'paper_run'
 if args.threshold_sweep and purpose!='engineering_pilot':
  raise ValueError('Run the threshold sweep using the sweep protocol')

 import torch
 source=args.source.resolve();sys.path.insert(0,str(source))
 original=torch.Tensor.backward;calls=[0]
 def backward(tensor,*positional,**keyword):
  if keyword.get('retain_graph') is True:
   keyword['retain_graph']=False;calls[0]+=1
  return original(tensor,*positional,**keyword)
 torch.Tensor.backward=backward
 if args.threshold_sweep:
  entry=source/'run_recorded_threshold_sweep.py'
 else:
  entry=source/('run_formal_guarded.py' if '--prepared-source-run' in remaining else 'main_hma.py')
 sys.argv=[str(entry)]+remaining
 try:runpy.run_path(str(entry),run_name='__main__')
 finally:
  torch.Tensor.backward=original
  output=Path(remaining[remaining.index('--output-dir')+1])
  if output.is_dir():
   receipt=(output/'graph_lifetime_adapter.json' if purpose=='engineering_pilot' else output.parent/'formal_graph_lifetime_adapter.json')
   receipt.write_text(json.dumps({'purpose':purpose,'entry':str(entry),'reconstruction_backward_releases':calls[0],'only_override':'explicit retain_graph=True becomes False; other arguments unchanged'},indent=2))


if __name__=='__main__':main()

"""Independently load an owned HMA checkpoint and verify all 50k outputs."""
import argparse,json
from pathlib import Path
import torch
import main_hma as entry
import recording_hooks,retained_runtime
from recorded_data import build_imagenet_data
from archive_runtime import Archive,sha256

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
 run=Path(a.run_dir);config=json.loads((run/'effective_config.json').read_text());checkpoint=Path(config['save_quantized_checkpoint'])
 if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
 device=torch.device(a.device);torch.cuda.set_device(device);entry.seed_all(config['seed'])
 retained_runtime.configure({'data_overrides':config['data_overrides'],'val_identity_manifest':config['val_identity_manifest']})
 arc=Archive(a.output_dir,{'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),'parent_run':str(run),'validation_count_expected':50000},Path(__file__).parent)
 try:
  # Only the checkpoint produced by this isolated source tree is accepted here.
  bundle=torch.load(checkpoint,map_location=device,weights_only=False)
  if bundle.get('format')!='hma_dcc_quantized_v1':raise ValueError('Unsupported owned checkpoint format')
  model=bundle['model'].eval();model.set_quant_state(True,config['act_quant'])
  _,loader=build_imagenet_data(config['data_dir'],batch_size=config['batch_size'],workers=config['workers'])
  with recording_hooks.recording(arc) as recorder:
   recorder.validation_index=1
   accuracy=entry.validate_model(loader,model,device)
  original=run/'quantized_final_logits.npy';replayed=arc.root/'quantized_final_logits.npy'
  equal=sha256(original)==sha256(replayed)
  summary={'top1_percent':accuracy,'full_50000':True,'all_50000x1000_logits_bitwise_identical':equal,'original_logits_sha256':sha256(original),'replayed_logits_sha256':sha256(replayed)}
  if not equal:raise RuntimeError('Independent checkpoint reload does not reproduce all logits bitwise')
  arc.finish('completed',summary);print(json.dumps(summary),flush=True)
 except BaseException as error:
  import traceback
  (arc.root/'traceback.txt').write_text(traceback.format_exc());arc.finish('failed',{'error_type':type(error).__name__});raise

if __name__=='__main__':main()

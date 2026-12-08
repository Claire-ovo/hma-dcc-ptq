"""One native probe forward, with original and QDrop-subtype THOP columns.

This is a counting adapter, not a complete calibration FLOP model. It leaves
the legacy accumulator's returned MAC count unchanged. Full pipeline adoption
requires separate engineering acceptance and an exclusive resource run.
"""
import contextlib

@contextlib.contextmanager
def dual_THOP_probe(record):
 import thop
 from thop.profile import register_hooks
 from thop.vision.basic_hooks import count_convNd,count_linear
 from qdrop.quantization.quantized_module import QConv2d,QLinear
 if QConv2d in register_hooks or QLinear in register_hooks:
  raise ValueError('Native THOP coverage changed; revalidate dual-count derivation')
 original=thop.profile
 def profile(model,inputs,**options):
  options=dict(options)
  if options.pop('custom_ops',None) or options.get('ret_layer_info'):
   raise ValueError('Only the recovered native QDrop profiler invocation is supported')
  additions=[]
  def hook(counter):
   def count(module,x,y):
    before=float(module.total_ops.item());counter(module,x,y)
    additions.append({'type':type(module).__name__,'input_shape':list(x[0].shape),'output_shape':list(y.shape),'MACs':float(module.total_ops.item())-before})
   return count
  complete,parameters=original(model,inputs=inputs,custom_ops={QConv2d:hook(count_convNd),QLinear:hook(count_linear)},**options)
  added=sum(row['MACs'] for row in additions);legacy=complete-added
  if legacy<0 or not additions:raise ValueError('Missing or inconsistent QDrop subtype coverage')
  record({'original_THOP_MACs':legacy,'explicit_QConv_QLinear_THOP_MACs':complete,'added_subtype_MACs':added,'subtype_calls':additions,'probe_forwards':1,'MAC_to_FLOP_factor':2,'native_reconstruction_forward_backward_multiplier':3,'scope':'one copied reconstruction unit, one input sample; excludes uncaptured functional and quantizer operations','paper_values_unchanged':True})
  # The native QDrop caller ignores parameters. Keep its original MAC-based
  # accumulator unchanged, and expose the additional column only in the record.
  return legacy,parameters
 thop.profile=profile
 try:yield
 finally:thop.profile=original

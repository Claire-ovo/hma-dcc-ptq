"""Reuse validated PD/BN records and add CL-Calib's separate sigmoid objective."""
import torch
import recording_hooks as base

save_memory_bank=base.save_memory_bank
finish_reconstruction=base.finish_reconstruction
loss_components=base.loss_components
bn_start=base.bn_start
bn_step=base.bn_step
bn_end=base.bn_end
quantizer_candidate=base.quantizer_candidate

def enter_reconstruction(scope):
 base.enter_reconstruction(scope)
 if base.ACTIVE is not None:
  keys=['use_cl_calib','cl_lambda','cl_tau','cl_num_neg','lamb_r','T','bn_lr','lamb_c','input_prob','batch_size','lr']
  base.ACTIVE.archive.emit('baseline_unit_parameters',{'unit':base.ACTIVE.unit,**{k:scope[k] for k in keys if k in scope}})

def step_start(scope):
 base.step_start(scope)
 if base.ACTIVE is not None:
  base.ACTIVE.pdcl_step=scope['i']+1
  base.ACTIVE.CL_components=None

def cl_objective_components(owner,scope):
 if base.ACTIVE is None:return
 base.ACTIVE.CL_components={'positive_sigmoid_loss':float(scope['pos_loss'].detach()),'negative_sigmoid_loss':float(scope['neg_loss'].detach()),'temperature':owner.tau,'num_negatives_per_anchor':owner.num_neg,'feature_normalization':owner.normalize,'batch_size':scope['B']}

def cl_negative_indices(scope):
 if base.ACTIVE is None:return
 base.ACTIVE.archive.emit('CL_negative_indices',{'unit':base.ACTIVE.unit,'step':base.ACTIVE.pdcl_step,'anchor_index':scope['i'],'negative_selection':scope['idx'].detach().cpu().tolist()})

def optimization_step(scope):
 base.optimization_step(scope)
 if base.ACTIVE is None:return
 if scope.get('use_cl_calib'):
  details=base.ACTIVE.CL_components
  if details is None:raise RuntimeError('CL-Calib raw loss components were not recorded')
  base.ACTIVE.archive.emit('CL_optimization_components',{'unit':base.ACTIVE.unit,'step':scope['i']+1,'scaled_CL_loss':float(scope['cl_loss'].detach()),'CL_lambda':scope['cl_lambda'],**details})

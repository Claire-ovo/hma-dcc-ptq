"""Metadata around the retained legacy profiler; no invented complete FLOP total."""
CURRENT_UNIT=None
EVENTS={}
BANKS={}
def reset():EVENTS.clear();BANKS.clear()
def report():
 return {'actual_unit_budgets':EVENTS,'complete_calibration_flops':None,'legacy_estimator_scope':'Original THOP code preserved in retained modules; known functional-convolution/PD-tail coverage limitations. Raw reported estimate is kept separately.','recording':'all steps including PD, BN input correction, rounding, activation optimization, InfoNCE; no component removed'}

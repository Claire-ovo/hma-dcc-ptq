"""Metadata around the retained legacy profiler; no invented complete FLOP total."""
from pathlib import Path
import hashlib
CURRENT_UNIT=None
EVENTS={}
BANKS={}
def reset():EVENTS.clear();BANKS.clear()
def source_identity(entry):
 root=Path(entry).resolve().parent
 return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*.py')) if '__pycache__' not in p.parts}
def report():
 return {'actual_unit_budgets':EVENTS,'complete_calibration_flops':None,'legacy_estimator_scope':'Original THOP code preserved in retained modules; known functional-convolution/PD-tail coverage limitations. Raw reported estimate is kept separately.','recording':'all steps including PD, BN input correction, rounding, activation optimization, InfoNCE; no component removed'}

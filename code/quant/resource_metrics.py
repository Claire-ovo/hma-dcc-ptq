"""Measured operator scope; never presented as complete calibration FLOPs."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import time
import torch
from torch.utils.flop_counter import FlopCounterMode

CURRENT_UNIT = None
EVENTS = {}
BANKS = {}
SCOPE = ('sampled actual Conv2d/matmul forward and backward during phase2 optimization, '
         'including executed PD/InfoNCE paths; excludes routing, caching, elementwise and optimizer work')

def reset():
    EVENTS.clear()
    BANKS.clear()

@contextmanager
def observe_iteration(index, iterations):
    if index not in {0, min(iterations-1, int(iterations*.2)+1), iterations-1}:
        yield
        return
    with FlopCounterMode(display=False) as counter:
        yield
    value = int(counter.get_total_flops())
    row = EVENTS.setdefault(CURRENT_UNIT, {'iterations': iterations, 'samples': []})
    row['samples'].append({'iteration': index, 'flops': value})


def bank_start():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def record_bank(tensor, start):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    BANKS[CURRENT_UNIT] = {
        'enabled': tensor is not None,
        'shape': list(tensor.shape) if tensor is not None else None,
        'storage_bytes': tensor.numel()*tensor.element_size() if tensor is not None else 0,
        'build_seconds': time.perf_counter()-start if tensor is not None else 0,
        'scope': 'bank tensor storage only; build time is already included in phase2 time',
    }


def report():
    estimates=[]
    for row in EVENTS.values():
        values = [sample['flops'] for sample in row['samples']]
        invariant = bool(values) and len(set(values)) == 1 and values[0] > 0
        row['sample_cost_invariant'] = invariant
        row['estimated_optimization_flops'] = values[0]*row['iterations'] if invariant else None
        estimates.append(row['estimated_optimization_flops'])
    return {'scope': SCOPE, 'units': EVENTS, 'banks': BANKS,
            'estimated_optimization_flops': sum(estimates) if estimates and all(x is not None for x in estimates) else None,
            'complete_calibration_flops': None,
            'energy_joules': None,
            'peak_memory_units': 'MiB (bytes / 2**20)',
            'estimate_policy': 'three sampled iterations; extrapolate only if samples have identical positive counts'}


def source_identity(entry):
    root=Path(entry).resolve().parent
    files=[root/'main_hmadcc.py', *root.joinpath('quant').glob('*.py'),
           *root.joinpath('models').glob('*.py'), *root.joinpath('data').glob('*.py')]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

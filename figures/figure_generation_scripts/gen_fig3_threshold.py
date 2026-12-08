"""Plot Figure 3 (threshold sensitivity) from the six-point sweep acceptance."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
source = ap.add_mutually_exclusive_group(required=True)
source.add_argument('--sweep', type=Path)
source.add_argument('--historical-sweep', type=Path)
ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
if a.historical_sweep:
    with a.historical_sweep.open(newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: float(row['Threshold']))
    th = [float(row['Threshold']) for row in rows]
    top1 = [float(row['Accuracy']) for row in rows]
    hours = [float(row['Time_h']) for row in rows]
    tflops = [float(row['FLOPs']) / 1e12 for row in rows]
    status = 'historical_threshold_sweep'
    time_label = 'Archived calibration time'
else:
    data = json.loads(a.sweep.read_text())
    rows = sorted(data['results'], key=lambda row: row['threshold'])
    th = [row['threshold'] for row in rows]
    top1 = [row['quantized_top1'] for row in rows]
    hours = [row['phase2_wall_seconds'] / 3600 for row in rows]
    tflops = [row.get('legacy_THOP_estimate_FLOPs', 0) / 1e12 for row in rows]
    status = data.get('status')
    time_label = 'Phase-2 calibration time'

a.output.mkdir(parents=True, exist_ok=False)
fig, ax1 = plt.subplots(figsize=(5.4, 3.4), layout='constrained')
ax1.plot(th, top1, 'o-', color='tab:red', label='Top-1 accuracy')
ax1.set_xlabel('Sensitivity threshold (eta)')
ax1.set_ylabel('Top-1 accuracy (%)', color='tab:red')
ax1.tick_params(axis='y', labelcolor='tab:red')
best = max(range(len(top1)), key=lambda i: top1[i])
ax1.annotate('Optimal balance\neta=%.1f' % th[best], xy=(th[best], top1[best]),
             xytext=(0.42, 0.16), textcoords='axes fraction',
             arrowprops=dict(arrowstyle='->', color='black'))
ax2 = ax1.twinx()
ax2.plot(th, hours, 's--', color='tab:blue', label=time_label)
ax2.set_ylabel('Calibration time (hours)', color='tab:blue')
ax2.tick_params(axis='y', labelcolor='tab:blue')
for ext in ('pdf', 'png'):
    fig.savefig(a.output / ('figure3_threshold_sensitivity.' + ext), dpi=300)
plt.close(fig)
prov = {
    'purpose': 'archived_coordinates' if a.historical_sweep else
               'reproduced_Figure3_data_not_a_claim_of_paper_numeric_identity',
    'sweep_status': status,
    'thresholds': th, 'top1_percent': top1, 'phase2_hours': hours, 'legacy_TFLOPs': tflops,
    'selected_eta': th[best], 'selected_top1': top1[best],
    'matplotlib': matplotlib.__version__,
}
(a.output / 'projection_provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
print(json.dumps({'output': str(a.output), 'points': len(th), 'selected': (th[best], top1[best])}))

"""Plot Figure 3 (threshold sensitivity) from the six-point sweep acceptance."""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--sweep', type=Path, required=True)
ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
data = json.loads(a.sweep.read_text())
rows = sorted(data['results'], key=lambda r: r['threshold'])
th = [r['threshold'] for r in rows]
top1 = [r['quantized_top1'] for r in rows]
hours = [r['phase2_wall_seconds'] / 3600 for r in rows]
tflops = [r.get('legacy_THOP_estimate_FLOPs', 0) / 1e12 for r in rows]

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
ax2.plot(th, hours, 's--', color='tab:blue', label='Phase-2 calibration time')
ax2.set_ylabel('Calibration time (hours)', color='tab:blue')
ax2.tick_params(axis='y', labelcolor='tab:blue')
for ext in ('pdf', 'png'):
    fig.savefig(a.output / ('figure3_threshold_sensitivity.' + ext), dpi=300)
plt.close(fig)
prov = {
    'purpose': 'reproduced_Figure3_data_not_a_claim_of_paper_numeric_identity',
    'sweep_status': data.get('status'),
    'thresholds': th, 'top1_percent': top1, 'phase2_hours': hours, 'legacy_TFLOPs': tflops,
    'selected_eta': th[best], 'selected_top1': top1[best],
    'matplotlib': matplotlib.__version__,
}
(a.output / 'projection_provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
print(json.dumps({'output': str(a.output), 'points': len(th), 'selected': (th[best], top1[best])}))

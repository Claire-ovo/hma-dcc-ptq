"""Export measured block metrics and draw the four panels of Figure 2."""
import argparse,collections,csv,gzip,json,math,sys
from pathlib import Path

FIGURE_ARCHITECTURES=['resnet18','resnet50','mobilenetv2','mnasnet']
TITLES=['ResNet-18','ResNet-50','MobileNetV2','MNASNet']

def load_rows(path):
 with gzip.open(path,'rt') as f:return [json.loads(line) for line in f]
def category(h,p,threshold):
 return ('both' if p>=threshold else 'curvature_only') if h>=threshold else ('perturbation_only' if p>=threshold else 'robust')

def derive(probes,routing,threshold,zero_conv_units=()):
 groups=collections.defaultdict(list)
 for row in probes:
  value=row['z_H_z']
  if not math.isfinite(value):raise ValueError('Nonfinite raw probe')
  groups[row['convolution_weight']].append((row['probe'],value))
 if not groups or any([index for index,_ in values]!=list(range(20)) for values in groups.values()):raise ValueError('Every convolution needs exactly20 unique ordered probes')
 traces={name:abs(sum(value for _,value in values)/20) for name,values in groups.items()}
 if not routing or len({r['unit'] for r in routing})!=len(routing):raise ValueError('Missing or duplicate routing blocks')
 hmin,hmax=min(r['curvature_raw'] for r in routing),max(r['curvature_raw'] for r in routing)
 pmin,pmax=min(r['perturbation_raw'] for r in routing),max(r['perturbation_raw'] for r in routing)
 result=[]
 for i,row in enumerate(routing):
  unit=row['unit'];values=[v for n,v in traces.items() if n==unit or n.startswith(unit+'.')]
  if not values and unit not in zero_conv_units:raise ValueError('Routing block has no convolution: '+unit)
  h=max(values,default=0.0);p=row['perturbation_raw'];hn=(h-hmin)/(hmax-hmin+1e-8);pn=(p-pmin)/(pmax-pmin+1e-8);score=max(hn,pn)
  for k,value in [('curvature_raw',h),('curvature_normalized',hn),('perturbation_normalized',pn),('hma_score',score)]:
   if not math.isfinite(value) or not math.isclose(value,row[k],rel_tol=0,abs_tol=1e-8):raise ValueError('Saved route does not match raw probes: '+unit+'/'+k)
  sensitive=score>=threshold
  if type(row['sensitive']) is not bool or row['sensitive']!=sensitive:raise ValueError('Recorded routing decision differs from inclusive threshold')
  result.append({'block_index':i,'unit':unit,'curvature_raw':h,'perturbation_raw':p,'curvature_normalized':hn,'perturbation_normalized':pn,'hma_score':score,'sensitive':sensitive,'category':category(hn,pn,threshold)})
 return result

def write_csv(path,rows):
 with path.open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)

def export_diagnostics(run, output):
    config = json.loads((run / 'effective_config.json').read_text())
    discovery = json.loads((run / 'discovery.json').read_text())
    summary = json.loads((run / 'summary.json').read_text())
    if summary['status'] not in ('discovered', 'completed'):
        raise ValueError('Use a completed diagnostic run')
    sources = ('hutchinson_probes.jsonl.gz', 'routing_details.jsonl.gz', 'effective_config.json', 'discovery.json')
    probes = load_rows(run / sources[0])
    architecture = config['arch']
    zero_convs = ('model.classifier.1',) if architecture in ('mobilenetv2', 'mnasnet') else ()
    blocks = derive(probes, load_rows(run / sources[1]), config['hma_threshold'], zero_convs)
    if discovery['route'] != {row['unit']: row['sensitive'] for row in blocks}:
        raise ValueError('Exported route differs from the saved diagnostic')
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / 'blocks.csv', blocks)
    write_csv(output / 'probes.csv', [
        {key: row[key] for key in ('convolution_weight', 'probe', 'z_H_z')} for row in probes
    ])
    export = {
        'architecture': architecture, 'seed': config['seed'],
        'precision': f"W{config['n_bits_w']}A{config['n_bits_a']}",
        'threshold': config['hma_threshold'], 'probes_per_convolution': config['hessian_samples'],
        'blocks': blocks,
    }
    file = output / 'export.json'
    file.write_text(json.dumps(export, indent=2) + '\n')
    return {'export': str(file), 'blocks': len(blocks), 'probes': len(probes)}


def plot(paths,output,preview=False):
 panels=[json.loads(path.read_text()) for path in paths]
 if preview:
  if len(panels)!=1 or panels[0]['architecture'] not in FIGURE_ARCHITECTURES:raise ValueError('Preview requires exactly one Figure2 architecture')
 elif [d['architecture'] for d in panels]!=FIGURE_ARCHITECTURES or len({d['seed'] for d in panels})!=1:raise ValueError('Figure2 requires all four architectures in declared order and one explicitly chosen common seed')
 for path,data in zip(paths,panels):
  if data['threshold']!=.4 or data['probes_per_convolution']!=20 or data['precision']!='W2A2':raise ValueError('Unreviewed figure protocol')
  with (path.parent/'blocks.csv').open(newline='') as stream:csv_blocks=list(csv.DictReader(stream))
  if len(csv_blocks)!=len(data['blocks']) or any({k:str(v) for k,v in row.items()}!=saved for row,saved in zip(data['blocks'],csv_blocks)):raise ValueError('Plotted JSON coordinates differ from exported CSV')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle
 plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':7,'axes.titlesize':8,'axes.labelsize':7,'legend.fontsize':6,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 count=len(panels);fig,axes=plt.subplots(2,count,squeeze=False,figsize=((3.5 if preview else 7.1),4.1),layout='constrained')
 styles={'robust':('#009E73','o'),'curvature_only':('#0072B2','^'),'perturbation_only':('#D55E00','s'),'both':('#CC79A7','D')}
 for col,data in enumerate(panels):
  title=TITLES[FIGURE_ARCHITECTURES.index(data['architecture'])]
  if preview:title+=' (partial preview; seed '+str(data['seed'])+')'
  blocks=data['blocks'];threshold=data['threshold'];ax=axes[0,col]
  for field,label,color,marker in [('curvature_normalized','Curvature','#0072B2','o'),('perturbation_normalized','Perturbation','#D55E00','s')]:
   ax.plot([r['block_index'] for r in blocks],[r[field] for r in blocks],color=color,marker=marker,markersize=2,linewidth=.8,label=label)
  ax.set(title=title,xlabel='Block index',ylabel='Normalized score' if col==0 else '',ylim=(-.04,1.04));ax.axhline(threshold,color='.4',ls='--',lw=.6);ax.grid(alpha=.15)
  ax=axes[1,col]
  ax.add_patch(Rectangle((0,0),threshold,threshold,color='#009E73',alpha=.08))
  ax.add_patch(Rectangle((0,threshold),1,1-threshold,color='#D55E00',alpha=.05))
  ax.add_patch(Rectangle((threshold,0),1-threshold,threshold,color='#D55E00',alpha=.05))
  for key,(color,marker) in styles.items():
   selected=[r for r in blocks if r['category']==key]
   ax.scatter([r['curvature_normalized'] for r in selected],[r['perturbation_normalized'] for r in selected],c=color,marker=marker,s=15,label=key.replace('_',' '))
  ax.axvline(threshold,color='.4',ls='--',lw=.6);ax.axhline(threshold,color='.4',ls='--',lw=.6)
  ax.set(xlabel='Normalized curvature' if not preview else 'Normalized block curvature proxy',ylabel='Normalized perturbation' if col==0 else '',xlim=(-.04,1.04),ylim=(-.04,1.04));ax.set_aspect('equal')
 for row,loc in [(0,'outside upper center'),(1,'outside lower center')]:
  handles,labels=axes[row,0].get_legend_handles_labels()
  fig.legend(handles,labels,loc=loc,ncol=len(labels) if not preview else 2,frameon=False)
 output.mkdir(parents=True,exist_ok=False)
 name='fig_hybrid_metrics_preview' if preview else 'fig_hybrid_metrics'
 for ext in ['pdf','png']:fig.savefig(output/(name+'.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
 return {'output': str(output), 'seed': panels[0]['seed'], 'panels': len(panels)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--diagnostics', type=Path)
    mode.add_argument('--panels', type=Path, nargs=4)
    mode.add_argument('--preview', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.diagnostics:
        result = export_diagnostics(args.diagnostics, args.output)
    else:
        result = plot([args.preview] if args.preview else args.panels, args.output,
                      preview=bool(args.preview))
    print(json.dumps(result))


if __name__=='__main__':main()

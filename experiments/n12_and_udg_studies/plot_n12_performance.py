"""Plot saved MPS readout only; no quantum propagation or probability repair."""
from pathlib import Path
import sys,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main(stage,output=None,reference=None):
    evaluation=stage/'evaluation'
    output=Path(output) if output is not None else evaluation
    output.mkdir(parents=True,exist_ok=True)
    methods=rows(evaluation/'methods.csv');tops=rows(evaluation/'top10.csv')
    pulse=rows(stage/'train/best_pulse.csv');history=rows(stage/'train/history.csv')
    initial_pulse=rows(stage/'input/pulse.csv')
    geometry=rows(evaluation/'geometry.csv');edges=rows(evaluation/'edges.csv')
    weights={int(r['vertex']):int(r['weight']) for r in geometry}
    n=len(weights)
    # Independent classical enumeration, N12 only. No quantum probabilities used.
    if n!=12:raise ValueError('This renderer is N12-specific; supply a scalable classical reference for larger graphs')
    edge_pairs=[(int(e['i']),int(e['j'])) for e in edges]
    classical_weight=-1;classical_bits=''
    for mask in range(1<<n):
        bits=[(mask>>(n-1-i))&1 for i in range(n)]
        if any(bits[i] and bits[j] for i,j in edge_pairs):continue
        weight=sum(weights[i]*bits[i] for i in range(n))
        if weight>classical_weight:classical_weight=weight;classical_bits=format(mask,f'0{n}b')
    fig,axes=plt.subplots(3,2,figsize=(15,14),layout='constrained')
    for j,label in enumerate(('omega_re','omega_im','delta')):
        axes[j,0].plot([float(r['t']) for r in pulse],[float(r[label]) for r in pulse],label='Optimized')
        axes[j,0].plot([float(r['t']) for r in initial_pulse],[float(r[label]) for r in initial_pulse],'--',alpha=.6,label='Initial')
        axes[j,0].legend()
        axes[j,0].set(xlabel='Time',ylabel=label,title='MPS optimized physical pulse: '+label)
    axes[0,1].plot([int(r['evaluation']) for r in history],[float(r['cost']) for r in history],'.-')
    axes[0,1].axhline(-classical_weight,color='#8b5cf6',ls=':',label=f'Classical exact optimum cost = {-classical_weight}')
    axes[0,1].legend(fontsize=9)
    axes[0,1].set(xlabel='Completed FG trial (not accepted iteration)',ylabel='Cost',title='Actual optimization history')
    top=[r for r in tops if r['method']=='best_mps_dt0005' and r['kind']=='all']
    labels=[f"{r['bitstring']}  W={r['weight']}"+('  invalid' if r['independent']!='true' else '') for r in top]
    bars=axes[1,1].barh(labels[::-1],[100*float(r['probability']) for r in top][::-1],
        color=['#32936f' if r['independent']=='true' else '#e58f65' for r in top][::-1])
    axes[1,1].bar_label(bars,fmt='%.2f%%',padding=3,fontsize=9)
    axes[1,1].set_xlim(0,max(100*float(r['probability']) for r in top)*1.18)
    axes[1,1].tick_params(axis='y',labelsize=9)
    axes[1,1].set(xlabel='Raw probability (%)',title='Top 10 MPS states (green: independent)')
    axes[2,1].axis('off')
    summary=rows(stage/'train/training_summary.csv')[0]
    accuracy=rows(evaluation/'accuracy.csv')[0]
    grid_label='PASS' if accuracy['passed']=='true' else 'NOT CONVERGED'
    text='MPS-only propagation and optimization\n\n'+f"Accepted iterations: {summary['actual_iterations']}\nCompleted FG: {summary['completed_unique_fg']}\nStop: {summary['stop_reason']}\nGrid check: {grid_label}\nMax probability difference: {float(accuracy['max_delta_p']):.3g}\n\n"
    text+=f'Classical exact kernel MWIS: W={classical_weight}\nReference state: {classical_bits}\n'
    if reference:
        text+=f"Lifted MPS state: W={reference['lifted_weight']} = {reference['kernel_weight']} + {reference['offset']}\nClassical exact original MWIS: W={reference['classical_original']['weight']}\n"
    text+='\n'
    for r in methods:text+=f"{r['method']}\nCost {float(r['cost']):.6f}; Popt {100*float(r['Popt']):.4f}%\nFeasible mass {100*float(r['feasible_probability']):.2f}%\n\n"
    axes[2,1].text(0,1,text,va='top',fontsize=10,wrap=True)
    fig.savefig(output/'MPS_RESULT.png',dpi=160);plt.close(fig)
    valid=[r for r in tops if r['method']=='best_mps_dt0005' and r['kind']=='independent']
    (output/'RESULT.json').write_text(json.dumps(dict(methods=methods,training=summary,top10_independent=valid,
        classical_kernel=dict(weight=classical_weight,bitstring=classical_bits),lift=reference),indent=2),encoding='utf-8')
if __name__=='__main__':main(Path(sys.argv[1]))

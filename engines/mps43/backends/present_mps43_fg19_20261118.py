"""N12-style truthful saved-state presentation when no legal outcome was sampled."""
from pathlib import Path
import csv,json,tomllib,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
RUN=Path('D:/Desktop/DATA/GRAPE/43atoms/run-20261118-093842')
META=ROOT/'reports/mps43-pause-20261118'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def graph(p):
    lines=[x for x in p.read_text(encoding='utf-8').splitlines() if x.strip() and not x.startswith('%')]
    n=int(lines[0].split()[0]);weights=[];edges=set()
    for i,line in enumerate(lines[1:n+1]):
        t=list(map(int,line.split()));weights.append(t[0]);edges.update((min(i,j-1),max(i,j-1)) for j in t[1:])
    return weights,edges
def conflicts(bits,edges):return [(i,j) for i,j in edges if bits[i] and bits[j]]
def main():
    out=RUN/'presentation-fg19-20261118';out.mkdir(exist_ok=False)
    inputs=[RUN/'train'/n for n in ['best_candidate.jls','best_pulse.csv','initial_pulse.csv','history.csv','accepted.csv','summary.toml']]
    inputs += [RUN/'interim-readout-20261118/raw_observed_top10.csv',RUN/'interim-readout-20261118/summary.toml',ROOT/'reports/mps43-powerloss-20261118/CHECKPOINT.toml',META/'result_metadata.toml',ROOT/'reports/N100-D16-009-CLASSICAL-REFERENCE-20261103.json']
    inputs += list((RUN/'input').glob('*'));before={str(p):sha(p) for p in inputs if p.is_file()}
    summary=dict(accepted=8,completed_fg=19,seconds=60121.14700007439,best_cost=7.729296609441118)
    sample=tomllib.loads((RUN/'interim-readout-20261118/summary.toml').read_text(encoding='utf-8'))
    checkpoint=tomllib.loads((ROOT/'reports/mps43-powerloss-20261118/CHECKPOINT.toml').read_text(encoding='utf-8'))
    cfg=tomllib.loads((META/'result_metadata.toml').read_text(encoding='utf-8'))
    assert sample['feasible_samples']==0 and checkpoint['passed']
    kw,ke=graph(RUN/'input/expected.kernel_graph');ow,oe=graph(RUN/'input/original.metis')
    reference=json.loads((ROOT/'reports/N100-D16-009-CLASSICAL-REFERENCE-20261103.json').read_text(encoding='utf-8'))
    for label,w,e in [('kernel',kw,ke),('original',ow,oe)]:
        selected=set(reference[label]['selected_0based']);bits=[int(i in selected) for i in range(len(w))]
        assert not conflicts(bits,e) and sum(x*y for x,y in zip(w,bits))==reference[label]['weight']
    raw=rows(RUN/'interim-readout-20261118/raw_observed_top10.csv');history=rows(RUN/'train/history.csv');accepted=rows(RUN/'train/accepted.csv')
    pulse=rows(RUN/'train/best_pulse.csv');initial=rows(RUN/'train/initial_pulse.csv')
    checked=[]
    for row in raw:
        bits=list(map(int,row['bitstring']));bad=conflicts(bits,ke)
        assert sum(w*b for w,b in zip(kw,bits))==int(row['weight']) and bad and row['independent']=='false'
        checked.append(dict(row,conflicts=len(bad),basis_cost=-int(row['weight'])+11*len(bad)))
    with (out/'TOP10-CHECKED.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=checked[0].keys());w.writeheader();w.writerows(checked)
    chosen=checked[0];bits=list(map(int,chosen['bitstring']));bad=conflicts(bits,ke)
    mass=sum(float(x['raw_probability']) for x in raw)
    plt.rcdefaults();fig,axes=plt.subplots(3,2,figsize=(18,15),layout='constrained',gridspec_kw={'width_ratios':[1,1.2]})
    changes={}
    for j,c in enumerate(['omega_re','omega_im','delta']):
        change=max(abs(float(x[c])-float(y[c])) for x,y in zip(pulse,initial));changes[c]=change
        axes[j,0].plot([float(x['t']) for x in pulse],[float(x[c]) for x in pulse],label='Optimized saved candidate',lw=1.7)
        axes[j,0].plot([float(x['t']) for x in initial],[float(x[c]) for x in initial],'--',label='Initial',alpha=.65)
        axes[j,0].set(xlabel='Time (us)',ylabel=c+' (rad/us)',title=f'{c}: max absolute change = {change:.4g} rad/us');axes[j,0].legend(fontsize=9)
    axes[0,1].plot([int(x['id']) for x in history],[float(x['cost']) for x in history],'.-',label='All completed FG evaluations')
    axes[0,1].scatter([int(x['completed_fg']) for x in accepted],[float(x['cost']) for x in accepted],marker='*',s=95,color='#32936f',label='Accepted iterations',zorder=4)
    axes[0,1].axhline(-84,color='#8b5cf6',ls=':',label='Classical kernel optimum cost = -84')
    axes[0,1].set(xlabel='Completed FG (initial included)',ylabel='Weighted MWIS proxy cost',title='Completed FG history - snapshot before resumed FG20');axes[0,1].legend(fontsize=9)
    labels=[f"{x['bitstring'][:22]}\n{x['bitstring'][22:]}  W={x['weight']}, conflicts={x['conflicts']}" for x in checked]
    bars=axes[1,1].barh(labels[::-1],[100*float(x['raw_probability']) for x in checked][::-1],color='#e58f65')
    axes[1,1].bar_label(bars,labels=[f"{100*float(x['raw_probability']):.5g}%" for x in checked][::-1],padding=3,fontsize=8)
    axes[1,1].set_xlim(0,max(100*float(x['raw_probability']) for x in checked)*1.22)
    axes[1,1].set(xlabel='Direct probability in saved approximate MPS (%)',title='10 most frequently observed states - ALL INVALID');axes[1,1].tick_params(axis='y',labelsize=8)
    axes[2,1].axis('off')
    text=(f"MPS-only FG19 SNAPSHOT / TRAINING CONTINUES\n\nAccepted: {summary['accepted']} | Completed FG: {summary['completed_fg']}\n"
          f"Saved best candidate #{checkpoint['best_candidate_id']}: pending line search\nTraining: {summary['seconds']/3600:.2f} h | chi <= {cfg['maxdim']} | dt={cfg['dt']} us\n"
          f"Initial cost: {float(history[0]['cost']):.6f}\nBest completed FG cost: {summary['best_cost']:.6f}\n\n"
          f"Legal samples: 0 / {sample['shots']}\nSampling-only 95% upper bound: {100*sample['wilson95_high']:.5f}%\n"
          f"Displayed top10 probability sum: {100*mass:.3f}% (all invalid)\nMost frequent: W={chosen['weight']}, conflicts={chosen['conflicts']}\n"
          f"p(saved kernel MPS)={100*float(chosen['raw_probability']):.6g}%\n\n"
          f"Classical reference: kernel W=84 / original W=125\n"
          '\nNO LEGAL CANDIDATE -> NO LIFT / NO CLASSICAL REPAIR\n'
          'Optimizer checkpoint restored; FG20 is running separately.\nObserved-frequency top10 only, not global top10.\nFinite-chi / finer-grid physical accuracy NOT validated.')
    axes[2,1].text(0,1,text,va='top',fontsize=9.7)
    fig.savefig(out/'MPS_RESULT.png',dpi=160);plt.close(fig)
    positions={}
    for line in (RUN/'input/original.coords.tsv').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#'):
            t=line.split();positions[int(t[0])]=(float(t[1])/1e6,float(t[2])/1e6)
    mapping={int(x['kernel_vertex'])-1:int(x['original_vertex'])-1 for x in rows(RUN/'input/expected.mapping.csv')}
    retained=set(mapping.values());selected_raw={i for i,b in enumerate(bits) if b}
    fig,axes=plt.subplots(1,3,figsize=(23,10));fig.subplots_adjust(bottom=.19,top=.83,wspace=.1)
    for panel,ax in enumerate(axes):
        weights,edges=(kw,ke) if panel==0 else (ow,oe)
        pos={k:positions[v] for k,v in mapping.items()} if panel==0 else positions
        selected=selected_raw if panel==0 else set() if panel==1 else set(reference['original']['selected_0based'])
        for i,j in edges:
            invalid=panel==0 and bits[i] and bits[j]
            ax.plot([pos[i][0],pos[j][0]],[pos[i][1],pos[j][1]],c='#dc2626' if invalid else '#9aaabd',lw=2 if invalid else .65,alpha=.9 if invalid else .4,zorder=0)
        for i,(x,y) in pos.items():
            active=i in selected;color='#2563eb' if panel==0 else '#8b5cf6'
            ax.scatter(x,y,s=170 if active else 45,c=color if active else '#eef2f7',edgecolors='#2563eb' if panel==1 and i in retained else '#64748b',zorder=2)
            if active:ax.annotate(f'k{i}/v{mapping[i]}\nw{weights[i]}' if panel==0 else f'{i}\nw{weights[i]}',(x,y),xytext=(0,5),textcoords='offset points',ha='center',fontsize=7)
        ax.set_xlim(-.04,1.04);ax.set_ylim(-.04,1.04);ax.set_aspect('equal');ax.axis('off')
    axes[0].set_title(f"Observed kernel occupation: INVALID\nW={chosen['weight']}, {len(bad)} conflicting edges, p={100*float(chosen['raw_probability']):.5g}%",fontsize=13)
    axes[1].set_title('Original100 graph / retained vertices outlined blue\nNo legal MPS outcome sampled: lift NOT performed',fontsize=13)
    axes[2].set_title('Independent historical HiGHS reference\nOriginal MWIS W=125 (gap0)',fontsize=13)
    fig.suptitle('Kernel / original graph / classical reference - no valid lifted MPS solution',fontsize=18)
    fig.text(.5,.11,'Blue: raw kernel occupations (INVALID) | Red: violated edges | Middle: graph only, not a solution | Purple: classical reference',ha='center',fontsize=11)
    fig.text(.5,.07,'No classical repair was used. Raw W above84 is possible because the state violates independence.',ha='center',fontsize=11)
    fig.text(.5,.035,'Probabilities refer to the saved approximate43-qubit MPS; the original100-vertex graph was not quantum-evolved.',ha='center',fontsize=10,color='#475569')
    fig.savefig(out/'MPS_KERNEL_LIFT.png',dpi=170);plt.close(fig)
    result=dict(feasible_samples=0,shots=sample['shots'],lift_performed=False,lifted_weight=None,selected_raw=chosen,
        top10_probability_sum=mass,pulse_max_change=changes,reference=reference,main_layout='approved N12 white3x2',
        scope='raw observed-frequency top10, all invalid; no repair, no valid lifted solution')
    (out/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    assert before=={p:sha(p) for p in before}
    (out/'INPUT-SHA-BEFORE.json').write_text(json.dumps(before,indent=2)+'\n')
    (out/'INPUT-SHA-AFTER.json').write_text(json.dumps(before,indent=2)+'\n')
    (out/'SOURCE-MANIFEST.json').write_text(json.dumps({str(Path(__file__).resolve()):sha(Path(__file__))},indent=2)+'\n')
    shutil.copyfile(__file__,out/Path(__file__).name)
    print(json.dumps(result))
if __name__=='__main__':main()

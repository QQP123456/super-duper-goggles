"""Restore approved N12 presentation layout using saved N43 artifacts only."""
from pathlib import Path
import csv,hashlib,json,shutil,tomllib,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def graph(path):
    lines=[x for x in path.read_text().splitlines() if x.strip() and not x.startswith('%')]
    n=int(lines[0].split()[0]);assert lines[0].split()[2]=='10'
    weights=[];edges=set()
    for i,line in enumerate(lines[1:n+1]):
        t=list(map(int,line.split()));weights.append(t[0]);edges.update((min(i,j-1),max(i,j-1)) for j in t[1:])
    return weights,edges
def independent(bits,edges):return all(not(bits[i] and bits[j]) for i,j in edges)
def main(stage):
    out=stage/'presentation-current';out.mkdir(exist_ok=False)
    metadata_path=ROOT/'reports/mps43-pause-20261118/result_metadata.toml'
    metadata=tomllib.loads(metadata_path.read_text(encoding='utf-8'))
    inputs=[stage/'train/best_candidate.jls',stage/'train/best_pulse.csv',stage/'train/initial_pulse.csv',stage/'train/history.csv',
        stage/'train/accepted.csv',stage/'train/summary.toml',stage/'output/raw_observed_top10.csv',stage/'output/top10_kernel_candidates.csv',
        stage/'output/summary.toml',stage/'lift/candidate_01/bridge/result.json',stage/'lift/candidate_01/bridge/lifted.sol']
    inputs+=list((stage/'input').glob('*'))+[metadata_path]
    reference=ROOT/'reports/N100-D16-009-CLASSICAL-REFERENCE-20261103.json';inputs.append(reference)
    before={str(p):sha(p) for p in inputs if p.is_file()}
    (out/'INPUT-SHA-BEFORE.json').write_text(json.dumps(before,indent=2)+'\n')
    kw,ke=graph(stage/'input/expected.kernel_graph');ow,oe=graph(stage/'input/original.metis')
    ref=json.loads(reference.read_text())
    for label,weights,edges in [('kernel',kw,ke),('original',ow,oe)]:
        certificate=ref[label];selected=set(certificate['selected_0based']);bits=[int(i in selected) for i in range(len(weights))]
        assert certificate['n']==len(weights) and certificate['edges']==len(edges)
        assert independent(bits,edges) and sum(w*b for w,b in zip(weights,bits))==certificate['weight']
        assert certificate['solver_status']==0 and certificate['gap']==0 and certificate['upper_bound']==certificate['weight']
    history=rows(stage/'train/history.csv');pulse=rows(stage/'train/best_pulse.csv');initial=rows(stage/'train/initial_pulse.csv')
    raw=rows(stage/'output/raw_observed_top10.csv');top=rows(stage/'output/top10_kernel_candidates.csv')
    summary=tomllib.loads((stage/'train/summary.toml').read_text());sample=tomllib.loads((stage/'output/summary.toml').read_text())
    for row in raw+top:
        bits=list(map(int,row['bitstring']));assert len(bits)==len(kw)
        assert sum(w*b for w,b in zip(kw,bits))==int(row['weight']) and independent(bits,ke)==(row['independent']=='true')
    chosen=top[0];bits=list(map(int,chosen['bitstring']))
    lifted=list(map(int,(stage/'lift/candidate_01/bridge/lifted.sol').read_text().split()))
    lift=json.loads((stage/'lift/candidate_01/bridge/result.json').read_text())
    assert lift['status']=='ok' and independent(lifted,oe)
    offset=lift['kernel']['offset'];lift_w=sum(w*b for w,b in zip(ow,lifted))
    assert lift_w==int(chosen['weight'])+offset==lift['lifted']['weight_original']
    mapping={int(r['kernel_vertex'])-1:int(r['original_vertex'])-1 for r in rows(stage/'input/expected.mapping.csv')}
    plt.rcdefaults()
    fig,axes=plt.subplots(3,2,figsize=(18,15),layout='constrained',gridspec_kw={'width_ratios':[1,1.15]})
    for j,c in enumerate(('omega_re','omega_im','delta')):
        axes[j,0].plot([float(r['t']) for r in pulse],[float(r[c]) for r in pulse],label='Optimized')
        axes[j,0].plot([float(r['t']) for r in initial],[float(r[c]) for r in initial],'--',alpha=.6,label='Initial')
        axes[j,0].legend();axes[j,0].set(xlabel='Time (us)',ylabel=c+' (rad/us)',title='MPS optimized physical pulse: '+c)
    axes[0,1].plot([int(r['id']) for r in history],[float(r['cost']) for r in history],'.-')
    axes[0,1].axhline(-ref['kernel']['weight'],color='#8b5cf6',ls=':',label='Historical HiGHS exact reference cost = -84')
    axes[0,1].legend(fontsize=9);axes[0,1].set(xlabel='Completed FG evaluation (initial included)',ylabel='Cost',title='Actual optimization history')
    # Same bar-panel semantics as approved N12, but observed subset is explicit.
    labels=[f"{r['bitstring'][:22]}\n{r['bitstring'][22:]}  W={r['weight']}"+(' invalid' if r['independent']!='true' else ' legal') for r in raw]
    ax=axes[1,1]
    bars=ax.barh(labels[::-1],[100*float(r['raw_probability']) for r in raw][::-1],color=['#32936f' if r['independent']=='true' else '#e58f65' for r in raw][::-1])
    ax.bar_label(bars,labels=[f'{100*float(r["raw_probability"]):.6g}%' for r in raw][::-1],padding=3,fontsize=9)
    ax.set_xlim(0,max(100*float(r['raw_probability']) for r in raw)*1.22);ax.tick_params(axis='y',labelsize=8)
    ax.set(xlabel='Direct raw MPS probability (%)',title='10 most frequently observed states (green: independent)')
    axes[2,1].axis('off')
    text=(f"MPS-only optimization and saved-state readout (user paused)\n\nAccepted iterations: {summary['accepted']}\nCompleted FG: {summary['completed_fg']} (initial included)\n"
          f"Stop: {summary['stop_reason']} (not converged)\nTraining: {summary['seconds']/3600:.2f} h; chi<={metadata['maxdim']}, dt{metadata['dt']}\n"
          'Physical / finer-grid check: NOT YET VALIDATED\n\n'
          f"Historical classical reference: kernel W={ref['kernel']['weight']}, original W={ref['original']['weight']}\n"
          'HiGHS status optimal / gap0; selected sets rechecked here\n\n'
          f"Best proxy cost: {summary['best_cost']:.6f}\nLegal sample frequency: {100*sample['feasible_frequency']:.2f}% ({sample['feasible_samples']}/{sample['shots']})\n"
          f"95% Wilson interval: {100*sample['wilson95_low']:.2f}% - {100*sample['wilson95_high']:.2f}%\n\n"
          f"Highest-weight observed legal candidate: W={chosen['weight']}\np(kernel)={100*float(chosen['raw_probability']):.5g}%; observed {chosen['count']} time\n"
          f"Verified lift: original W={lift_w} = {chosen['weight']} + {offset}\n\n"
          'Bar panel shows observed-frequency top10, including invalid states.\nNot a global probability top10; no classical repair.\nProbabilities belong to the saved approximate kernel MPS.')
    axes[2,1].text(0,1,text,va='top',fontsize=10,wrap=True)
    fig.savefig(out/'MPS_RESULT.png',dpi=160);plt.close(fig)
    # Reuse approved blue/orange/purple lift presentation, with current geometry.
    positions={}
    for line in (stage/'input/original.coords.tsv').read_text().splitlines():
        if not line.strip() or line.startswith('#'):continue
        t=line.split();positions[int(t[0])]=(float(t[1])/1e6,float(t[2])/1e6)
    retained=set(mapping.values());selected_kernel={i for i,b in enumerate(bits) if b};selected_original={i for i,b in enumerate(lifted) if b}
    restored=selected_original-retained
    added=sum(ow[i] for i in restored);retained_weight=sum(ow[i] for i in selected_original & retained)
    correction=retained_weight-int(chosen['weight']);assert offset==added+correction
    fig,axes=plt.subplots(1,3,figsize=(23,10));fig.subplots_adjust(bottom=.24,top=.85,wspace=.12)
    for panel,ax in enumerate(axes):
        weights,edges=(kw,ke) if panel==0 else (ow,oe)
        pos={k:positions[v] for k,v in mapping.items()} if panel==0 else positions
        selected=selected_kernel if panel==0 else selected_original if panel==1 else set(ref['original']['selected_0based'])
        for i,j in edges:ax.plot([pos[i][0],pos[j][0]],[pos[i][1],pos[j][1]],c='#9aaabd',lw=.65,alpha=.4,zorder=0)
        for i,(x,y) in pos.items():
            active=i in selected
            color=('#2563eb' if panel==0 or i in retained else '#f59e0b') if panel<2 else '#8b5cf6'
            edge='#2563eb' if panel==1 and i in retained else '#64748b'
            ax.scatter(x,y,s=180 if active else 45,c=color if active else '#eef2f7',edgecolors=edge,zorder=2)
            if active:
                label=f'k{i}/v{mapping[i]}\nw{weights[i]}' if panel==0 else f'{i}\nw{weights[i]}'
                ax.annotate(label,(x,y),xytext=(0,5),textcoords='offset points',ha='center',fontsize=7,zorder=3)
        ax.set_xlim(-.04,1.04);ax.set_ylim(-.04,1.04);ax.set_aspect('equal');ax.axis('off')
    axes[0].set_title(f"MPS kernel outcome: 43 vertices\nW={chosen['weight']}, p(kernel)={100*float(chosen['raw_probability']):.5g}%",fontsize=13)
    axes[1].set_title(f'Lifted original solution: 100 vertices\nW={lift_w} = {chosen["weight"]} + offset {offset}',fontsize=13)
    axes[2].set_title('Historical independent classical HiGHS reference\nOriginal MWIS W=125 (gap0)',fontsize=13)
    fig.suptitle('MPS kernel solution -> classical lift -> original graph reference',fontsize=19)
    correspondence=[f'k{k} -> v{mapping[k]}' for k in sorted(selected_kernel)]
    midpoint=(len(correspondence)+1)//2
    fig.text(.5,.185,'Selected correspondence (0-based): '+';  '.join(correspondence[:midpoint]),ha='center',fontsize=10)
    fig.text(.5,.155,';  '.join(correspondence[midpoint:]),ha='center',fontsize=10)
    fig.text(.5,.115,'Blue: selected retained vertices | Orange: selected vertices restored by lift | Purple: classical reference',ha='center',fontsize=11)
    fig.text(.5,.08,f'Restored vertices (0-based): {sorted(restored)} | offset {offset} = added weights {added} + retained-weight correction {correction}',ha='center',fontsize=10)
    fig.text(.5,.04,f'Chosen: highest-weight legal state observed in {sample["shots"]} shots. Kernel probability only; original100 was not quantum-evolved.',ha='center',fontsize=10,color='#475569')
    fig.savefig(out/'MPS_KERNEL_LIFT.png',dpi=170);plt.close(fig)
    (out/'RESULT.json').write_text(json.dumps(dict(reference=ref,reference_source=str(reference),selected=chosen,
        offset=offset,lifted_weight=lift_w,added_weight=added,retained_weight_correction=correction,
        selection_rule='preserve existing verified lift: highest-weight observed legal state',
        main_layout='approved N12 white3x2',bar_scope='observed-frequency top10; direct probabilities; not global top10'),indent=2)+'\n')
    after={p:sha(Path(p)) for p in before};assert after==before
    (out/'INPUT-SHA-AFTER.json').write_text(json.dumps(after,indent=2)+'\n')
    (out/'SOURCE-MANIFEST.json').write_text(json.dumps({str(Path(__file__).resolve()):sha(Path(__file__))},indent=2)+'\n')
    shutil.copyfile(__file__,out/Path(__file__).name)
    (out/'REPORT.md').write_text('# Presentation correction\n\nRestored approved N12 white3x2 pulse/history/probability-bar/summary layout and three-panel blue/orange/purple real lift. No new propagation, optimizer, classical solve or lift.\n\nAll input hashes unchanged. Historical HiGHS reference selected sets independently checked against current graph weights/edges; optimality derives from saved solver certificate, not a new solve. Observed-state scope and original selected lift retained explicitly.\n',encoding='utf-8')
    print(out)
if __name__=='__main__':main(Path(sys.argv[1]).resolve())

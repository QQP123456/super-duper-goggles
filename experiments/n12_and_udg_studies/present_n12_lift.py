"""Read saved MPS results, replay only classical reduction/lift, and render correspondence."""
from pathlib import Path
import argparse,csv,json,sys,time,subprocess,hashlib
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'MPS-UDG-Framework'))
import bridge
from stage_runner import StageRunner
import plot_n12_performance as plot

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def rows(p):return plot.rows(p)

def exact_mwis(graph):
    """Existing gate_full_pipeline memoized include/exclude recurrence, with argmax.

    Choose maximum remaining degree to make this dense N50 reference practical.
    No MPS probabilities, reduction output or optimal-weight hint enters the search.
    """
    started=time.monotonic();calls=0
    adjacency=[sum(1<<j for j in a) for a in graph.adj]
    @lru_cache(None)
    def solve(mask):
        nonlocal calls
        calls+=1
        if calls%1024==0 and time.monotonic()-started>60:raise TimeoutError('classical exact reference exceeded 60 seconds')
        if not mask:return 0,0
        vertices=[i for i in range(graph.n) if mask>>i&1]
        v=max(vertices,key=lambda i:((adjacency[i]&mask).bit_count(),graph.weights[i],-i))
        rest=mask&~(1<<v)
        no=solve(rest);weight,selected=solve(rest&~adjacency[v])
        yes=(weight+graph.weights[v],selected|(1<<v))
        return max((no,yes),key=lambda x:(x[0],-x[1]))
    weight,mask=solve((1<<graph.n)-1)
    selected=[i for i in range(graph.n) if mask>>i&1]
    assert all(not(mask>>j&1) for i in selected for j in graph.adj[i])
    return dict(weight=weight,vertices_0based=selected,seconds=time.monotonic()-started,
                memo_states=solve.cache_info().currsize,algorithm='exact memoized include/exclude DP')

def run(stage,case,out):
    out.mkdir(exist_ok=False)
    original=bridge.read_metis(case/'graph.metis');kernel=bridge.read_metis(case/'reduced/kernel.kernel_graph')
    assert original.n==50 and kernel.n==12,'This presentation is for the current N50 -> N12 case'
    mapping={int(r['kernel_vertex'])-1:int(r['original_vertex'])-1 for r in rows(case/'reduced/kernel.mapping.csv')}
    geometry=rows(stage/'evaluation/geometry.csv');edges=rows(stage/'evaluation/edges.csv')
    assert kernel.weights==[int(r['weight']) for r in geometry]
    assert {(min(i,j),max(i,j)) for i,a in enumerate(kernel.adj) for j in a}=={(int(r['i']),int(r['j'])) for r in edges}
    raw=bridge.read_coords(case/'graph.coords.tsv')
    for line in (stage/'input/geometry.tsv').read_text().splitlines():
        t=line.split()
        if t and t[0]=='V':
            i=int(t[1]);assert int(t[2])==kernel.weights[i] and float(t[3])==raw.x[mapping[i]] and float(t[4])==raw.y[mapping[i]]
    candidates=[r for r in rows(stage/'evaluation/top10.csv') if r['method']=='best_mps_dt0005' and r['kind']=='independent']
    chosen=max(candidates,key=lambda r:(int(r['weight']),float(r['probability'])))
    vector=[int(x) for x in chosen['bitstring']]
    selected=[i for i,x in enumerate(vector) if x]
    classical_kernel=exact_mwis(kernel);classical_original=exact_mwis(original)
    inputs=[stage/'train/best_candidate.jls',stage/'train/best_pulse.csv',stage/'evaluation/top10.csv',
            case/'graph.metis',case/'graph.coords.tsv',case/'reduced/kernel.kernel_graph',case/'reduced/kernel.mapping.csv']
    before={str(p):sha(p) for p in inputs};write(out/'INPUT-SHA-BEFORE.json',before)
    command=json.loads((case/'command.json').read_text());command[0]=sys.executable
    command[command.index('--graph')+1]=str(case/'graph.metis')
    command[command.index('--coords')+1]=str(case/'graph.coords.tsv')
    reduced=out/'lift_run';command[command.index('--out-dir')+1]=str(reduced)
    write(out/'REPLAY-COMMAND.json',command)
    runner=StageRunner(time.monotonic()+120)
    try:
        with (out/'bridge.stdout.log').open('wb') as log:
            process=runner.own(subprocess.Popen(command,cwd=ROOT/'MPS-UDG-Framework',stdout=log,stderr=subprocess.STDOUT))
        while not (reduced/'kernel.coords.tsv').exists() and process.poll() is None:
            runner.remaining(1);time.sleep(.1)
        replay=bridge.read_metis(reduced/'kernel.kernel_graph')
        assert replay.weights==kernel.weights and replay.adj==kernel.adj,'replayed kernel differs; do not submit old bitstring'
        replay_mapping={int(r['kernel_vertex'])-1:int(r['original_vertex'])-1 for r in rows(reduced/'kernel.mapping.csv')}
        assert replay_mapping==mapping,'replayed mapping differs'
        tmp=reduced/'kernel_solution.tmp';tmp.write_text(''.join(f'{x}\n' for x in vector));tmp.replace(reduced/'kernel_solution.txt')
        code=process.wait(timeout=runner.remaining(35));result=json.loads((reduced/'result.json').read_text())
        assert code==0 and result['status']=='ok'
        assert result['checks']['lifted_independent'] and result['checks']['weight_identity']
    finally:runner.close()
    lifted=bridge.parse_solution(reduced/'lifted.sol','vector',original.n)
    lifted_selected=[i for i,x in enumerate(lifted) if x]
    assert all(not lifted[j] for i in lifted_selected for j in original.adj[i])
    kernel_weight=sum(kernel.weights[i] for i in selected)
    lifted_weight=sum(original.weights[i] for i in lifted_selected);offset=result['kernel']['offset']
    assert lifted_weight==kernel_weight+offset
    assert classical_original['weight']==classical_kernel['weight']+offset
    data=dict(case=str(case),selection_rule='highest weight among top10 most probable independent MPS states',
        kernel_bitstring=chosen['bitstring'],kernel_probability=float(chosen['probability']),kernel_probability_rank=int(chosen['rank']),
        kernel_selected=selected,kernel_weight=kernel_weight,mapping=mapping,
        lifted_selected=lifted_selected,lifted_weight=lifted_weight,offset=offset,
        classical_kernel=classical_kernel,classical_original=classical_original,
        restored_selected=sorted(set(lifted_selected)-set(mapping.values())),
        restored_selected_weight=sum(original.weights[i] for i in set(lifted_selected)-set(mapping.values())),
        retained_selected_original_weight=sum(original.weights[i] for i in set(lifted_selected)&set(mapping.values())),
        selected_weight_changes=[dict(kernel_vertex=k,original_vertex=mapping[k],kernel_weight=kernel.weights[k],
            original_weight=original.weights[mapping[k]]) for k in selected if kernel.weights[k]!=original.weights[mapping[k]]],
        direct_mapped_kernel_selected=[mapping[i] for i in selected],
        lifted_independent=True,weight_identity=True,replayed_kernel_identical=True,
        probability_scope='probability of the kernel outcome; original graph was not quantum-evolved')
    write(out/'lift_summary.json',data)
    with (out/'kernel_original_mapping.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['kernel_0based','original_0based','kernel_weight','original_weight','kernel_selected','lifted_selected']);writer.writeheader()
        for k,v in sorted(mapping.items()):writer.writerow(dict(kernel_0based=k,original_0based=v,kernel_weight=kernel.weights[k],original_weight=original.weights[v],kernel_selected=bool(vector[k]),lifted_selected=bool(lifted[v])))
    write(out/'INPUT-SHA-AFTER.json',{str(p):sha(p) for p in inputs})
    assert all(sha(Path(p))==digest for p,digest in before.items())
    return data

def render(stage,case,out,data):
    original=bridge.read_metis(case/'graph.metis');kernel=bridge.read_metis(case/'reduced/kernel.kernel_graph')
    coords=bridge.read_coords(case/'graph.coords.tsv');mapping={int(k):v for k,v in data['mapping'].items()}
    positions={i:(coords.x[i]/1e6,coords.y[i]/1e6) for i in range(original.n)}
    plt=plot.plt;fig,axes=plt.subplots(1,3,figsize=(21,9))
    fig.subplots_adjust(bottom=.24,top=.85,wspace=.12)
    selected_kernel=set(data['kernel_selected']);lifted=set(data['lifted_selected']);classical=set(data['classical_original']['vertices_0based'])
    for panel,ax in enumerate(axes):
        g=kernel if panel==0 else original
        pos={k:positions[v] for k,v in mapping.items()} if panel==0 else positions
        for i,a in enumerate(g.adj):
            for j in a:
                if i<j:ax.plot([pos[i][0],pos[j][0]],[pos[i][1],pos[j][1]],c='#9aaabd',lw=.65,alpha=.4,zorder=0)
        for i,(x,y) in pos.items():
            selected=i in (selected_kernel if panel==0 else lifted if panel==1 else classical)
            color=('#2563eb' if panel==0 or i in mapping.values() else '#f59e0b') if panel<2 else '#8b5cf6'
            edge='#2563eb' if panel==1 and i in mapping.values() else '#64748b'
            ax.scatter(x,y,s=270 if panel==0 else 180 if selected else 60,c=color if selected else '#eef2f7',edgecolors=edge,zorder=2)
            if panel>0 and not selected and not(panel==1 and i in mapping.values()):continue
            if panel==0:label=f'k{i} / v{mapping[i]}\nw{g.weights[i]}'
            else:label=f'{i}\nw{g.weights[i]}' if selected else str(i)
            ax.annotate(label,(x,y),xytext=(0,5 if panel==0 else 3),textcoords='offset points',ha='center',fontsize=8 if panel==0 else 7,zorder=3)
        ax.set_xlim(-.04,1.04);ax.set_ylim(-.04,1.04);ax.set_aspect('equal');ax.axis('off')
    axes[0].set_title(f"MPS kernel outcome: 12 vertices\nW={data['kernel_weight']}, p(kernel)={100*data['kernel_probability']:.4f}%",fontsize=13)
    axes[1].set_title(f"Lifted original solution: 50 vertices\nW={data['lifted_weight']} = {data['kernel_weight']} + offset {data['offset']}",fontsize=13)
    axes[2].set_title(f"Independent classical exact reference\nOriginal MWIS W={data['classical_original']['weight']}",fontsize=13)
    fig.suptitle('MPS kernel solution -> classical lift -> original graph reference',fontsize=19)
    correspondence=';  '.join(f'k{k} -> v{mapping[k]}' for k in sorted(selected_kernel))
    restored=', '.join(map(str,data['restored_selected']))
    fig.text(.5,.16,'Selected kernel-to-original correspondence (0-based): '+correspondence,ha='center',fontsize=11)
    fig.text(.5,.115,'Blue: selected retained vertices   |   Orange: selected vertices restored by lift   |   Purple: classical optimum',ha='center',fontsize=11)
    extra='Restored selected original vertices: '+restored
    if 'restored_selected_weight' in data:
        delta=data['retained_selected_original_weight']-data['kernel_weight']
        extra+=f"   |   offset {data['offset']} = added weights {data['restored_selected_weight']} + retained-weight correction {delta}"
    fig.text(.5,.075,extra,ha='center',fontsize=10)
    fig.text(.5,.035,'Probability belongs to the kernel outcome. The 50-vertex original graph was not quantum-evolved.',ha='center',fontsize=10,color='#475569')
    fig.savefig(out/'MPS_KERNEL_LIFT.png',dpi=170);plt.close(fig)
    plot.main(stage,output=out,reference=data)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',type=Path);parser.add_argument('--case-dir',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path);parser.add_argument('--render-only',action='store_true');a=parser.parse_args()
    stage=a.stage.resolve();case=a.case_dir.resolve();out=a.out_dir.resolve() if a.out_dir else stage/'presentation'
    data=json.loads((out/'lift_summary.json').read_text()) if a.render_only else run(stage,case,out)
    render(stage,case,out,data);print(json.dumps({k:data[k] for k in ('kernel_weight','lifted_weight','offset','kernel_probability','classical_original')}))
if __name__=='__main__':main()

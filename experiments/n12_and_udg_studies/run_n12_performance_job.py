"""Prepare today; explicit --run tomorrow. One MPS training + fixed-best MPS check."""
from pathlib import Path
import os,sys,time,json,subprocess,shutil,importlib.util
ROOT=Path(os.environ.get('N12_PROJECT_ROOT',str(Path(__file__).resolve().parents[1])))
OUT=Path(os.environ.get('N12_JOB_STAGE',str(ROOT/'reports/n12-performance-job-20261112')))
spec=importlib.util.spec_from_file_location('owned',ROOT/'exp/run_n12_svd_t3.py')
owned=importlib.util.module_from_spec(spec);spec.loader.exec_module(owned)

def prepare():
    OUT.mkdir(exist_ok=False)
    names=('n12_performance_train.jl','n12_performance_evaluate.jl','mps_performance_backend.jl',
           'plot_n12_performance.py','start_n12_performance.cmd','run_n12_performance_job.py','run_n12_svd_t3.py',
           'recovery_grid_adapter.jl','recovery_mps_backend.jl')
    files=[ROOT/'exp'/n for n in names]
    files += [ROOT/'MPS-UDG-Framework'/n for n in ('mps_grape_core.jl','mps_fullcapacity.jl','mps_phase_mpo.jl','mps_svd_ad.jl','adapter_common.jl')]
    files += list((ROOT/'MPS-UDG-Framework/vendor/MatrixAlgebraKit').glob('*'))
    copies={p:OUT/'source'/p.relative_to(ROOT) for p in files if p.is_file()}
    prior=ROOT/'reports/n12-svd-t3-20261111'
    copies.update({prior/'input/geometry.tsv':OUT/'input/geometry.tsv',prior/'input/pulse.csv':OUT/'input/pulse.csv',
                   prior/'source/geometry/Geometry.jl':OUT/'source/geometry/Geometry.jl'})
    manifest=[]
    for src,dst in copies.items():
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        manifest.append(dict(original=str(src),frozen=str(dst.relative_to(OUT)),sha256=owned.digest(dst)))
    owned.write_json(OUT/'SOURCE-MANIFEST.json',manifest)
    owned.write_json(OUT/'CONFIG.json',dict(n=12,chi=64,cutoff=0,dt=.001,q=10,T=3,checkpoint_block=32,
        maxiter=20,maxfun=40,training_seconds=21600,evaluation_seconds=1800,julia_threads=6,blas_threads=1,
        representation='MPS only; fused full-capacity analytic adjoint; no vector propagation',
        initial='original stage3 pulse, not candidate003/vector20',evaluation='saved best fixed pulse MPS dt .0005',
        limits='bounded run; 20 accepted iterations not guaranteed; best completed FG candidate may be a line-search trial'))
    owned.write_json(OUT/'RUN.json',dict(status='prepared',not_started=True))
    print(OUT)

def stage(name,script,budget):
    folder=OUT/name;folder.mkdir(exist_ok=False)
    cmd=[owned.JULIA,'--project=@v1.12','--threads=6','--gcthreads=1',str(OUT/'source/exp'/script),str(OUT)]
    env=dict(os.environ,MPS_CORE_DIR=str(OUT/'source/geometry'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    info=dict(status='running',budget_seconds=budget,command=cmd,started_epoch=time.time())
    start=time.monotonic()
    with (folder/'run.log').open('wb') as log,(folder/'memory.jsonl').open('w') as metrics:
        p=subprocess.Popen(cmd,cwd=OUT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        info['pid']=p.pid;owned.write_json(folder/'RUN.json',info)
        try:
            while p.poll() is None:
                metrics.write(json.dumps(dict(seconds=time.monotonic()-start,**owned.memory(p)))+'\n');metrics.flush()
                left=budget-(time.monotonic()-start)
                if left<=0:info['timed_out']=True;owned.stop(p);break
                try:p.wait(timeout=min(5,left))
                except subprocess.TimeoutExpired:pass
        finally:owned.stop(p)
    info.update(status='partial' if info.get('timed_out') else 'completed' if p.returncode==0 else 'failed',
                exit_code=p.returncode,seconds=time.monotonic()-start)
    owned.write_json(folder/'RUN.json',info)
    return info

def run():
    info=json.loads((OUT/'RUN.json').read_text())
    if info['status']!='prepared':raise RuntimeError('Refuse duplicate training')
    manifest=json.loads((OUT/'SOURCE-MANIFEST.json').read_text())
    if not all(owned.digest(OUT/e['frozen'])==e['sha256'] for e in manifest):raise RuntimeError('Frozen source mismatch')
    qualification=ROOT/'reports/n12-performance-ready-v3-20261112'
    q=json.loads((qualification/'RUN.json').read_text())
    import csv
    with (qualification/'qualification/result.csv').open(newline='') as f:result=next(csv.DictReader(f))
    if q['status']!='completed' or result['passed']!='true':raise RuntimeError('Qualification not passed')
    if owned.digest(OUT/'source/exp/mps_performance_backend.jl')!=owned.digest(qualification/'source/exp/mps_performance_backend.jl'):
        raise RuntimeError('Qualified backend identity mismatch')
    info.update(status='running',not_started=False,supervisor_pid=os.getpid(),started_epoch=time.time())
    owned.write_json(OUT/'RUN.json',info)
    try:
        info['train']=stage('train','n12_performance_train.jl',21600);owned.write_json(OUT/'RUN.json',info)
        if (OUT/'train/best_candidate.jls').exists() and (OUT/'train/initial_candidate.jls').exists():
            info['evaluation']=stage('evaluation','n12_performance_evaluate.jl',1800)
            if (OUT/'evaluation/top10.csv').exists() and (OUT/'evaluation/accuracy.csv').exists():
                with (OUT/'evaluation/plot.log').open('wb') as log:
                    plotted=subprocess.run([sys.executable,str(OUT/'source/exp/plot_n12_performance.py'),str(OUT)],
                        stdout=log,stderr=subprocess.STDOUT,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
                info['plot_exit_code']=plotted.returncode
        else:info['evaluation']=dict(status='skipped',reason='No completed initial/best FG')
        info['status']='finished' if info.get('evaluation',{}).get('status')=='completed' else 'partial'
    except BaseException as exc:
        info.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        info['frozen_unchanged']=all(owned.digest(OUT/e['frozen'])==e['sha256'] for e in manifest)
        owned.write_json(OUT/'RUN.json',info)
        (OUT/'FINISHED.txt').write_text(info['status'],encoding='utf-8')

if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    elif '--run' in sys.argv:run()
    else:raise SystemExit('Use --prepare or --run; preparation never starts training')

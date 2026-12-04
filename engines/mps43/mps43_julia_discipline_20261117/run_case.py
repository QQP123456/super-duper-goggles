"""Owned bounded workspace validation runner; never launches optimization."""
from pathlib import Path
import argparse,importlib.util,json,os,subprocess,time,hashlib,shutil
ROOT=Path(__file__).resolve().parents[2]
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
owned=load('speed_owned',ROOT/'exp/run_n12_svd_t3.py')
evidence=load('speed_evidence',ROOT/'exp/scientific_run_evidence.py')
def main(a):
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    sources=[*Path(__file__).parent.glob('*.jl'),*Path(__file__).parent.glob('*.py'),
        ROOT/'exp/mps43_workspace_20261116/compact_backend.jl',
        *list((Path('D:/Desktop/DATA/GRAPE/performance-archive-20261116/mps43-speed-20261116')/'profile02').glob('local_case_*.jls')),
        Path('D:/Desktop/DATA/GRAPE/performance-archive-20261116/mps43-speed-20261116/capture-large01/local_case_1.jls'),
        *list((ROOT/'exp/mps43_speed_20261116').glob('*.jl')),
        ROOT/'exp/smooth_mps_backend_v4_20261116.jl',ROOT/'exp/smooth_spectral_compression_v4_20261116.jl',
        ROOT/'exp/projector_chart_compression_20261115.jl',ROOT/'exp/mps_fused_backend.jl',ROOT/'exp/run_n12_svd_t3.py',
        ROOT/'exp/scientific_run_evidence.py',ROOT/'MPS-UDG-Framework/mps_grape_core.jl',ROOT/'MPS-UDG-Framework/mps_phase_mpo.jl',ROOT/'MPS-UDG-Framework/mps_svd_ad.jl',
        *list((ROOT/'MPS-UDG-Framework/vendor/MatrixAlgebraKit').glob('*'))]
    sources += [*list((ROOT/'exp/mps43_spectral_workspace_20261116').glob('*.jl')),*list((ROOT/'exp/mps43_speed_20261116').glob('*.jl')),Path('C:/Users/Administrator/.julia/environments/v1.12/Project.toml'),Path('C:/Users/Administrator/.julia/environments/v1.12/Manifest.toml')]
    sources=[p for p in sources if p.is_file()]
    before=evidence.snapshot_sources(sources);owned.write_json(out/'SOURCE-BEFORE.json',before)
    for p in sources:
        q=out/'source'/(p.relative_to(ROOT) if p.is_relative_to(ROOT) else Path('captured-inputs')/p.parent.name/p.name);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    command=[owned.JULIA,'--project=@v1.12',f'--threads={a.threads}',f'--gcthreads={a.gcthreads}',str(Path(a.entry).resolve()),str(out),*a.args]
    start=time.monotonic();info=dict(status='running',command=command,budget_seconds=a.seconds,started_epoch=time.time())
    owned.write_json(out/'RUN.json',info)
    try:
        with (out/'run.log').open('wb') as log,(out/'memory.jsonl').open('w') as metrics:
            p=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            info['pid']=p.pid;owned.write_json(out/'RUN.json',info)
            try:
                while p.poll() is None:
                    try:m=owned.memory(p)
                    except Exception as exc:m=dict(status='unavailable',error=type(exc).__name__)
                    metrics.write(json.dumps(dict(seconds=time.monotonic()-start,**m))+'\n');metrics.flush()
                    left=a.seconds-(time.monotonic()-start)
                    if left<=0:info['timeout']=True;owned.stop(p);break
                    try:p.wait(timeout=min(5,left))
                    except subprocess.TimeoutExpired:pass
            finally:owned.stop(p)
        info.update(exit_code=p.returncode,status='partial' if info.get('timeout') else 'completed' if p.returncode==0 else 'failed')
    except BaseException as exc:info.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        info.update(seconds=time.monotonic()-start,source_verification=evidence.verify_sources(before))
        mem=[json.loads(x) for x in (out/'memory.jsonl').read_text().splitlines()] if (out/'memory.jsonl').exists() else []
        info['sampled_peak_working_set_bytes']=max((x.get('peak_working_set_bytes',0) for x in mem),default=0)
        text=(out/'run.log').read_text(encoding='utf-8',errors='replace') if (out/'run.log').exists() else ''
        owned.write_json(out/'GAUGE.json',evidence.gauge_warnings(text));owned.write_json(out/'RUN.json',info)
        print(json.dumps(info))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--entry',required=True);p.add_argument('--out',required=True);p.add_argument('--seconds',required=True,type=float);p.add_argument('--threads',type=int,default=8);p.add_argument('--gcthreads',type=int,default=1);p.add_argument('args',nargs='*');main(p.parse_args())

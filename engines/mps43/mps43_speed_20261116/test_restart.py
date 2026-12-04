"""Bounded seven fresh processes; no MPS evolution or43 optimization."""
from pathlib import Path
import subprocess,os,json,time,hashlib
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=Path('D:/Desktop/DATA/GRAPE/performance-archive-20261117/mps43-resume-20261117-test02')
JULIA='C:/Users/Administrator/.julia/juliaup/julia-1.12.7+0.x64.w64.mingw32/bin/julia.exe'
def main():
    OUT.mkdir(parents=True,exist_ok=False)
    guarded=[HERE/n for n in ('optimizer_checkpoint.jl','test_optimizer_restart.jl','train_prepared.jl','run_prepared.py')]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before={str(p):digest(p) for p in guarded};rows=[];started=time.monotonic()
    jobs=[('baseline','baseline','none')]+[(mode,kind,kind) for kind in ('pending_fg','completed_fg','accepted') for mode in ('checkpoint','resume')]
    for mode,folder,kind in jobs:
        out=OUT/folder;out.mkdir(exist_ok=True)
        command=[JULIA,'--project=@v1.12','--threads=1',str(HERE/'test_optimizer_restart.jl'),mode,str(out),kind]
        with (out/(mode+'.log')).open('wb') as log:
            p=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            try:p.wait(timeout=min(120,max(1,480-(time.monotonic()-started))))
            except subprocess.TimeoutExpired:
                subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],stdout=subprocess.DEVNULL);p.wait();raise
        rows.append(dict(mode=mode,boundary=kind,exit_code=p.returncode,command=command))
        (OUT/'RUN.json').write_text(json.dumps(dict(rows=rows),indent=2))
        if p.returncode:raise RuntimeError(f'{mode}/{kind} failed; see log')
    result=dict(passed=True,rows=rows,seconds=time.monotonic()-started,source_unchanged=all(digest(Path(p))==h for p,h in before.items()),
        MPS_evolutions=0,physical_FG=0,scope='real LBFGSB fresh-process classical Rosenbrock trajectory; not43 numerical qualification')
    (OUT/'RUN.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()

"""Tomorrow's explicit launch. No training wall-time limit. --prepare never trains."""
from pathlib import Path
import argparse,csv,datetime,hashlib,importlib.util,json,os,shutil,subprocess,sys,time,tomllib
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PREP=ROOT/'reports/mps43-speed-20261116/prepared'
QUAL=ROOT/'reports/julia-discipline-20261117/QUALIFICATION.json'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
owned=load('prepared_owned',ROOT/'exp/run_n12_svd_t3.py')
def sources():
    files=[HERE/x for x in ('train_prepared.jl','run_prepared.py','optimizer_checkpoint.jl','setup_check.jl','smooth_backend_merged.jl','smooth_backend_prepared.jl','smooth_spectral_parts.jl','spectrum_workspace.jl','factor_cache_parts_release.jl','link_remap.jl')]
    files += [ROOT/'exp/mps43_workspace_20261116/compact_backend.jl']
    files += [ROOT/'exp/mps43_spectral_workspace_20261116'/x for x in ('backend.jl','spectral_workspace.jl')]
    files += [ROOT/'exp'/x for x in ('projector_chart_compression_20261115.jl','mps_fused_backend.jl','mps_saved_readout_20261116.jl','present_mps43_standard_20261116.py','run_mps43_overnight.py','run_n12_svd_t3.py')]
    files += [ROOT/'MPS-UDG-Framework'/x for x in ('mps_grape_core.jl','mps_svd_ad.jl','mps_phase_mpo.jl','bridge.py','stage_runner.py')]
    files += [p for p in (ROOT/'MPS-UDG-Framework/vendor/MatrixAlgebraKit').glob('*') if p.is_file()]
    return files
def fingerprint():return {str(p):owned.digest(p) for p in sources()}
def input_fingerprint():
    base=ROOT/'reports/mps43-10iter-5h-20261110'
    paths=[base/'input'/n for n in ('geometry.tsv','original.metis','original.coords.tsv','expected.kernel_graph','expected.mapping.csv')]
    paths += [base/'train/best_candidate.jls',ROOT/'reports/n12-performance-job-20261112/input/pulse.csv']
    return {str(p):owned.digest(p) for p in paths}
def prepare():
    if PREP.exists():raise RuntimeError('setup already exists; preserve it rather than overwrite')
    PREP.mkdir(parents=True)
    command=[owned.JULIA,'--project=@v1.12','--threads=8',str(HERE/'setup_check.jl'),str(PREP/'setup')]
    with (PREP/'setup.log').open('wb') as log:
        code=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
    setup=tomllib.loads((PREP/'setup/setup.toml').read_text()) if (PREP/'setup/setup.toml').exists() else {}
    restart=tomllib.loads((PREP/'setup/restart_setup.toml').read_text()) if (PREP/'setup/restart_setup.toml').exists() else {}
    owned.write_json(PREP/'SETUP.json',dict(passed=code==0 and setup.get('passed',False) and restart.get('passed',False),exit_code=code,setup=setup,restart=restart,training_started=False,
        training_duration_limit_seconds=None,initial='original successfulN12 physical initial pulse, increasing delta; not optimized pulse',
        sources=fingerprint(),inputs=input_fingerprint()))
    if code:raise RuntimeError('setup failed; see setup.log')
    print('SETUP_PASS; training NOT started; numerical qualification still required')
def checked_ready():
    setup=json.loads((PREP/'SETUP.json').read_text());qual=json.loads(QUAL.read_text())
    if not setup['passed'] or not qual.get('passed'):raise RuntimeError('setup/numerical speed qualification not passed')
    current=fingerprint()
    if current!=setup['sources']:raise RuntimeError('prepared sources changed: rerun explicit setup in a new revision')
    if input_fingerprint()!=setup['inputs']:raise RuntimeError('prepared graph/order/N12 initial input changed')
    for path,digest in qual['qualified_sources'].items():
        if owned.digest(Path(path))!=digest:raise RuntimeError('qualified numeric source changed')
    return setup,qual
def run_child(command,folder,env,limit=None,stopfile=None):
    folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    info=dict(status='running',command=command,started_epoch=time.time(),duration_limit_seconds=limit)
    owned.write_json(folder/'PROCESS.json',info)
    with (folder/'run.log').open('wb') as log,(folder/'memory.jsonl').open('w') as metrics:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        info['pid']=process.pid;owned.write_json(folder/'PROCESS.json',info)
        try:
            while process.poll() is None:
                try:m=owned.memory(process)
                except Exception as exc:m=dict(status='unavailable',reason=type(exc).__name__)
                metrics.write(json.dumps(dict(seconds=time.monotonic()-start,**m))+'\n');metrics.flush()
                if stopfile and stopfile.exists():info['user_stop']=True;owned.stop(process);break
                if limit is not None and time.monotonic()-start>=limit:info['timeout']=True;owned.stop(process);break
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:pass
        finally:owned.stop(process)
    info.update(exit_code=process.returncode,seconds=time.monotonic()-start,status='completed' if process.returncode==0 else 'partial')
    owned.write_json(folder/'PROCESS.json',info);return info
def start(a):
    setup,qual=checked_ready()
    resume=Path(a.resume).resolve() if a.resume else None
    checkpoint=resume/'train/optimizer_checkpoint.jls' if resume else None
    if resume:
        if not checkpoint.is_file() and not Path(str(checkpoint)+'.prev').is_file():raise RuntimeError('no saved optimizer checkpoint')
        if json.loads((resume/'SOURCE-BEFORE.json').read_text())!=fingerprint():raise RuntimeError('resume source versions differ; exact resume refused')
    out=Path(a.out).resolve() if a.out else Path('D:/Desktop/DATA/GRAPE/43atoms')/('run-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    state=dict(status='starting',supervisor_pid=os.getpid(),output=str(out),training_duration_limit_seconds=None,
        initial='N12 original initial, no warmstart',maxiter=a.iterations,max_new_fg=a.maxfg,started_epoch=time.time(),
        resumed_from=str(resume) if resume else None,pause_after_accepted=a.pause_after)
    def save():owned.write_json(out/'RUN.json',state)
    before=fingerprint();owned.write_json(out/'SOURCE-BEFORE.json',before)
    for p in sources():
        q=out/'source'/p.relative_to(ROOT);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    inputdir=out/'input';inputdir.mkdir()
    for p in (ROOT/'reports/mps43-10iter-5h-20261110/input').iterdir():
        if p.is_file() and not p.name.startswith('n12_'):shutil.copyfile(p,inputdir/p.name)
    # The launch actually uses the frozen prepared input checked before start;
    # overwrite inherited old43 pulse in the bundle with N12 physical initial.
    shutil.copyfile(ROOT/'reports/n12-performance-job-20261112/input/pulse.csv',inputdir/'initial_pulse.csv')
    save()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',SMOOTH_MAXITER=str(a.iterations),SMOOTH_MAXFG=str(a.maxfg),
        SMOOTH_PAUSE_AFTER=str(a.pause_after),SMOOTH_RESUME_CHECKPOINT=str(checkpoint) if resume else '')
    try:
        state['status']='training';save()
        state['train']=run_child([owned.JULIA,'--project=@v1.12','--threads=8','--gcthreads=1',str(HERE/'train_prepared.jl'),str(out/'train'),'train'],out/'train',env,limit=None,stopfile=out/'STOP_REQUEST')
        summary_file=out/'train/summary.toml'
        summary=tomllib.loads(summary_file.read_text()) if summary_file.exists() else {}
        paused=summary.get('stop_reason','').startswith('checkpoint_pause_')
        state['pause_checkpoint_saved']=bool(paused and summary.get('checkpoint_saved'))
        best=out/'train/best_candidate.jls'
        if paused and not best.exists():
            state['status']='paused';return
        if not best.exists():raise RuntimeError('no valid completedFG; preserve partial without fabricated readout')
        state['status']='readout';save()
        state['readout']=run_child([owned.JULIA,'--project=@v1.12','--threads=2',str(ROOT/'exp/mps_saved_readout_20261116.jl'),str(best),str(out/'output')],out/'readout',env,limit=900)
        if (out/'output/top10_kernel_candidates.csv').exists():
            old=load('prepared_lift',ROOT/'exp/run_mps43_overnight.py');old.OUT=out;original_rows=old.rows;old.rows=lambda p:original_rows(p)[:1]
            state['lift']=old.lift_candidates(time.monotonic()+60)
        state['status']='presentation';save()
        if (out/'output/raw_observed_top10.csv').exists() and (out/'lift/candidate_01/bridge/result.json').exists():
            with (out/'presentation.log').open('wb') as log:
                code=subprocess.run([sys.executable,str(ROOT/'exp/present_mps43_standard_20261116.py'),str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=120).returncode
            state['presentation_exit_code']=code
            if code==0:
                for name in ('MPS_RESULT.png','MPS_KERNEL_LIFT.png'):shutil.copyfile(out/'presentation'/name,out/name)
        state['status']='paused' if paused else 'completed' if state['train']['exit_code']==0 and state['readout']['exit_code']==0 else 'partial'
    except BaseException as exc:state.update(status='failed_or_partial',error=f'{type(exc).__name__}: {exc}')
    finally:
        state['sources_unchanged']=before==fingerprint();save()
        if state['status']=='paused' and state.get('pause_checkpoint_saved'):
            owned.write_json(out/'SAFE_TO_SHUTDOWN.json',dict(job_children_exited=True,optimizer_checkpoint_saved=True,
                resume_from=str(out),system_shutdown_performed=False,scope='this owned job only, not unrelated apps/services'))
        (out/'REPORT.md').write_text('# Prepared43 MPS run\n\n```json\n'+json.dumps(state,indent=2)+'\n```\n\nNo training wall-time cutoff; independent readout/lift limits. Raw approximate MPS outcomes only; physical convergence not established by optimizer convergence.\n',encoding='utf-8')
    print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--start',action='store_true');g.add_argument('--resume',metavar='RUN_DIRECTORY');p.add_argument('--out');p.add_argument('--iterations',type=int,default=20);p.add_argument('--maxfg',type=int,default=200);p.add_argument('--pause-after',type=int,default=0)
    a=p.parse_args();assert a.iterations>0 and a.maxfg>0 and a.pause_after>=0
    prepare() if a.prepare else start(a)

"""Exercise actual supervisor start/pause/resume orchestration with fake children."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util,json,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('resume_supervisor_under_test',Path(__file__).with_name('run_prepared.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
FIX=ROOT/'reports/mps43-resume-20261117/runner-test-fixture'

class SupervisorTest(unittest.TestCase):
    def setUp(self):
        self.root=FIX/self._testMethodName;self.root.mkdir(parents=True,exist_ok=False)
        base=self.root/'reports/mps43-10iter-5h-20261110/input';base.mkdir(parents=True)
        (base/'geometry.tsv').write_text('fixture, not real geometry')
        pulse=self.root/'reports/n12-performance-job-20261112/input/pulse.csv';pulse.parent.mkdir(parents=True);pulse.write_text('fixture')
        self.fp={'fixture':'unchanged'};self.calls=[]
    def run_job(self,resume=None,best=True):
        def fake_child(command,folder,env,**kwargs):
            self.calls.append((command,dict(env)));folder.mkdir(parents=True,exist_ok=True)
            if folder.name=='train':
                (folder/'summary.toml').write_text('stop_reason="checkpoint_pause_requested"\ncheckpoint_saved=true\n')
                (folder/'optimizer_checkpoint.jls').write_bytes(b'fixture')
                if best:(folder/'best_candidate.jls').write_bytes(b'fixture')
            return {'exit_code':0,'seconds':0}
        a=SimpleNamespace(resume=str(resume) if resume else None,out=str(self.root/'run'),iterations=20,maxfg=200,pause_after=0)
        with patch.object(m,'ROOT',self.root),patch.object(m,'checked_ready',return_value=({},{})),patch.object(m,'fingerprint',return_value=self.fp),patch.object(m,'sources',return_value=[]),patch.object(m,'run_child',side_effect=fake_child):
            m.start(a)
        return self.root/'run'
    def test_manual_pause_with_readout(self):
        out=self.run_job()
        self.assertEqual(json.loads((out/'RUN.json').read_text())['status'],'paused')
        self.assertTrue((out/'SAFE_TO_SHUTDOWN.json').exists())
        self.assertEqual(len(self.calls),2)
        self.assertEqual(self.calls[0][1]['SMOOTH_PAUSE_AFTER'],'0')
        self.assertEqual(self.calls[0][1]['SMOOTH_RESUME_CHECKPOINT'],'')
    def test_pause_before_first_best(self):
        out=self.run_job(best=False)
        self.assertTrue((out/'SAFE_TO_SHUTDOWN.json').exists());self.assertEqual(len(self.calls),1)
    def test_exact_resume_pointer(self):
        old=self.root/'old';(old/'train').mkdir(parents=True)
        (old/'train/optimizer_checkpoint.jls.prev').write_bytes(b'fixture previous generation')
        (old/'SOURCE-BEFORE.json').write_text(json.dumps(self.fp))
        out=self.run_job(resume=old)
        self.assertEqual(self.calls[0][1]['SMOOTH_RESUME_CHECKPOINT'],str(old/'train/optimizer_checkpoint.jls'))
        self.assertEqual(json.loads((out/'RUN.json').read_text())['resumed_from'],str(old))
    def test_changed_sources_rejected_before_children(self):
        old=self.root/'old';(old/'train').mkdir(parents=True)
        (old/'train/optimizer_checkpoint.jls').write_bytes(b'fixture')
        (old/'SOURCE-BEFORE.json').write_text(json.dumps({'fixture':'changed'}))
        with self.assertRaisesRegex(RuntimeError,'source versions differ'):self.run_job(resume=old)
        self.assertEqual(self.calls,[])

if __name__=='__main__':unittest.main()

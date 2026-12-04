import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mps_pipeline as mp
from stage_runner import StageRunner


class FakeProcess:
    pid = 987654321
    returncode = None
    def poll(self): return self.returncode
    def wait(self, timeout=None):
        if self.returncode is None:
            raise KeyboardInterrupt
        return self.returncode
    def kill(self): self.returncode = -9


class LifecycleTests(unittest.TestCase):
    def test_interrupt_cleans_owned_stage(self):
        process = FakeProcess()
        runner = StageRunner(popen=lambda *args, **kw: process)
        with tempfile.TemporaryDirectory() as folder, patch('stage_runner.subprocess.run'):
            with self.assertRaises(KeyboardInterrupt):
                runner.run(['fake'], Path(folder) / 'log', 1)
        self.assertEqual(process.returncode, -9)

    def test_malformed_coordinates_and_nan_have_summaries(self):
        for kind in ['bad_coords', 'nan', 'missing_coords']:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                p = Path(folder)
                g = p / 'g.graph'
                g.write_text('3 2\n2\n1 3\n2\n')
                c = p / 'g.coords.tsv'
                c.write_text('bad row' if kind == 'bad_coords' else 'idx\tx\ty\tweight\n0\t0\t0\t1\n1\t1\t0\t1\n2\t2\t0\t1\n')
                args = ['--graph', str(g), '--out-dir', str(p / 'run'), '--rb', 'nan' if kind == 'nan' else '1.5']
                if kind == 'missing_coords': args += ['--coords', str(p / 'absent.tsv')]
                with patch.object(mp, 'resolve_julia') as launch:
                    self.assertNotEqual(mp.main(args), 0)
                    launch.assert_not_called()
                r = json.loads((p / 'run/auto_result.json').read_text(encoding='utf-8'))
                self.assertEqual(r['status'], 'failed')
                self.assertIn('lifted', r)
                self.assertIn('checks', r)

    def test_same_entry_runs_complete_pipeline_with_fake_stages(self):
        fixture = ROOT / 'runs/_auto_n6'
        if not fixture.is_dir():
            fixture = ROOT / 'fixtures/n6'
        if not fixture.is_dir():
            self.skipTest('historical fixture is retained in source project only')
        called = []
        class Bridge:
            pid = 987654321
            def __init__(self, command, **kwargs):
                self.directory = Path(command[command.index('--out-dir') + 1])
                for f in (fixture / 'bridge').iterdir():
                    if f.is_file() and not f.name.startswith('kernel_solution'):
                        shutil.copy2(f, self.directory / f.name)
            def poll(self):
                return 0 if (self.directory / 'kernel_solution.txt').exists() else None
            def wait(self, timeout=None): return 0
        class Runner:
            closed = False
            def remaining(self, seconds): return seconds
            def own(self, process): return process
            def close(self): self.closed = True
            def run(self, command, log, timeout, env):
                name = 'grape' if Path(command[2]).name.startswith('grape_') else 'mps'
                called.append(name)
                out = Path(log).parent
                files = (['pulse.csv', 'pulse_meta.txt', 'cost_diag.csv'] if name == 'grape' else
                         ['samples.csv', 'mps_meta.txt', 'mps_probs_meta.txt'])
                for file in files: shutil.copy2(fixture / file, out / file)
                meta = out / ('pulse_meta.txt' if name == 'grape' else 'mps_meta.txt')
                data = mp.read_kv(meta)
                data['geometry_sha256'] = mp.sha256(out / 'geometry.tsv')
                if name == 'mps': data['pulse_sha256'] = mp.sha256(out / 'pulse.csv')
                mp.write_kv(meta, data)
                if name == 'mps':
                    assert '--verify-fixed-pulse' in command
                    assert '--reuse-optimized-state' not in command
                    assert float(command[command.index('--dt-fine') + 1]) == .005
                    mp.write_kv(out / 'pulse_verification.txt', {'status': 'not_converged',
                        'scope': 'fake-stage lifecycle test; no quantum calculation'})
                return 0, False, .001
        runner = Runner()
        with tempfile.TemporaryDirectory() as folder, patch.object(mp, 'resolve_julia', return_value='fake-julia'), \
                patch.object(mp.subprocess, 'run') as version:
            version.return_value.returncode = 0
            version.return_value.stdout = 'fake Julia; no process started'
            args = ['--graph', str(fixture / 'bridge/input.metis'), '--coords', str(fixture / 'bridge/input.coords.tsv'),
                    '--out-dir', folder, '--rb', '2']
            self.assertEqual(mp.main(args, runner=runner, bridge_factory=Bridge), 0)
            result = json.loads((Path(folder) / 'auto_result.json').read_text(encoding='utf-8'))
            self.assertEqual(called, ['grape', 'mps'])
            self.assertTrue(runner.closed)
            self.assertTrue(result['checks']['weight_identity'])
            self.assertEqual(result['accuracy']['status'], 'not_converged')
            self.assertEqual(result['solver']['kernel_weight'], 11)
            self.assertEqual(result['lifted']['weight_original'], 25)
            self.assertTrue((Path(folder) / 'physical_coords.tsv').is_file())


if __name__ == '__main__': unittest.main()

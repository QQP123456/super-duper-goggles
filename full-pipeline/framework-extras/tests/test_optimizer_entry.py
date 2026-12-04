"""CLI rejects incompatible full-capacity settings before external processes."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mps_pipeline as pipeline

class FullCapacityEntryTests(unittest.TestCase):
    def test_incompatible_settings_do_not_launch(self):
        cases=[[],['--grape-backend','dense','--cutoff','0'],
               ['--cutoff','0','--adaptive-maxdim','128'],
               ['--cutoff','0','--verify-maxdim','128'],
               ['--cutoff','0','--mps-replay']]
        for extra in cases:
            with self.subTest(extra=extra),patch.object(pipeline,'resolve_julia') as launch:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                    pipeline.main(['--graph','unused','--out-dir','unused',
                                   '--mps-optimizer','lbfgsb-fullcapacity',*extra])
                self.assertEqual(failure.exception.code,2)
                launch.assert_not_called()

if __name__=='__main__':unittest.main()

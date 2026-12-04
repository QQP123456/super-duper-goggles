import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mps_pipeline as pipeline


class TestInputArchive(unittest.TestCase):
    def test_missing_geometry_is_archived_and_stops_before_julia(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'external.graph'
            source.write_text('2 1\n2\n1\n')
            out = root / 'run'
            fake = types.SimpleNamespace(analyze_graph=lambda g, **kw: {'status': 'unknown'})
            with patch.dict(sys.modules, udg_geometry=fake), patch.object(pipeline, 'resolve_julia') as julia:
                self.assertEqual(pipeline.main(['--graph', str(source), '--out-dir', str(out), '--layout-seconds', '0']), 2)
                julia.assert_not_called()
            self.assertEqual((out / 'input' / source.name).read_bytes(), source.read_bytes())
            self.assertEqual(json.loads((out / 'udg_preflight.json').read_text())['status'], 'unknown')

    def test_coordinate_threshold_is_inferred_before_julia(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph = root / 'g.graph'
            graph.write_text('3 2\n2\n1 3\n2\n')
            coords = root / 'g.coords.tsv'
            coords.write_text('idx\tx\ty\tweight\n0\t0\t0\t1\n1\t1\t0\t1\n2\t2\t0\t1\n')
            out = root / 'run'
            with patch.object(pipeline, 'resolve_julia', side_effect=RuntimeError('stop before Julia')):
                pipeline.main(['--graph', str(graph), '--out-dir', str(out), '--rb', '0'])
            result = json.loads((out / 'auto_result.json').read_text(encoding='utf-8'))
            self.assertEqual(result['inferred_rb']['value'], 1.5)
            self.assertTrue((out / 'input' / coords.name).is_file())


if __name__ == '__main__':
    unittest.main()

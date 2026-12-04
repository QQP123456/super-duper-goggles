import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bridge
import udg_layout


class LayoutTests(unittest.TestCase):
    def test_seven_atom_edge_graph_gets_certified_coordinates(self):
        try:
            import scipy
        except ImportError:
            self.skipTest('optional SciPy not installed')
        g = bridge.read_metis(ROOT / 'examples/seven.graph')
        result = udg_layout.find_layout(g, seconds=2, seed=1)
        self.assertEqual(result['status'], 'verified', result)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'coords.tsv'
            udg_layout.write_coords(path, g, result['points'])
            proof = bridge.verify_udg(g, bridge.read_coords(path), 1.0)
            self.assertTrue(proof['verified'])
            self.assertTrue(path.with_suffix('.svg').is_file())

    def test_star_is_rejected_without_attempting_embedding(self):
        g = bridge.MetisGraph(7, 6, 10, [1] * 7, [set(range(1, 7))] + [{0} for _ in range(6)])
        self.assertEqual(udg_layout.find_layout(g, seconds=1)['status'], 'non_udg')

    def test_isolated_vertex_format_and_nonfinite_threshold(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'g.graph'
            path.write_text('2 0\n\n\n')
            g = bridge.read_metis(path)
            self.assertEqual(g.adj, [set(), set()])
            c = bridge.Coords(0, {0: 0., 1: 2.}, {0: 0., 1: 0.}, {0: 1, 1: 1})
            with self.assertRaises(ValueError): bridge.verify_udg(g, c, math.nan)


if __name__ == '__main__': unittest.main()

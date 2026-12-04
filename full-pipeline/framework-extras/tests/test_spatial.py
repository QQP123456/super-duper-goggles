#!/usr/bin/env python
"""Fast parity tests: pairwise vs optional cKDTree UDG verification."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bridge  # noqa: E402
import udg_spatial  # noqa: E402


def grid_graph(nx=10, ny=6, rb=1.5):
    n = nx * ny
    pts = [(float(i % nx), float(i // nx)) for i in range(n)]
    adj = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            if d <= rb:
                adj[i].add(j)
                adj[j].add(i)
    g = bridge.MetisGraph(n=n, declared_m=sum(len(a) for a in adj) // 2,
                          fmt=10, weights=[1] * n, adj=adj)
    c = bridge.Coords(0, {i: pts[i][0] for i in range(n)},
                      {i: pts[i][1] for i in range(n)},
                      {i: 1 for i in range(n)})
    return g, c


def two_point(x1=1.0, rb=1.0):
    g = bridge.MetisGraph(n=2, declared_m=1, fmt=10,
                          weights=[1, 1], adj=[{1}, {0}])
    c = bridge.Coords(0, {0: 0.0, 1: x1}, {0: 0.0, 1: 0.0}, {0: 1, 1: 1})
    return g, c, rb


@unittest.skipUnless(udg_spatial.scipy_available(), "SciPy not installed")
class TestSpatialParity(unittest.TestCase):
    def _both(self, g, c, rb):
        p = bridge.verify_udg(g, c, rb, backend="pairwise")
        k = bridge.verify_udg(g, c, rb, backend="kdtree")
        return p, k

    def test_grid_valid_graph_matches(self):
        g, c = grid_graph()
        p, k = self._both(g, c, 1.5)
        self.assertEqual(p["backend"], "pairwise")
        self.assertEqual(k["backend"], "kdtree")
        for key in ("verified", "bad_edges", "bad_nonedges", "ambiguous_pairs"):
            self.assertEqual(p[key], k[key], key)
        self.assertAlmostEqual(p["max_edge_distance"], k["max_edge_distance"], places=12)
        self.assertAlmostEqual(p["min_nonedges_distance"],
                               k["min_nonedges_distance"], places=12)
        self.assertTrue(k["stats_complete"])
        self.assertTrue(k["kdtree_available"])

    def test_invalid_nonedge_inside_rb_matches(self):
        g = bridge.MetisGraph(n=3, declared_m=1, fmt=10,
                              weights=[1, 1, 1], adj=[{1}, {0}, set()])
        c = bridge.Coords(0, {0: 0.0, 1: 1.0, 2: 0.5},
                          {0: 0.0, 1: 0.0, 2: 0.5},
                          {0: 1, 1: 1, 2: 1})
        p, k = self._both(g, c, 1.0)
        self.assertFalse(p["verified"])
        self.assertFalse(k["verified"])
        self.assertEqual(p["bad_nonedges"], k["bad_nonedges"])

    def test_exact_threshold_edge_matches(self):
        g, c, rb = two_point(1.0, 1.0)
        p, k = self._both(g, c, rb)
        self.assertTrue(p["verified"])
        self.assertTrue(k["verified"])

    def test_edge_just_above_threshold_is_ambiguous_both(self):
        g, c, rb = two_point(1.0000000002, 1.0)
        p, k = self._both(g, c, rb)
        self.assertFalse(p["verified"])
        self.assertFalse(k["verified"])
        self.assertEqual(p["ambiguous_pairs"], 1)
        self.assertEqual(k["ambiguous_pairs"], 1)

    def test_unknown_rb_forces_pairwise(self):
        g, c = grid_graph()
        r = bridge.verify_udg(g, c, None, backend="kdtree")
        self.assertEqual(r["backend"], "pairwise")
        self.assertTrue(r["stats_complete"])
        self.assertIsNotNone(r["min_nonedges_distance"])

    def test_auto_small_uses_pairwise(self):
        g, c = grid_graph()
        r = bridge.verify_udg(g, c, 1.5, backend="auto")
        self.assertEqual(r["backend"], "pairwise")

    def test_scipy_missing_falls_back(self):
        g, c = grid_graph()
        old = bridge.SpatialIndex
        bridge.SpatialIndex = None
        try:
            r = bridge.verify_udg(g, c, 1.5, backend="kdtree")
        finally:
            bridge.SpatialIndex = old
        self.assertEqual(r["backend"], "pairwise_fallback")
        self.assertFalse(r["kdtree_available"])
        self.assertTrue(r["stats_complete"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

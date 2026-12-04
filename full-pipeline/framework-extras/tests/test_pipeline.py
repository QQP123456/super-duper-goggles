#!/usr/bin/env python
"""Offline tests for the auto-pipeline helpers (no Julia, no engine)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bridge  # noqa: E402
import mps_pipeline as mp  # noqa: E402


class TestWeightedCost(unittest.TestCase):
    def test_bit_order_matches_metis_order(self):
        # bits[0] is kernel vertex 0; "100" selects vertex 0 only.
        weights = [5, 2, 3]
        edges = [(0, 1)]
        self.assertEqual(mp.compute_cost("100", weights, edges, 6.0), -5.0)
        self.assertEqual(mp.compute_cost("110", weights, edges, 6.0), -7.0 + 6.0)
        self.assertEqual(mp.compute_cost("101", weights, edges, 6.0), -8.0)

    def test_repair_removes_conflict_and_keeps_high_weight(self):
        weights = [10, 1, 10]
        adj = [{1}, {0, 2}, {1}]
        vec, method, val = mp.repair([1, 1, 0], weights, adj)
        self.assertTrue(mp.independent(vec, adj), method)
        self.assertEqual(val, 20)
        self.assertEqual(vec, [1, 0, 1])

    def test_repair_is_feasible_on_path(self):
        weights = [3, 2, 4, 1]
        adj = [{1}, {0, 2}, {1, 3}, {2}]
        vec, method, val = mp.repair([1, 0, 1, 0], weights, adj)
        self.assertTrue(mp.independent(vec, adj), method)
        self.assertEqual(val, 7)


class TestGeometry(unittest.TestCase):
    def test_geometry_scale_and_roundtrip(self):
        kernel = bridge.MetisGraph(n=3, declared_m=3, fmt=10,
                                   weights=[1, 2, 3],
                                   adj=[{1, 2}, {0, 2}, {0, 1}])
        kxy = [(0.0, 0.0), (1.0, 0.0), (0.5, 3 ** 0.5 / 2)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "geometry.tsv"
            info = mp.write_geometry(p, kernel, kxy, 1.1, 6.0)
            text = p.read_text(encoding="utf-8")
            self.assertIn("N 3", text)
            self.assertIn("EDGES 3", text)
            self.assertAlmostEqual(info["mean_edge"], 1.0, places=12)
            self.assertAlmostEqual(info["scale"], 6.0, places=12)
            self.assertEqual(info["sha256"], mp.sha256(p))
            self.assertEqual(sum(1 for ln in text.splitlines() if ln.startswith("E ")), 3)

    def test_kernel_coords_parse_and_mapping(self):
        orig = bridge.MetisGraph(n=3, declared_m=1, fmt=10,
                                 weights=[4, 5, 6],
                                 adj=[{1}, {0}, set()])
        kernel = bridge.MetisGraph(n=2, declared_m=1, fmt=10,
                                   weights=[4, 5], adj=[{1}, {0}])
        orig_coords = bridge.Coords(0, {0: 0.0, 1: 1.0, 2: 2.0},
                                    {0: 0.0, 1: 0.0, 2: 0.0}, {0: 4, 1: 5, 2: 6})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "kernel.coords.tsv"
            p.write_text("# header\n0\t0\t0\t0\t4\n1\t1\t1\t0\t5\n", encoding="utf-8")
            kxy = mp.parse_kernel_coords(p, 2, [0, 1], orig_coords, orig)
            self.assertEqual(kxy, [(0.0, 0.0), (1.0, 0.0)])


class TestIO(unittest.TestCase):
    def test_read_samples(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "samples.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["sample", "b0", "b1", "b2"])
                w.writerow([1, 1, 0, 1])
                w.writerow([2, 0, 1, 0])
            rows = mp.read_samples(p, 3)
            self.assertEqual(rows, [[1, 0, 1], [0, 1, 0]])

    def test_write_solution_atomic(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mp._write_solution(d, [1, 0, 1])
            self.assertEqual((d / "kernel_solution.txt").read_text().split(), ["1", "0", "1"])
            self.assertFalse((d / "kernel_solution.txt.tmp").exists())

    def test_read_kv(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.txt"
            p.write_text("a=1\nb=x=y\n# c=3\n", encoding="utf-8")
            self.assertEqual(mp.read_kv(p), {"a": "1", "b": "x=y"})


class TestSingleVertexBranch(unittest.TestCase):
    def test_single_vertex_is_trivial(self):
        weights = [5]
        adj = [set()]
        vec, method, val = mp.repair([0], weights, adj)
        self.assertEqual((vec, val), ([1], 5))

    def test_single_vertex_kernel_coords(self):
        orig = bridge.MetisGraph(n=2, declared_m=1, fmt=10,
                                 weights=[5, 1], adj=[{1}, {0}])
        kernel = bridge.MetisGraph(n=1, declared_m=0, fmt=10,
                                   weights=[5], adj=[set()])
        coords = bridge.Coords(0, {0: 0.0, 1: 1.0}, {0: 0.0, 1: 0.0}, {0: 5, 1: 1})
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "kernel.coords.tsv"
            p.write_text("# header\n0\t0\t0\t0\t5\n", encoding="utf-8")
            info = bridge.verify_kernel_coords(orig, kernel, [0], coords, 1.0, p)
            self.assertTrue(info["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

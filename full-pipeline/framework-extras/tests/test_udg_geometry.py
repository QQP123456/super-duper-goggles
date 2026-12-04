#!/usr/bin/env python
"""Fast tests for the abstract UDG preflight (stdlib only, no Julia)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bridge  # only for reading METIS in tests
import udg_geometry  # noqa: E402


def star(n_leaves, extra_leaf_edges=()):
    adj = [set() for _ in range(1 + n_leaves)]
    for i in range(1, 1 + n_leaves):
        adj[0].add(i)
        adj[i].add(0)
    for u, v in extra_leaf_edges:
        adj[u].add(v)
        adj[v].add(u)
    return udg_geometry.GraphView(1 + n_leaves, adj)


class TestK16(unittest.TestCase):
    def test_star_k16_is_non_udg_with_valid_witness(self):
        g = star(6)
        r = udg_geometry.analyze_graph(g, budget_seconds=2.0)
        self.assertEqual(r["status"], "non_udg")
        w = r["witness"]
        self.assertEqual(w["center"], 0)
        self.assertEqual(sorted(w["leaves"]), list(range(1, 7)))
        self.assertTrue(udg_geometry.validate_witness(g.adj, w["center"], w["leaves"]))
        self.assertTrue(r["complete"])

    def test_k16_with_one_leaf_edge_is_unknown(self):
        g = star(6, extra_leaf_edges=[(1, 2)])
        r = udg_geometry.analyze_graph(g, budget_seconds=2.0)
        self.assertEqual(r["status"], "unknown")
        self.assertIsNone(r["witness"])
        self.assertTrue(r["complete"])

    def test_path_is_unknown_not_udg_proof(self):
        adj = [{1}, {0, 2}, {1, 3}, {2}]
        r = udg_geometry.analyze_graph(udg_geometry.GraphView(4, adj), 2.0)
        self.assertEqual(r["status"], "unknown")
        self.assertIn("NOT proven", r["reason"])

    def test_zero_budget_returns_unknown_timed_out(self):
        r = udg_geometry.analyze_graph(star(6), budget_seconds=0.0)
        self.assertEqual(r["status"], "unknown")
        self.assertTrue(r["timed_out"])
        self.assertFalse(r["complete"])

    def test_invalid_witness_rejected(self):
        adj = [{1, 2}, {0}, {0}]
        self.assertFalse(udg_geometry.validate_witness(adj, 0, [1, 2]))

    def test_json_serializable(self):
        r = udg_geometry.analyze_graph(star(6), 1.0)
        json.dumps(r)


class TestRealExamples(unittest.TestCase):
    """Independent verification of the two examples named by the manager."""

    def test_125_graph_has_k16_witness(self):
        p = ROOT / "graphs" / "125.graph"
        g = bridge.read_metis(p)
        r = udg_geometry.analyze_graph(g, budget_seconds=5.0)
        self.assertEqual(r["status"], "non_udg", r)
        self.assertEqual(r["witness"]["center"], 2)
        self.assertEqual(sorted(r["witness"]["leaves"]),
                         [12, 23, 47, 83, 103, 111])
        self.assertTrue(udg_geometry.validate_witness(
            [set(a) for a in g.adj], 2, r["witness"]["leaves"]))

    def test_example_unweighted_kernel_has_k16_witness(self):
        p = Path(r"D:\Desktop\LearnAndReduce\instances\example_unweighted"
                 r"\example_unweighted_125_out.kernel_graph")
        if not p.is_file():
            self.skipTest(f"not found: {p}")
        g = bridge.read_metis(p)
        r = udg_geometry.analyze_graph(g, budget_seconds=5.0)
        self.assertEqual(r["status"], "non_udg", r)
        self.assertEqual(r["witness"]["center"], 2)
        leaves = r["witness"]["leaves"]
        self.assertEqual(len(leaves), 6)
        self.assertTrue(udg_geometry.validate_witness(
            [set(a) for a in g.adj], 2, leaves))
        # Independent check of the manager's reported witness set.
        self.assertTrue(udg_geometry.validate_witness(
            [set(a) for a in g.adj], 2, [0, 1, 3, 29, 38, 48]))


class TestCli(unittest.TestCase):
    def test_json_cli(self):
        with tempfile.TemporaryDirectory() as td:
            spec = Path(td) / "g.json"
            spec.write_text(json.dumps({
                "n": 7,
                "edges": [[0, i] for i in range(1, 7)],
            }), encoding="utf-8")
            p = subprocess.run([sys.executable, str(ROOT / "udg_geometry.py"),
                                "--json", str(spec), "--budget", "1"],
                               capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            data = json.loads(p.stdout)
            self.assertEqual(data["status"], "non_udg")


if __name__ == "__main__":
    unittest.main(verbosity=2)

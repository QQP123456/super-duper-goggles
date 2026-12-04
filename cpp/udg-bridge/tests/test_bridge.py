#!/usr/bin/env python
"""Offline unit tests for bridge.py (no WSL needed).

Run:  python -I -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bridge  # noqa: E402


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_run_dir(base: Path) -> Path:
    """Tiny consistent run: 6-vertex path, kernel of 4, offset 7."""
    run = base / "run"
    run.mkdir(parents=True)
    # original: v0-v1-v2-v3-v4-v5, weights 1..6
    write(run / "input.metis",
          "6 5 10\n"
          "1 2\n" "2 1 3\n" "3 2 4\n" "4 3 5\n" "5 4 6\n" "6 5\n")
    write(run / "input.coords.tsv",
          "# idx\tx\ty\tweight\tdegree\n"
          "0\t0\t0\t1\t1\n1\t1\t0\t2\t2\n2\t2\t0\t3\t2\n"
          "3\t3\t0\t4\t2\n4\t4\t0\t5\t2\n5\t5\t0\t6\t1\n")
    # kernel: originals 1..4 (0-based), weights inherited
    write(run / "kernel.kernel_graph",
          "4 3 10\n" "2 2\n" "3 1 3\n" "4 2 4\n" "5 3\n")
    write(run / "kernel.mapping.csv",
          "kernel_vertex,original_vertex\n1,2\n2,3\n3,4\n4,5\n")
    write(run / "kernel.coords.tsv",
          "# kernel_vertex\toriginal_vertex\tx\ty\toriginal_weight\n"
          "0\t1\t1\t0\t2\n1\t2\t2\t0\t3\n2\t3\t3\t0\t4\n3\t4\t4\t0\t5\n")
    meta = {
        "preserve_udg": True, "induced_subgraph_verified": True,
        "original_vertices": 6, "kernel_vertices": 4, "kernel_edges": 3,
        "offset": 7, "mapping_index_base": 1, "weights_may_change": True,
    }
    write(run / "kernel.metadata.json", json.dumps(meta))
    ready = dict(meta, stage="kernel_ready", awaiting_external_solution=True)
    write(run / "kernel.ready.json", json.dumps(ready))
    # kernel solution selects kernel 2 only (original 3); originals 1 and 4
    # touch the forced vertices 0 and 5 and therefore cannot be selected
    write(run / "kernel_solution.normalized.txt", "0\n0\n1\n0\n")
    # lifted = forced {0,5} + kernel selection {3}
    write(run / "lifted.sol", "1\n0\n0\n1\n0\n1\n")
    return run


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class TestParsers(unittest.TestCase):
    def test_win_to_wsl(self):
        self.assertEqual(bridge.win_to_wsl(Path("D:/a/b c/d.metis")),
                         "/mnt/d/a/b c/d.metis")
        self.assertEqual(bridge.win_to_wsl("/mnt/d/x"), "/mnt/d/x")

    def test_metis_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = write(Path(td) / "g.metis", "3 2 10\n5 2\n7 1 3\n9 2\n")
            g = bridge.read_metis(p)
            self.assertEqual((g.n, g.m, g.weights), (3, 2, [5, 7, 9]))
            self.assertEqual(g.adj[1], {0, 2})

    def test_metis_rejects_bad_edge_count(self):
        with tempfile.TemporaryDirectory() as td:
            p = write(Path(td) / "g.metis", "3 5 10\n1 2\n2 1\n3\n")
            with self.assertRaises(ValueError):
                bridge.read_metis(p)

    def test_coords_zero_and_one_based(self):
        with tempfile.TemporaryDirectory() as td:
            p = write(Path(td) / "c.tsv", "# idx\tx\ty\tweight\n0\t1\t2\t3\n")
            c = bridge.read_coords(p)
            self.assertEqual((c.x[0], c.weight[0]), (1.0, 3))
            p2 = write(Path(td) / "c.csv", "vertex,x_scaled,y_scaled,weight\n1,5,6,7\n")
            c2 = bridge.read_coords(p2)
            self.assertEqual((c2.x[0], c2.weight[0]), (5.0, 7))

    def test_solution_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            good = write(Path(td) / "s.txt", "# comment\n1\n0\n1\n")
            self.assertEqual(bridge.parse_solution(good, "vector", 3), [1, 0, 1])
            bad = write(Path(td) / "b.txt", "1\n2\n0\n")
            with self.assertRaises(ValueError):
                bridge.parse_solution(bad, "vector", 3)
            short = write(Path(td) / "sh.txt", "1\n0\n")
            with self.assertRaises(ValueError):
                bridge.parse_solution(short, "vector", 3)
            idx = write(Path(td) / "i.txt", "0\n2\n")
            self.assertEqual(bridge.parse_solution(idx, "indices", 3), [1, 0, 1])

    def test_extra_arg_whitelist(self):
        self.assertEqual(bridge.validate_extra_args(["--disable_heavy_set"]),
                         ["--disable_heavy_set"])
        for bad in ("--preserve_udg", "--kernel=/tmp/x", "--output=/tmp/y",
                    "--weight_source=unit", "--udg_full_sweeps", "--time_limit=1"):
            with self.assertRaises(ValueError):
                bridge.validate_extra_args([bad])


class TestVerifyFailClosed(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bridge-test-"))
        self.run = make_run_dir(self.tmp)
        self.a = Args(run_dir=str(self.run), rb=1.5)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _verify(self):
        code = bridge.cmd_verify(self.a)
        data = json.loads((self.run / "verify.json").read_text(encoding="utf-8"))
        return code, data

    def test_baseline_passes(self):
        code, data = self._verify()
        self.assertEqual(code, 0)
        self.assertTrue(data["verified"], data)

    def test_missing_lifted_fails(self):
        (self.run / "lifted.sol").unlink()
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])
        self.assertTrue(any("lifted" in e for e in data["errors"]))

    def test_illegal_token_fails(self):
        write(self.run / "lifted.sol", "1\n1\n0\n2\n0\n1\n")
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])
        self.assertTrue(any("illegal token" in e for e in data["errors"]))

    def test_adjacent_kernel_solution_fails(self):
        write(self.run / "kernel_solution.normalized.txt", "1\n1\n1\n1\n")
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])
        self.assertTrue(any("independent" in e for e in data["errors"]))

    def test_weight_identity_fails(self):
        # drop forced vertex 0: still independent, but 10 != 7 + 4
        write(self.run / "lifted.sol", "0\n0\n0\n1\n0\n1\n")
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])
        self.assertTrue(any("weight" in e for e in data["errors"]))

    def test_missing_coords_fails(self):
        (self.run / "input.coords.tsv").unlink()
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])
        self.assertTrue(any("UDG" in e for e in data["errors"]))

    def test_kernel_not_induced_fails(self):
        write(self.run / "kernel.kernel_graph", "4 2 10\n2 2\n3 1 3\n4 2 4\n5 3\n")
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])


class TestUdgBoundarySemantics(unittest.TestCase):
    def _g(self):
        return bridge.MetisGraph(n=3, declared_m=1, fmt=10,
                                 weights=[1, 1, 1], adj=[{1}, {0}, set()])

    def _coords(self, x2, y2):
        return bridge.Coords(0, {0: 0.0, 1: 1.0, 2: x2},
                             {0: 0.0, 1: 0.0, 2: y2},
                             {0: 1, 1: 1, 2: 1})

    def test_threshold_edge_is_legal(self):
        # Two vertices exactly at Rb: d <= Rb is an edge by the tool's rule.
        g = bridge.MetisGraph(n=2, declared_m=1, fmt=10,
                              weights=[1, 1], adj=[{1}, {0}])
        c = bridge.Coords(0, {0: 0.0, 1: 1.0}, {0: 0.0, 1: 0.0}, {0: 1, 1: 1})
        info = bridge.verify_udg(g, c, 1.0)
        self.assertTrue(info["verified"])
        self.assertEqual(info["bad_edges"], 0)
        self.assertEqual(info["ambiguous_pairs"], 0)

    def test_edge_just_above_rb_is_ambiguous(self):
        # Regression: d = 1.0000000002 > Rb=1 but inside the 1e-9 slack band.
        # It must not be accepted as a legal edge; exact d=Rb above still is.
        g = bridge.MetisGraph(n=2, declared_m=1, fmt=10,
                              weights=[1, 1], adj=[{1}, {0}])
        c = bridge.Coords(0, {0: 0.0, 1: 1.0000000002},
                          {0: 0.0, 1: 0.0}, {0: 1, 1: 1})
        info = bridge.verify_udg(g, c, 1.0)
        self.assertFalse(info["verified"])
        self.assertEqual(info["bad_edges"], 0)
        self.assertGreaterEqual(info["ambiguous_pairs"], 1)

    def test_equidistant_nonedges_is_conflict_with_rb(self):
        # Audit case: (0,0),(1,0),(-1,0), only 0-1 is an edge.
        info = bridge.verify_udg(self._g(), self._coords(-1.0, 0.0), 1.0)
        self.assertFalse(info["verified"])
        self.assertGreaterEqual(info["ambiguous_pairs"], 1)
        self.assertEqual(info["bad_nonedges"], 0)

    def test_equidistant_nonedges_is_conflict_without_rb(self):
        info = bridge.verify_udg(self._g(), self._coords(-1.0, 0.0), None)
        self.assertFalse(info["verified"])
        self.assertIn("conflict", info)

    def test_nonedge_inside_rb_fails(self):
        info = bridge.verify_udg(self._g(), self._coords(0.5, 0.5), 1.0)
        self.assertFalse(info["verified"])
        self.assertGreater(info["bad_nonedges"], 0)

    def test_edge_outside_rb_fails(self):
        info = bridge.verify_udg(self._g(), self._coords(-1.0, 0.0), 0.9)
        self.assertFalse(info["verified"])
        self.assertGreater(info["bad_edges"], 0)

    def test_clear_separation_without_rb_passes(self):
        info = bridge.verify_udg(self._g(), self._coords(-2.0, 0.0), None)
        self.assertTrue(info["verified"])


class TestKernelCoordTamper(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="bridge-kcoords-"))
        self.run = make_run_dir(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _verify(self):
        code = bridge.cmd_verify(Args(run_dir=str(self.run), rb=1.0))
        data = json.loads((self.run / "verify.json").read_text(encoding="utf-8"))
        return code, data

    def test_fixture_verifies(self):
        code, data = self._verify()
        self.assertEqual(code, 0, data)
        self.assertTrue(data["checks"]["kernel_coords"]["verified"])

    def test_tampered_coordinate_fails(self):
        p = self.run / "kernel.coords.tsv"
        p.write_text(p.read_text(encoding="utf-8").replace(
            "0\t1\t1\t0\t2", "0\t1\t99\t0\t2"), encoding="utf-8")
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])
        self.assertFalse(data["checks"]["kernel_coords"])

    def test_missing_kernel_coords_fails(self):
        (self.run / "kernel.coords.tsv").unlink()
        code, data = self._verify()
        self.assertNotEqual(code, 0)
        self.assertFalse(data["verified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

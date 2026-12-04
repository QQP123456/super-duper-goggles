#!/usr/bin/env python
"""Entry-point regression: udg.py auto fills defaults without Julia.

These tests mock subprocess.call; the only real subprocess is
``python udg.py auto --help``, which only prints mps_pipeline help.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import udg  # noqa: E402


class TestAutoDefaults(unittest.TestCase):
    def _run(self, args, inputs=(), ns=12345):
        captured = {}

        def fake_call(cmd):
            captured["cmd"] = list(cmd)
            return 0

        with mock.patch.object(udg.subprocess, "call", side_effect=fake_call), \
             mock.patch.object(udg.time, "time_ns", return_value=ns), \
             mock.patch("builtins.input", side_effect=list(inputs)):
            code = udg.auto(args)
        return code, captured["cmd"]

    def test_no_args_prompts_graph_and_creates_out_dir(self):
        code, cmd = self._run([], inputs=["D:/data/g.metis", "2"])
        self.assertEqual(code, 0)
        self.assertIn("--graph", cmd)
        self.assertEqual(cmd[cmd.index("--graph") + 1], "D:/data/g.metis")
        self.assertIn("--out-dir", cmd)
        self.assertEqual(Path(cmd[cmd.index("--out-dir") + 1]),
                         udg.ROOT / "runs" / "auto_12345")
        self.assertEqual(cmd[cmd.index("--rb") + 1], "2")

    def test_graph_only_creates_out_dir_without_asking_arbitrary_rb(self):
        code, cmd = self._run(["--graph", "g.metis"], inputs=["1.5"])
        self.assertEqual(code, 0)
        self.assertIn("--out-dir", cmd)
        self.assertEqual(cmd[cmd.index("--rb") + 1], "1.5")

    def test_explicit_out_dir_and_rb_are_preserved(self):
        code, cmd = self._run(["--graph", "g.metis", "--out-dir", "explicit",
                               "--rb", "3"])
        self.assertEqual(code, 0)
        self.assertEqual(cmd[cmd.index("--out-dir") + 1], "explicit")
        self.assertEqual(cmd[cmd.index("--rb") + 1], "3")
        self.assertEqual(cmd.count("--out-dir"), 1)

    def test_graph_equals_form_is_preserved(self):
        code, cmd = self._run(["--graph=g.metis", "--rb=2"])
        self.assertEqual(code, 0)
        self.assertIn("--graph=g.metis", cmd)
        self.assertIn("--rb=2", cmd)
        self.assertIn("--out-dir", cmd)

    def test_sibling_json_rb_avoids_prompt_and_rb_flag(self):
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "g.metis"
            g.write_text("2 1 10\n1 2\n1 1\n", encoding="utf-8")
            (Path(td) / "g.json").write_text('{"rb": 2.0}', encoding="utf-8")
            code, cmd = self._run(["--graph", str(g)], inputs=["0"])
            self.assertEqual(code, 0)
            self.assertEqual(cmd[cmd.index("--rb") + 1], "0")
            self.assertIn("--out-dir", cmd)

    def test_help_does_not_prompt_or_add_defaults(self):
        code, cmd = self._run(["--help"], inputs=[])
        self.assertEqual(code, 0)
        self.assertEqual(cmd[-1], "--help")
        self.assertNotIn("--out-dir", cmd)

    def test_real_help_subprocess_exits_zero_without_julia(self):
        p = subprocess.run([sys.executable, str(ROOT / "udg.py"), "auto", "--help"],
                           cwd=str(ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
        self.assertEqual(p.returncode, 0)
        self.assertIn("--out-dir", p.stdout)

    def test_run_cmd_uses_auto(self):
        text = (ROOT / "run.cmd").read_text(encoding="utf-8")
        self.assertIn("udg.py auto", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

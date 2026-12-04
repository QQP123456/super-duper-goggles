import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mps_pipeline as pipeline


class FriendlyErrors(unittest.TestCase):
    def test_non_udg_explains_reason_and_action_on_console(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            graph = root / 'star.graph'
            graph.write_text('7 6\n2 3 4 5 6 7\n1\n1\n1\n1\n1\n1\n')
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = pipeline.main(['--graph', str(graph), '--out-dir', str(root / 'run'), '--rb', '0'])
            self.assertEqual(code, 2)
            text = output.getvalue()
            self.assertIn('输入图已确认不是UDG', text)
            self.assertIn('下一步', text)
            self.assertIn('尚未执行缩减、GRAPE或MPS', text)
            record = json.loads((root / 'run/auto_result.json').read_text(encoding='utf-8'))
            self.assertIn('next_step', record['user_message'])

    def test_search_failure_does_not_claim_non_udg(self):
        reason, action = pipeline.failure_explanation({'layout_search': {'status': 'unknown'}})
        self.assertIn('不表示已证明', reason)
        self.assertIn('--layout-seconds', action)

    def test_rb_error_explains_zero_option(self):
        reason, action = pipeline.failure_explanation({'error': 'Rb必须为有限正数'})
        self.assertIn('Rb', reason)
        self.assertIn('输入0', action)


if __name__ == '__main__': unittest.main()

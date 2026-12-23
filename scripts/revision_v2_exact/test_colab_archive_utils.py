#!/usr/bin/env python3
"""Unit tests for scripts/revision_v2_exact/colab_archive_utils.py."""
from __future__ import annotations

import io
import json
import tarfile
import tempfile
from pathlib import Path

from colab_archive_utils import safe_extract_expected_jsons


def _make_tar(path: Path, entries: list[tuple[str, bytes, bytes, str]]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data, typ, linkname in entries:
            ti = tarfile.TarInfo(name=name)
            ti.type = typ
            if typ == tarfile.REGTYPE:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            else:
                ti.size = 0
                ti.linkname = linkname
                tf.addfile(ti)


def main() -> None:
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        dst = td / "results"
        dst.mkdir()
        sentinel = dst / "keep_existing.json"
        sentinel.write_text('{"safe": true}', encoding="utf-8")

        # 1. Valid archive succeeds and preserves unrelated files
        ok_tar = td / "ok.tar.gz"
        _make_tar(ok_tar, [("./a.json", json.dumps({"k23": 123}).encode(), tarfile.REGTYPE, "")])
        out = safe_extract_expected_jsons(ok_tar, dst, {"a.json": ["k23"]})
        assert out == [dst / "a.json"]
        assert json.loads((dst / "a.json").read_text(encoding="utf-8")) == {"k23": 123}
        assert json.loads(sentinel.read_text(encoding="utf-8")) == {"safe": True}

        # 2. Malicious / malformed cases MUST all be rejected without touching dst
        bad_cases = [
            ("path_traversal", [("../evil.json", b'{"k23": 1}', tarfile.REGTYPE, "")]),
            ("subdir_path", [("sub/a.json", b'{"k23": 1}', tarfile.REGTYPE, "")]),
            ("overwrite_unrelated", [
                ("a.json", b'{"k23": 1}', tarfile.REGTYPE, ""),
                ("keep_existing.json", b'{"pwned": true}', tarfile.REGTYPE, ""),
            ]),
            ("symlink_member", [("a.json", b"", tarfile.SYMTYPE, "/etc/passwd")]),
            ("invalid_json", [("a.json", b"{not valid json", tarfile.REGTYPE, "")]),
            ("missing_required_key", [("a.json", b'{"wrong_key": 1}', tarfile.REGTYPE, "")]),
            ("missing_expected_file", []),
        ]
        for label, entries in bad_cases:
            tp = td / f"bad_{label}.tar.gz"
            _make_tar(tp, entries)
            rejected = False
            try:
                safe_extract_expected_jsons(tp, dst, {"a.json": ["k23"]})
            except ValueError:
                rejected = True
            assert rejected, f"Case '{label}' was NOT rejected!"

        assert not (td / "evil.json").exists(), "Traversal file escaped!"
        assert json.loads(sentinel.read_text(encoding="utf-8")) == {"safe": True}, "Sentinel was overwritten!"
        assert json.loads((dst / "a.json").read_text(encoding="utf-8")) == {"k23": 123}, "Valid a.json was corrupted!"

    print("PASS colab_archive_utils: valid extract + all 7 malicious/malformed cases rejected cleanly")


if __name__ == "__main__":
    main()

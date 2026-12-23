#!/usr/bin/env python3
"""
scripts/revision_v2_exact/colab_archive_utils.py

Safe, filter-independent tar.gz extraction utility for Colab worker result archives.
Rejects path traversal, symlinks/hardlinks/special files, unexpected filenames,
and malformed JSON before atomically replacing whitelisted result files.
"""
from __future__ import annotations

import json
import os
import tarfile
import tempfile
from pathlib import Path
from typing import Mapping, Iterable

MAX_JSON_BYTES = 100 * 1024 * 1024  # 100 MiB safety cap


def _normalize_single_segment(name: str) -> str:
    raw = name.strip()
    if raw.startswith("./"):
        raw = raw[2:]
    if not raw or "/" in raw or "\\" in raw or raw in (".", "..") or ":" in raw:
        raise ValueError(f"Unsafe archive member path rejected: {name!r}")
    return raw


def safe_extract_expected_jsons(
    tar_path: Path,
    dest_dir: Path,
    expected_files: Mapping[str, Iterable[str]],
) -> list[Path]:
    """
    Validate and extract ONLY whitelisted regular JSON files from `tar_path`.

    Parameters
    ----------
    tar_path : Path
        Downloaded `.tar.gz` archive from Colab.
    dest_dir : Path
        Target results directory (only whitelisted filenames may be replaced).
    expected_files : Mapping[str, Iterable[str]]
        Mapping `{filename: required_top_level_keys}`.
        Every member in the archive must match a key in `expected_files`,
        and every key in `expected_files` must be present and valid JSON.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    expected_map = {k: set(v) for k, v in expected_files.items()}
    seen: set[str] = set()
    written: list[Path] = []

    with tempfile.TemporaryDirectory(dir=dest_dir, prefix=".colab_stage_") as tmp_dir_str:
        stage_dir = Path(tmp_dir_str)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    raise ValueError(
                        f"Non-regular tar member rejected: {member.name!r} (type={member.type!r})"
                    )
                fname = _normalize_single_segment(member.name)
                if fname not in expected_map:
                    raise ValueError(
                        f"Unexpected file in archive rejected: {fname!r} (expected only {sorted(expected_map)})"
                    )
                if fname in seen:
                    raise ValueError(f"Duplicate archive entry rejected: {fname!r}")
                if member.size < 0 or member.size > MAX_JSON_BYTES:
                    raise ValueError(f"Archive member size out of bounds ({member.size} B): {fname!r}")

                src_fh = tf.extractfile(member)
                if src_fh is None:
                    raise ValueError(f"Failed to read archive member stream: {fname!r}")
                payload_bytes = src_fh.read(MAX_JSON_BYTES + 1)
                if len(payload_bytes) > MAX_JSON_BYTES:
                    raise ValueError(f"Decompressed payload exceeds {MAX_JSON_BYTES} bytes: {fname!r}")

                # Parse & validate JSON schema / task identity BEFORE touching dest_dir
                try:
                    parsed = json.loads(payload_bytes.decode("utf-8"))
                except Exception as exc:
                    raise ValueError(f"Invalid JSON in archive member {fname!r}: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object in {fname!r}, got {type(parsed).__name__}")
                missing = expected_map[fname] - set(parsed.keys())
                if missing:
                    raise ValueError(f"Archive member {fname!r} missing required keys: {sorted(missing)}")

                staged_path = stage_dir / fname
                staged_path.write_bytes(payload_bytes)
                seen.add(fname)

        missing_files = set(expected_map.keys()) - seen
        if missing_files:
            raise ValueError(f"Archive missing expected file(s): {sorted(missing_files)}")

        # Atomic replacement only after every member passed validation
        for fname in sorted(seen):
            target = dest_dir / fname
            os.replace(stage_dir / fname, target)
            written.append(target)

    return written

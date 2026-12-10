#!/usr/bin/env python3
"""One-way sync from simulation repo + DATA to the writing/visualization workspace."""

from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
from datetime import datetime, timezone

REPO_ROOT = pathlib.Path(r"D:\Desktop\code\super-duper-goggles")
DATA_ROOT = pathlib.Path(r"D:\Desktop\DATA\gadget-runs")
WRITING_DATA = pathlib.Path(r"D:\Desktop\学习课件\论文撰写\data")

CURATED_MAP = {
    "macro_benchmarks": [
        REPO_ROOT / "gadget-reduction/pure_local_15_summary.json",
        REPO_ROOT / "gadget-reduction/pure_local_15_summary.csv",
        REPO_ROOT / "gadget-reduction/ablation_summary.json",
        REPO_ROOT / "gadget-reduction/ablation_summary.csv",
        REPO_ROOT / "gadget-reduction/benchmark_summary.json",
        REPO_ROOT / "gadget-reduction/benchmark_summary.csv",
        REPO_ROOT / "gadget-reduction/planB_summary.json",
        REPO_ROOT / "gadget-reduction/planB_summary.csv",
        REPO_ROOT / "gadget-reduction/route2_summary.json",
        REPO_ROOT / "gadget-reduction/route2_summary.csv",
        REPO_ROOT / "reports/showcase-gadget-planA/PRESENTATION-REPORT.md",
    ],
    "macro_benchmarks/core30_p36_direct": [
        DATA_ROOT / "route2_runs/core30_periph36_w/route0_direct/g_emb_direct.coords.tsv",
        DATA_ROOT / "route2_runs/core30_periph36_w/route0_direct/g_emb_direct.json",
        DATA_ROOT / "route2_runs/core30_periph36_w/route0_direct/g_emb_direct.metis",
    ],
    "macro_benchmarks/core30_p36_pure_local": [
        DATA_ROOT / "planB_runs/core30_periph36_w/pure_local/g_emb_pl.coords.tsv",
        DATA_ROOT / "planB_runs/core30_periph36_w/pure_local/g_emb_pl.json",
        DATA_ROOT / "planB_runs/core30_periph36_w/pure_local/g_emb_pl.metis",
        DATA_ROOT / "planB_runs/core30_periph36_w/pure_local/k_pl.metis",
    ],
    "k23_grape": [
        REPO_ROOT / "gadget-reduction/planA_v2_ancilla_grape_summary.json",
        REPO_ROOT / "gadget-reduction/planA_v2_ancilla_grape_summary.csv",
        REPO_ROOT / "gadget-reduction/planA_v2_ablation_summary.json",
        REPO_ROOT / "gadget-reduction/planA_v2_ablation_summary.csv",
        REPO_ROOT / "gadget-reduction/planA_v2_multiweight_transfer.json",
        REPO_ROOT / "gadget-reduction/planA_v2_multiweight_transfer.csv",
        REPO_ROOT / "gadget-reduction/planA_v2_convergence_audit.json",
        REPO_ROOT / "gadget-reduction/planA_v2_grad_check_log.json",
        REPO_ROOT / "reports/showcase-gadget-er20-ancilla-grape/PRESENTATION-REPORT.md",
    ],
    "raw_runs/planA_v2_ancilla_grape": [
        DATA_ROOT / "planA_v2_cyclic/orig_graph.json",
        DATA_ROOT / "planA_v2_cyclic/kernel_graph.json",
        DATA_ROOT / "planA_v2_cyclic/orig_emb.json",
        DATA_ROOT / "planA_v2_cyclic/orig_emb.coords.tsv",
        DATA_ROOT / "planA_v2_cyclic/kernel_emb.json",
        DATA_ROOT / "planA_v2_cyclic/kernel_emb.coords.tsv",
        DATA_ROOT / "planA_v2_cyclic/emb_coords.csv",
        DATA_ROOT / "planA_v2_cyclic/atom_roles.json",
    ],
    "raw_runs/planA_v3_c5": [
        DATA_ROOT / "planA_v3_c5/atom_roles.json",
    ],
    "open_system_mcwf": [
        REPO_ROOT / "gadget-reduction/open_system_mcwf_main_summary.json",
        REPO_ROOT / "gadget-reduction/open_system_mcwf_transfer_summary.json",
        REPO_ROOT / "gadget-reduction/open_system_mcwf_legacy_summary.json",
        REPO_ROOT / "gadget-reduction/open_system_mcwf_roles_pilot_summary.json",
        REPO_ROOT / "gadget-reduction/noise_aware_grape_pilot_summary.json",
        REPO_ROOT / "gadget-reduction/role_grouping_pilot_summary.json",
        REPO_ROOT / "gadget-reduction/role_grad_check_c5.json",
    ],
    "c5_grape": [
        REPO_ROOT / "gadget-reduction/planA_v3_c5_summary.json",
        REPO_ROOT / "gadget-reduction/planA_v3_c5_summary.csv",
        REPO_ROOT / "reports/showcase-gadget-er20-c5-ancilla-grape/PRESENTATION-REPORT.md",
    ],
}

RAW_RUN_DIRS = ["planA_showcase", "planA_v2_ancilla_grape", "planA_v3_c5"]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_commit() -> str:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def git_is_dirty() -> bool:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    return bool(res.stdout.strip())


def main() -> None:
    WRITING_DATA.mkdir(parents=True, exist_ok=True)
    manifest_files: dict[str, str] = {}

    for rel_dir, files in CURATED_MAP.items():
        dst_dir = WRITING_DATA / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in files:
            if not src.exists():
                raise FileNotFoundError(f"Missing curated file: {src}")
            dst = dst_dir / src.name
            shutil.copy2(src, dst)
            manifest_files[f"{rel_dir}/{src.name}"] = sha256_file(dst)

    raw_dst_root = WRITING_DATA / "raw_runs"
    for sub in RAW_RUN_DIRS:
        src_sub = DATA_ROOT / sub
        if not src_sub.exists():
            raise FileNotFoundError(f"Missing DATA run dir: {src_sub}")
        for src in sorted(src_sub.rglob("*")):
            if src.is_file() and src.suffix.lower() != ".png":
                rel = src.relative_to(DATA_ROOT)
                dst = raw_dst_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                manifest_files[f"raw_runs/{rel.as_posix()}"] = sha256_file(dst)

    manifest = {
        "source_repo": str(REPO_ROOT),
        "source_repo_commit": git_head_commit(),
        "source_repo_dirty": git_is_dirty(),
        "source_data_root": str(DATA_ROOT),
        "synced_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(manifest_files),
        "sha256": manifest_files,
    }
    (WRITING_DATA / "SYNC_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Synced {len(manifest_files)} files at commit {manifest['source_repo_commit'][:8]} "
        f"(dirty={manifest['source_repo_dirty']})"
    )


if __name__ == "__main__":
    main()

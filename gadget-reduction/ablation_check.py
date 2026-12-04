#!/usr/bin/env python3
"""
ablation_check.py

Experiment A: Direct reducer ablation using
D:\\Desktop\\code\\全流程测试\\src\\classical\\reduce_and_lift.exe
across 7 gadget instances under 3 flag settings:
  1. preserve_udg_default:      --preserve_udg --gnn_filter=never
  2. preserve_udg_full_sweeps:  --preserve_udg --udg_full_sweeps --gnn_filter=never
  3. unrestricted:              --gnn_filter=never --reduction_config=no_gnn_reductions

Saves results to:
  - d:\\Desktop\\code\\gadget\\udg_reduction_pipeline\\ablation_summary.json
  - d:\\Desktop\\code\\gadget\\udg_reduction_pipeline\\ablation_summary.csv
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSTANCES_DIR = HERE / "instances"
REDUCE_EXE = Path(r"D:\Desktop\code\全流程测试\src\classical\reduce_and_lift.exe")

TARGET_INSTANCES = [
    "diamond__unweighted",
    "diamond__weighted",
    "grid_udg_4x4_r75_rb2__unweighted",
    "nonudg_k33__unweighted",
    "nonudg_petersen__unweighted",
    "nonudg_er_n12__unweighted",
    "nonudg_er_n25__unweighted",
]

SETTINGS: list[tuple[str, list[str]]] = [
    ("preserve_udg_default", ["--preserve_udg", "--gnn_filter=never"]),
    ("preserve_udg_full_sweeps", ["--preserve_udg", "--udg_full_sweeps", "--gnn_filter=never"]),
    ("unrestricted", ["--gnn_filter=never", "--reduction_config=no_gnn_reductions"]),
]


def parse_stdout_stats(stdout: str) -> dict:
    """Extract node/edge/offset/time metrics printed by reduce_and_lift.exe."""
    patterns = {
        "orig_nodes_stdout": r"\|-Nodes:\s*(\d+)",
        "orig_edges_stdout": r"\|-Edges:\s*(\d+)",
        "offset_stdout": r"Offset:\s*(-?\d+)",
        "reduce_time_sec": r"Time:\s*([0-9eE.+\-]+)",
        "kernel_nodes_stdout": r"Kernel nodes:\s*(\d+)",
        "kernel_edges_stdout": r"Kernel edges:\s*(\d+)",
        "final_solution_weight": r"final solution weight is\s*(-?\d+)",
    }
    parsed: dict[str, int | float | None] = {}
    for key, pat in patterns.items():
        m = re.search(pat, stdout)
        if not m:
            parsed[key] = None
        elif key == "reduce_time_sec":
            parsed[key] = float(m.group(1))
        else:
            parsed[key] = int(m.group(1))
    return parsed


def run_one(instance_id: str, setting_name: str, flags: list[str]) -> dict:
    inst_dir = INSTANCES_DIR / instance_id
    metis_path = inst_dir / f"{instance_id}.metis"
    meta_json_path = inst_dir / f"{instance_id}.json"
    if not metis_path.is_file():
        raise FileNotFoundError(f"Missing METIS file: {metis_path}")

    inst_meta = json.loads(meta_json_path.read_text(encoding="utf-8")) if meta_json_path.is_file() else {}

    with tempfile.TemporaryDirectory(prefix=f"ablation_{instance_id}_") as td:
        td_path = Path(td)
        kernel_prefix = td_path / "kernel"
        out_sol = td_path / "lifted.sol"
        cmd = [
            str(REDUCE_EXE),
            str(metis_path),
            *flags,
            "--time_limit=5",
            "--seed=0",
            "--print_reduction_info",
            f"--kernel={kernel_prefix}",
            f"--output={out_sol}",
        ]
        env = dict(os.environ, OMP_NUM_THREADS="2")
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
        )
        wall_sec = time.perf_counter() - t0

        ready_path = td_path / "kernel.ready.json"
        metadata_path = td_path / "kernel.metadata.json"
        ready = json.loads(ready_path.read_text(encoding="utf-8")) if ready_path.is_file() else {}
        kmeta = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        stdout_stats = parse_stdout_stats(proc.stdout)

        n_in = ready.get("original_vertices", stdout_stats.get("orig_nodes_stdout"))
        m_in = stdout_stats.get("orig_edges_stdout")
        n_ker = ready.get("kernel_vertices", stdout_stats.get("kernel_nodes_stdout"))
        m_ker = ready.get("kernel_edges", stdout_stats.get("kernel_edges_stdout"))
        offset = ready.get("offset", stdout_stats.get("offset_stdout"))

        reduction_pct = (
            round(100.0 * (n_in - n_ker) / n_in, 2)
            if isinstance(n_in, int) and n_in > 0 and isinstance(n_ker, int)
            else None
        )

        return {
            "instance": instance_id,
            "setting": setting_name,
            "flags": " ".join(flags),
            "n_orig": inst_meta.get("n_orig"),
            "m_orig": inst_meta.get("m_orig"),
            "n_emb": n_in,
            "m_emb": m_in,
            "kernel_vertices": n_ker,
            "kernel_edges": m_ker,
            "reduction_pct": reduction_pct,
            "offset": offset,
            "expected_emb_opt_weight": inst_meta.get("expected_emb_opt_weight"),
            "final_solution_weight": stdout_stats.get("final_solution_weight"),
            "preserve_udg": ready.get("preserve_udg", "--preserve_udg" in flags),
            "induced_subgraph_verified": kmeta.get("induced_subgraph_verified"),
            "reduce_time_sec": stdout_stats.get("reduce_time_sec"),
            "wall_sec": round(wall_sec, 4),
            "exit_code": proc.returncode,
            "ready_present": ready_path.is_file(),
            "metadata_present": metadata_path.is_file(),
        }


def main() -> None:
    if not REDUCE_EXE.is_file():
        raise FileNotFoundError(f"Missing executable: {REDUCE_EXE}")

    rows: list[dict] = []
    for inst in TARGET_INSTANCES:
        for setting_name, flags in SETTINGS:
            row = run_one(inst, setting_name, flags)
            rows.append(row)
            print(
                f"{row['instance']:34s} | {row['setting']:25s} | "
                f"{row['n_emb']}->{row['kernel_vertices']} "
                f"(edges {row['m_emb']}->{row['kernel_edges']}, "
                f"red={row['reduction_pct']}%, off={row['offset']}, "
                f"t={row['reduce_time_sec']}s)"
            )

    json_path = HERE / "ablation_summary.json"
    csv_path = HERE / "ablation_summary.csv"

    payload = {
        "executable": str(REDUCE_EXE),
        "instances": TARGET_INSTANCES,
        "settings": {name: flags for name, flags in SETTINGS},
        "results": rows,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {json_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()

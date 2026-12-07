#!/usr/bin/env python3
r"""
planA_v3_c5_decode.py

Batch-decodes 4,096 quantum measurement shots from each Ancilla-GRAPE run on
`er18_cyclic_to_c5` (30-atom Weighted C_5 King's-grid gadget, D = 1,192,038)
via UnitDiskMapping.map_config_back, performs exact second-stage double-lift
(canonical 5v C_5 -> 18v 2-connected leaf-free non-UDG via edge-preserving
pure-local reducer), asserts 100% legal independence and exact weight identity
`w_orig == w_k + offset`, and writes `planA_v3_c5_summary.{json,csv}`.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from planA_local_reducer import (  # noqa: E402
    build_adj,
    is_independent_set,
    lift,
    reduce_mwis,
)

JULIA_EXE = r"C:\Users\Administrator\.julia\juliaup\julia-1.12.7+0.x64.w64.mingw32\bin\julia.exe"
UDM_PROJECT = r"D:\desktop\code\UnitDiskMapping"
UDM_DEPOT = r"D:\Desktop\code\ARIS-lab\mwis-reduction\exp\abstract_liu_embedding_20261120\depot;C:\Users\Administrator\.julia"

C5_DATA = Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5")
DECODE_JL = HERE / "planA_udm_shots_decode.jl"
RUN_NAMES = ["grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4"]


def decode_udm_shots(mapping_jls: Path, shots_txt: Path, out_decoded: Path, out_json: Path) -> dict:
    env = os.environ.copy()
    env["JULIA_DEPOT_PATH"] = UDM_DEPOT
    cmd = [
        JULIA_EXE,
        f"--project={UDM_PROJECT}",
        str(DECODE_JL),
        str(mapping_jls),
        str(shots_txt),
        str(out_decoded),
        str(out_json),
    ]
    subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def ensure_udm_decoded(mapping_jls: Path, run_dir: Path) -> dict:
    out_decoded = run_dir / "shots_decoded_kernel.txt"
    out_json = run_dir / "shots_udm_decode.json"
    if (
        out_decoded.exists()
        and out_decoded.stat().st_size > 0
        and out_json.exists()
        and out_json.stat().st_size > 0
    ):
        return json.loads(out_json.read_text(encoding="utf-8"))
    return decode_udm_shots(mapping_jls, run_dir / "shots_emb.txt", out_decoded, out_json)


def lift_and_analyze(run_dir: Path, orig_info: dict, kernel_info: dict, res, orig_adj) -> dict:
    n_orig = orig_info["n"]
    orig_weights = orig_info["weights"]
    opt_orig_w = orig_info["opt_weight"]
    perm = kernel_info["perm_new_to_old"]

    qsim = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    udm = json.loads((run_dir / "shots_udm_decode.json").read_text(encoding="utf-8"))

    decoded_lines = (run_dir / "shots_decoded_kernel.txt").read_text(encoding="utf-8").splitlines()
    n_shots = 0
    n_decoded_legal = 0
    n_lifted_legal = 0
    n_orig_exact_opt = 0
    n_weight_identity = 0
    lifted_weight_hist: Counter[int] = Counter()
    kernel_state_hist: Counter[str] = Counter()
    best_lifted_w = -1
    best_lifted_bits: list[int] | None = None

    for raw_ln in decoded_lines:
        s = raw_ln.strip()
        if not s:
            continue
        toks = [int(x) for x in s.split()]
        in_legal, w_in, _w_emb = toks[0], toks[1], toks[2]
        k_bits_new = toks[3:]
        assert len(k_bits_new) == res.kernel_n
        n_shots += 1
        k_str = "".join(str(b) for b in k_bits_new)
        kernel_state_hist[f"{k_str}(legal={in_legal},w={w_in})"] += 1

        if in_legal == 1:
            n_decoded_legal += 1
            old_kbits = [0] * res.kernel_n
            for new_k, b in enumerate(k_bits_new):
                old_kbits[perm[new_k]] = b
            lifted_bits = lift(res, old_kbits)
            assert is_independent_set(orig_adj, lifted_bits), f"Illegal lifted shot in {run_dir}!"
            n_lifted_legal += 1
            w_lifted = sum(orig_weights[i] * lifted_bits[i] for i in range(n_orig))
            assert w_lifted == w_in + res.offset, f"Weight mismatch: {w_lifted} != {w_in} + {res.offset}"
            n_weight_identity += 1
            lifted_weight_hist[w_lifted] += 1
            if w_lifted == opt_orig_w:
                n_orig_exact_opt += 1
            if w_lifted > best_lifted_w:
                best_lifted_w = w_lifted
                best_lifted_bits = lifted_bits

    assert n_shots == qsim["n_shots"]
    assert n_lifted_legal == n_decoded_legal == n_weight_identity

    top_kernel_outcomes = [
        {"state": st, "count": cnt, "rate": round(cnt / n_shots, 6)}
        for st, cnt in kernel_state_hist.most_common(12)
    ]

    shots_decoded_summary = {
        "n_shots": n_shots,
        "shot_emb_opt_count": udm["n_emb_opt"],
        "shot_emb_opt_rate": round(udm["shot_emb_opt_rate"], 6),
        "shot_decoded_legal_count": n_decoded_legal,
        "shot_decoded_legal_rate": round(n_decoded_legal / n_shots, 6),
        "shot_decoded_opt_count": udm["n_decoded_opt"],
        "shot_decoded_opt_rate": round(udm["shot_decoded_opt_rate"], 6),
        "shot_center_legal_count": udm["n_center_legal"],
        "shot_center_legal_rate": round(udm["shot_center_legal_rate"], 6),
        "shot_center_opt_count": udm["n_center_opt"],
        "shot_center_opt_rate": round(udm["shot_center_opt_rate"], 6),
        "shot_lifted_legal_count": n_lifted_legal,
        "shot_lifted_legal_rate": round(n_lifted_legal / n_shots, 6),
        "shot_orig_exact_opt_count": n_orig_exact_opt,
        "shot_orig_exact_opt_rate": round(n_orig_exact_opt / n_shots, 6),
        "decoded_illegal_count": n_shots - n_decoded_legal,
        "decoded_illegal_rate": round((n_shots - n_decoded_legal) / n_shots, 6),
        "n_weight_identity_match_stage1": udm["n_weight_identity_match"],
        "n_lifted_weight_identity_match": n_weight_identity,
        "lifted_weight_histogram": {str(k): v for k, v in sorted(lifted_weight_hist.items(), reverse=True)},
        "top_kernel_outcomes": top_kernel_outcomes,
        "best_lifted_solution": {
            "weight": best_lifted_w,
            "exact_opt_weight": opt_orig_w,
            "is_exact_optimal": best_lifted_w == opt_orig_w,
            "vertices": [i for i, b in enumerate(best_lifted_bits or []) if b == 1],
            "bits": best_lifted_bits or [],
        },
    }
    (run_dir / "shots_decoded_summary.json").write_text(
        json.dumps(shots_decoded_summary, indent=2) + "\n", encoding="utf-8"
    )
    return {"quantum_summary": qsim, "shots_decoded_summary": shots_decoded_summary}


def main() -> None:
    orig_info = json.loads((C5_DATA / "orig_graph.json").read_text(encoding="utf-8"))
    kernel_info = json.loads((C5_DATA / "kernel_graph.json").read_text(encoding="utf-8"))
    embed_info = json.loads((C5_DATA / "embed_summary.json").read_text(encoding="utf-8"))
    mapping_jls = C5_DATA / "kernel_emb.mapping.jls"

    n_orig = orig_info["n"]
    orig_edges = [tuple(e) for e in orig_info["edges"]]
    orig_weights = orig_info["weights"]
    orig_adj, _ = build_adj(n_orig, orig_edges)
    res = reduce_mwis(n_orig, orig_edges, orig_weights, enable_fold2=False)

    baseline_runs: dict[str, dict] = {}
    runs_out: dict[str, dict] = {}
    csv_rows: list[dict] = []

    for rname in ["baseline_T2", "grouped_T2", "per_ancilla_T2", "baseline_T4", "grouped_T4", "per_ancilla_T4"]:
        rdir = C5_DATA / rname
        print(f"Ensuring decoded C_5 {rname} ...")
        ensure_udm_decoded(mapping_jls, rdir)
        info = lift_and_analyze(rdir, orig_info, kernel_info, res, orig_adj)
        if rname.startswith("baseline_"):
            baseline_runs[rname] = info
        else:
            runs_out[rname] = info
        qs = info["quantum_summary"]
        ds = info["shots_decoded_summary"]
        is_base = rname.startswith("baseline_")
        ref_base_q = baseline_runs["baseline_T2" if qs["T_max_us"] <= 2.5 else "baseline_T4"]["quantum_summary"]
        csv_rows.append({
            "name": rname,
            "mode": qs["mode"],
            "center_control_policy": qs["center_control_policy"],
            "T_max_us": qs["T_max_us"],
            "n_channels": 0 if is_base else qs["n_channels"],
            "baseline_P_emb_opt": round(ref_base_q["fine_grid_P_emb_opt"], 6),
            "baseline_mean_emb_w": round(ref_base_q["fine_grid_mean_emb_w"], 4),
            "fine_P_emb_opt": round(qs["fine_grid_P_emb_opt"], 6),
            "fine_mean_emb_w": round(qs["fine_grid_mean_emb_w"], 4),
            "overlap_fidelity": round(qs["overlap_fidelity_opt_vs_fine"], 8),
            "shot_emb_opt_rate": ds["shot_emb_opt_rate"],
            "shot_decoded_legal_rate": ds["shot_decoded_legal_rate"],
            "shot_orig_exact_opt_rate": ds["shot_orig_exact_opt_rate"],
            "decoded_illegal_rate": ds["decoded_illegal_rate"],
            "max_abs_delta_MHz": qs["max_abs_delta_MHz"],
            "boundary_delta_t0_MHz": qs["boundary_delta_t0_MHz"],
            "boundary_delta_tT_MHz": qs["boundary_delta_tT_MHz"],
            "fg_evals": qs["fg_evals"],
            "stopping_status": qs.get("stop_reason", qs.get("lbfgs_task", "FIXED_ITER_BUDGET")),
            "n_weight_identity_match_stage1": ds["n_weight_identity_match_stage1"],
            "opt_wall_sec": qs["opt_wall_sec"],
        })

    cross_topo = {}
    for t_val in (2, 4):
        p = C5_DATA / f"cross_topo_eval_T{t_val}.json"
        if p.exists():
            cross_topo[f"T{t_val}"] = json.loads(p.read_text(encoding="utf-8"))

    bt2_q = baseline_runs["baseline_T2"]["quantum_summary"]
    bt4_q = baseline_runs["baseline_T4"]["quantum_summary"]
    summary = {
        "instance": orig_info["name"],
        "orig_graph": orig_info,
        "kernel_graph": kernel_info,
        "embed_summary": embed_info,
        "baseline_reference": {
            "integrator": "Strang-Chebyshev fine grid (dt=0.0125 us)",
            "T2_P_emb_opt": bt2_q["fine_grid_P_emb_opt"],
            "T2_mean_emb_w": bt2_q["fine_grid_mean_emb_w"],
            "T2_shots_decoded_summary": baseline_runs["baseline_T2"]["shots_decoded_summary"],
            "T4_P_emb_opt": bt4_q["fine_grid_P_emb_opt"],
            "T4_mean_emb_w": bt4_q["fine_grid_mean_emb_w"],
            "T4_shots_decoded_summary": baseline_runs["baseline_T4"]["shots_decoded_summary"],
        },
        "baseline_runs": baseline_runs,
        "cross_topology_transfer_from_K23": cross_topo,
        "runs": runs_out,
        "comparison_table": csv_rows,
    }
    out_json = HERE / "planA_v3_c5_summary.json"
    out_csv = HERE / "planA_v3_c5_summary.csv"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n=== C_5 Second-Topology Summary ===")
    for r in csv_rows:
        print(
            f"{r['name']:16s} | ch={r['n_channels']:2d} | T={r['T_max_us']:.1f}us | "
            f"base={r['baseline_P_emb_opt']:.4f} -> fine={r['fine_P_emb_opt']:.4f} | "
            f"W={orig_info['opt_weight']} shot={r['shot_orig_exact_opt_rate']:.4f} | legal={r['shot_decoded_legal_rate']:.4f}"
        )


if __name__ == "__main__":
    main()

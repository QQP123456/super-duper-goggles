#!/usr/bin/env python3
r"""
planA_v2_ancilla_grape_decode.py

Batch-decodes 4x4,096 quantum measurement shots from the 4 Ancilla-Only GRAPE runs
(grouped_T2, per_ancilla_T2, grouped_T4, per_ancilla_T4) via UnitDiskMapping.map_config_back,
performs exact second-stage double-lift (reordered 5v K_{2,3} -> 20v er20_cyclic_nonudg),
tracks copy-line defect suppression (k4/k2 traps), includes cross-weight transfer results
on planA_nonudg_16v, and writes consolidated summaries to:
  - D:\Desktop\code\super-duper-goggles\gadget-reduction\planA_v2_ancilla_grape_summary.json
  - D:\Desktop\code\super-duper-goggles\gadget-reduction\planA_v2_ancilla_grape_summary.csv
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

CYCLIC_DATA = Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic")
GRAPE_DATA = Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape")
DECODE_JL = HERE / "planA_udm_shots_decode.jl"

RUN_NAMES = ["grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4"]
ABLATION_NAMES = ["global_T2", "all31_T2", "global_T4", "all31_T4"]

# Known copy-line trapped states on the 31-atom K_{2,3} King's grid (from baseline sweep)
K4_TRAP_BITS = "0010101000110011010100110010110"
K2_TRAP_BITS = "0011010100110011010100110001001"
OPT_EMB_BITS = "0011010100110011010100110010110"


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
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return json.loads(out_json.read_text(encoding="utf-8"))


def lift_and_analyze(
    run_dir: Path,
    orig_info: dict,
    kernel_info: dict,
    res,
    orig_adj,
) -> dict:
    n_orig = orig_info["n"]
    orig_weights = orig_info["weights"]
    opt_orig_w = orig_info["opt_weight"]
    perm = kernel_info["perm_new_to_old"]

    qsim = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    udm = json.loads((run_dir / "shots_udm_decode.json").read_text(encoding="utf-8"))

    # Count raw embedded bitstring trap rates from shots_emb.txt
    emb_lines = (run_dir / "shots_emb.txt").read_text(encoding="utf-8").splitlines()
    emb_strs = [ln.replace(" ", "").strip() for ln in emb_lines if ln.strip()]
    n_emb_shots = len(emb_strs)
    trap_k4_shots = sum(1 for s in emb_strs if s == K4_TRAP_BITS)
    trap_k2_shots = sum(1 for s in emb_strs if s == K2_TRAP_BITS)
    opt_emb_shots_exact = sum(1 for s in emb_strs if s == OPT_EMB_BITS)

    # Second-stage lift on decoded kernel shots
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
        in_legal, w_in, w_emb = toks[0], toks[1], toks[2]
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
            assert w_lifted == w_in + res.offset, f"Weight identity mismatch: {w_lifted} != {w_in} + {res.offset}"
            n_weight_identity += 1
            lifted_weight_hist[w_lifted] += 1
            if w_lifted == opt_orig_w:
                n_orig_exact_opt += 1
            if w_lifted > best_lifted_w:
                best_lifted_w = w_lifted
                best_lifted_bits = lifted_bits

    assert n_shots == qsim["n_shots"] == n_emb_shots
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
        "copy_line_defect_count": n_shots - n_decoded_legal,
        "copy_line_defect_rate": round((n_shots - n_decoded_legal) / n_shots, 6),
        "trap_k4_shot_count": trap_k4_shots,
        "trap_k4_shot_rate": round(trap_k4_shots / n_shots, 6),
        "trap_k2_shot_count": trap_k2_shots,
        "trap_k2_shot_rate": round(trap_k2_shots / n_shots, 6),
        "opt_emb_shot_check": opt_emb_shots_exact,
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
    return {
        "quantum_summary": qsim,
        "shots_decoded_summary": shots_decoded_summary,
    }


def main() -> None:
    include_abl = "--include-ablations" in sys.argv
    run_list = RUN_NAMES + (ABLATION_NAMES if include_abl else [])
    orig_info = json.loads((CYCLIC_DATA / "orig_graph.json").read_text(encoding="utf-8"))
    kernel_info = json.loads((CYCLIC_DATA / "kernel_graph.json").read_text(encoding="utf-8"))
    mapping_jls = CYCLIC_DATA / "kernel_emb.mapping.jls"

    n_orig = orig_info["n"]
    orig_edges = [tuple(e) for e in orig_info["edges"]]
    orig_weights = orig_info["weights"]
    orig_adj, _ = build_adj(n_orig, orig_edges)
    res = reduce_mwis(n_orig, orig_edges, orig_weights)

    # Baseline reference from planA_v2_cyclic
    base_qsim = json.loads((CYCLIC_DATA / "quantum_sim_summary.json").read_text(encoding="utf-8"))
    base_dl = json.loads((CYCLIC_DATA / "shots_decoded_summary.json").read_text(encoding="utf-8"))
    base_sweep = {float(r["T_max_us"]): r for r in base_qsim["sweep"]}

    runs_out: dict[str, dict] = {}
    csv_rows: list[dict] = []

    # Add baseline T=2.0 and T=4.0 rows first
    for t_val in (2.0, 4.0):
        sw = base_sweep[t_val]
        k4_p = next((x["prob"] for x in sw["top5"] if x["bitstring"] == K4_TRAP_BITS), 0.0)
        k2_p = next((x["prob"] for x in sw["top5"] if x["bitstring"] == K2_TRAP_BITS), 0.0)
        row = {
            "name": f"baseline_T{int(t_val)}",
            "mode": "baseline_linear",
            "T_max_us": t_val,
            "n_channels": 0,
            "fine_P_emb_opt": round(sw["P_emb_opt"], 6),
            "fine_mean_emb_w": round(sw["mean_emb_weight"], 4),
            "overlap_fidelity": None,
            "shot_emb_opt_rate": round(base_dl["shot_emb_opt_rate"], 6) if t_val == 4.0 else None,
            "shot_decoded_legal_rate": round(base_dl["shot_decoded_legal_rate"], 6) if t_val == 4.0 else None,
            "shot_orig_exact_opt_rate": round(base_dl["shot_orig_exact_opt_rate"], 6) if t_val == 4.0 else None,
            "copy_line_defect_rate": round(1.0 - base_dl["shot_decoded_legal_rate"], 6) if t_val == 4.0 else None,
            "trap_k4_prob_exact": k4_p,
            "trap_k2_prob_exact": k2_p,
            "max_abs_delta_MHz": 0.0,
            "fg_evals": 0,
            "opt_wall_sec": sw["wall_sec"],
        }
        csv_rows.append(row)

    for rname in run_list:
        rdir = GRAPE_DATA / rname
        print(f"Decoding {rname} ...")
        decode_udm_shots(
            mapping_jls,
            rdir / "shots_emb.txt",
            rdir / "shots_decoded_kernel.txt",
            rdir / "shots_udm_decode.json",
        )
        info = lift_and_analyze(rdir, orig_info, kernel_info, res, orig_adj)
        runs_out[rname] = info
        qs = info["quantum_summary"]
        ds = info["shots_decoded_summary"]
        csv_rows.append({
            "name": rname,
            "mode": qs["mode"],
            "T_max_us": qs["T_max_us"],
            "n_channels": qs["n_channels"],
            "fine_P_emb_opt": round(qs["fine_grid_P_emb_opt"], 6),
            "fine_mean_emb_w": round(qs["fine_grid_mean_emb_w"], 4),
            "overlap_fidelity": round(qs["overlap_fidelity_opt_vs_fine"], 8),
            "shot_emb_opt_rate": ds["shot_emb_opt_rate"],
            "shot_decoded_legal_rate": ds["shot_decoded_legal_rate"],
            "shot_orig_exact_opt_rate": ds["shot_orig_exact_opt_rate"],
            "copy_line_defect_rate": ds["copy_line_defect_rate"],
            "trap_k4_prob_exact": round(ds["trap_k4_shot_rate"], 6),
            "trap_k2_prob_exact": round(ds["trap_k2_shot_rate"], 6),
            "max_abs_delta_MHz": qs["max_abs_delta_MHz"],
            "fg_evals": qs["fg_evals"],
            "opt_wall_sec": qs["opt_wall_sec"],
        })

    # Load cross-weight generalization results if present
    cross_weight = {}
    for t_val in (2, 4):
        p = GRAPE_DATA / f"cross_weight_eval_T{t_val}.json"
        if p.exists():
            cross_weight[f"T{t_val}"] = json.loads(p.read_text(encoding="utf-8"))

    summary = {
        "instance": "er20_cyclic_nonudg",
        "red_lines": {
            "center_atoms_locked": [1, 0, 29, 19, 7],
            "boundary_zero_window": "sin^2(pi * t / T_max)",
            "objective": "answer_blind_negative_mean_emb_weight_plus_smooth",
        },
        "baseline_reference": {
            "T2_P_emb_opt": base_sweep[2.0]["P_emb_opt"],
            "T2_mean_emb_w": base_sweep[2.0]["mean_emb_weight"],
            "T4_P_emb_opt": base_sweep[4.0]["P_emb_opt"],
            "T4_mean_emb_w": base_sweep[4.0]["mean_emb_weight"],
            "T4_shots_decoded_summary": base_dl,
        },
        "runs": runs_out,
        "comparison_table": csv_rows,
        "cross_weight_generalization_planA_16v": cross_weight,
    }

    out_stem = "planA_v2_ablation_summary" if include_abl else "planA_v2_ancilla_grape_summary"
    out_json = HERE / f"{out_stem}.json"
    out_csv = HERE / f"{out_stem}.csv"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    fieldnames = list(csv_rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n=== 4-Way Ancilla-GRAPE + Baseline Comparison ===")
    for r in csv_rows:
        print(
            f"{r['name']:18s} | ch={r['n_channels']:2d} | T={r['T_max_us']:.1f}us | "
            f"P_opt={r['fine_P_emb_opt']:.4f} | <W>={r['fine_mean_emb_w']:.2f} | "
            f"W=45 shot={str(r['shot_orig_exact_opt_rate']):>8s} | "
            f"legal={str(r['shot_decoded_legal_rate']):>8s}"
        )


if __name__ == "__main__":
    main()

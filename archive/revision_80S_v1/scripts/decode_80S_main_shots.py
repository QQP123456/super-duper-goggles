#!/usr/bin/env python3
"""
scripts/revision_80S/decode_80S_main_shots.py

Pure-Python exact 2-stage decoding of all 26 x 4,096 open-system MCWF shots
from the 87Rb 80S_{1/2} (a=6.50 um, Delta_end=20 MHz, N_cond=256) main sweep.
Computes Table II metrics (survival S, P_emb_opt_joint, P_emb_opt_post,
original-graph W* joint/post hit rates with combined SE, and ancilla-defect-only
consistency audit) and writes results/revision_80S/p0_1_table2_80S_decoded.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gadget-reduction"))
from planA_local_reducer import build_adj, is_independent_set, lift, reduce_mwis  # noqa: E402

MCWF_DIR = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_safe\mcwf_main")
OUT_JSON = REPO_ROOT / "results" / "revision_80S" / "p0_1_table2_80S_decoded.json"


def load_emb_weights(data_dir: Path) -> list[int]:
    lines = (data_dir / "kernel_emb.coords.tsv").read_text(encoding="utf-8").splitlines()
    weights = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        toks = ln.split()
        weights.append(int(round(float(toks[3]))))
    return weights


def decode_topology(
    topo: str,
    runs: list[str],
    data_dir: Path,
    enable_fold2: bool,
) -> list[dict]:
    orig_info = json.loads((data_dir / "orig_graph.json").read_text(encoding="utf-8"))
    kern_info = json.loads((data_dir / "kernel_graph.json").read_text(encoding="utf-8"))
    emb_info = json.loads((data_dir / "kernel_emb.json").read_text(encoding="utf-8"))
    centers: list[int] = [int(c) for c in emb_info["center_atoms"]]
    emb_weights = load_emb_weights(data_dir)

    kern_adj, _ = build_adj(kern_info["n"], [tuple(e) for e in kern_info["edges"]])
    orig_adj, _ = build_adj(orig_info["n"], [tuple(e) for e in orig_info["edges"]])
    res = reduce_mwis(
        orig_info["n"],
        [tuple(e) for e in orig_info["edges"]],
        orig_info["weights"],
        enable_fold2=enable_fold2,
    )
    perm = kern_info["perm_new_to_old"]
    orig_weights = orig_info["weights"]
    opt_orig_w = int(orig_info["opt_weight"])

    rows = []
    for rname in runs:
        mdata = json.loads((MCWF_DIR / f"{topo}_{rname}_full_mcwf.json").read_text(encoding="utf-8"))
        sdata = json.loads((MCWF_DIR / f"{topo}_{rname}_full_mcwf_shots.json").read_text(encoding="utf-8"))
        pdir = MCWF_DIR.parent / f"pulses_{topo}" / rname
        pdata = json.loads((pdir / "run_summary.json").read_text(encoding="utf-8"))

        opt_emb_w = int(mdata["opt_emb_w"])
        n_total = int(sdata["n_shots_total"])
        bitstrings: list[str] = sdata["bitstrings_survived"]
        n_surv = len(bitstrings)

        # Canonical center patterns from exact embedded ground states
        opt_center_patterns: set[tuple[int, ...]] = set()
        for bs in bitstrings:
            w_emb = sum(emb_weights[i] for i, ch in enumerate(bs) if ch == "1")
            if w_emb == opt_emb_w:
                opt_center_patterns.add(tuple(int(bs[c]) for c in centers))

        n_legal = 0
        n_orig_opt = 0
        n_exact_emb_opt = 0
        n_subopt_same_centers = 0
        n_subopt_diff_centers = 0

        for bs in bitstrings:
            k_bits_new = [int(bs[c]) for c in centers]
            if not is_independent_set(kern_adj, k_bits_new):
                continue
            n_legal += 1
            k_bits_old = [k_bits_new[perm.index(old_i)] for old_i in range(res.kernel_n)]
            orig_bits = lift(res, k_bits_old)
            assert is_independent_set(orig_adj, orig_bits)
            w_orig = sum(orig_weights[v] for v, b in enumerate(orig_bits) if b)
            if w_orig == opt_orig_w:
                n_orig_opt += 1
                w_emb = sum(emb_weights[i] for i, ch in enumerate(bs) if ch == "1")
                if w_emb == opt_emb_w:
                    n_exact_emb_opt += 1
                else:
                    cpat = tuple(k_bits_new)
                    if not opt_center_patterns or cpat in opt_center_patterns:
                        n_subopt_same_centers += 1
                    else:
                        n_subopt_diff_centers += 1

        p_wstar_j = n_orig_opt / n_total
        p_wstar_post = (n_orig_opt / n_surv) if n_surv > 0 else 0.0
        se_wstar_shot = math.sqrt(p_wstar_j * (1.0 - p_wstar_j) / n_total)
        se_mcwf_j = float(mdata["se_P_emb_opt_joint"])
        se_wstar_comb = math.sqrt(se_mcwf_j * se_mcwf_j + se_wstar_shot * se_wstar_shot)
        n_extra = n_orig_opt - n_exact_emb_opt
        frac_anc_only = (n_subopt_same_centers / n_extra) if n_extra > 0 else 1.0

        rows.append({
            "topology": topo,
            "run_name": rname,
            "mode": str(pdata["mode"]),
            "n_channels": int(pdata["n_channels"]),
            "T_max_us": float(mdata["T_max_us"]),
            "fine_grid_P_emb_opt": float(pdata["fine_grid_P_emb_opt"]),
            "max_abs_delta_MHz": float(pdata["max_abs_delta_MHz"]),
            "n_cond_traj": int(mdata["n_cond_traj"]),
            "survival": float(mdata["survival"]),
            "se_survival": float(mdata["se_survival"]),
            "P_emb_opt_joint": float(mdata["P_emb_opt_joint"]),
            "se_P_emb_opt_joint": se_mcwf_j,
            "P_emb_opt_post": float(mdata["P_emb_opt_post"]),
            "se_P_emb_opt_post": float(mdata["se_P_emb_opt_post"]),
            "n_shots_total": n_total,
            "n_shots_survived": n_surv,
            "n_legal_kernel": n_legal,
            "legal_rate_of_survived": n_legal / max(1, n_surv),
            "P_Wstar_joint": p_wstar_j,
            "se_Wstar_shot": se_wstar_shot,
            "se_Wstar_combined": se_wstar_comb,
            "P_Wstar_post": p_wstar_post,
            "n_orig_opt": n_orig_opt,
            "n_exact_emb_opt": n_exact_emb_opt,
            "n_extra_subopt_Wstar": n_extra,
            "n_subopt_same_centers": n_subopt_same_centers,
            "n_subopt_diff_centers": n_subopt_diff_centers,
            "frac_extra_ancilla_only": frac_anc_only,
        })
    return rows


def main() -> None:
    k23_runs = [
        "baseline_T2", "global_d_T2", "grouped_T2", "parity_role_T2", "gadget_role_T2", "per_ancilla_T2", "all31_T2",
        "baseline_T4", "global_d_T4", "grouped_T4", "parity_role_T4", "gadget_role_T4", "per_ancilla_T4", "all31_T4",
    ]
    c5_runs = [
        "baseline_T2", "global_d_T2", "grouped_T2", "parity_role_T2", "gadget_role_T2", "per_ancilla_T2",
        "baseline_T4", "global_d_T4", "grouped_T4", "parity_role_T4", "gadget_role_T4", "per_ancilla_T4",
    ]
    rows = []
    rows.extend(decode_topology("k23", k23_runs, Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"), enable_fold2=True))
    rows.extend(decode_topology("c5", c5_runs, Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"), enable_fold2=False))

    tot_extra = sum(r["n_extra_subopt_Wstar"] for r in rows)
    tot_same = sum(r["n_subopt_same_centers"] for r in rows)
    tot_diff = sum(r["n_subopt_diff_centers"] for r in rows)

    payload = {
        "regime": "87Rb_80S1_2_a6.50um_d20MHz",
        "n_rows": len(rows),
        "total_extra_subopt_Wstar": tot_extra,
        "total_subopt_same_centers": tot_same,
        "total_subopt_diff_centers": tot_diff,
        "rows": rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Decoded {len(rows)} x 4096 shots -> {OUT_JSON}")
    print(f"Extra subopt W* consistency check: {tot_same}/{tot_extra} ({100.0*tot_same/max(1,tot_extra):.2f}%) ancilla-only defects (diff_centers={tot_diff})")
    print(f"\n{'Topo':<4} {'Run':<16} {'Ch':>2} {'S (%)':>11} {'P_joint (%)':>13} {'W*_joint (%)':>14} {'Legal|S':>8}")
    for r in rows:
        print(f"{r['topology']:<4} {r['run_name']:<16} {r['n_channels']:>2} "
              f"{100*r['survival']:5.2f}+-{100*r['se_survival']:4.2f} "
              f"{100*r['P_emb_opt_joint']:6.2f}+-{100*r['se_P_emb_opt_joint']:4.2f} "
              f"{100*r['P_Wstar_joint']:6.2f}+-{100*r['se_Wstar_combined']:4.2f} "
              f"{100*r['legal_rate_of_survived']:7.2f}%")


if __name__ == "__main__":
    main()

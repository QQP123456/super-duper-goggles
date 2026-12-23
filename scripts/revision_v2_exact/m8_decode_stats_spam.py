#!/usr/bin/env python3
"""
scripts/revision_v2_exact/m8_decode_stats_spam.py

Post-processes all Stage 1 (v2_exact) 26 x 4,096 open-system MCWF shots and
per-trajectory paired arrays:
  1) Exact 2-stage decoding -> original-graph W* joint/post hit rates & legal rates
  2) Exact CRN paired significance tests (paired t-test & Wilcoxon signed-rank p-values)
     and exact error-propagated differences for all scheme comparisons and T2 vs T4
  3) SPAM (state prep & measurement) per-atom bit-flip error sensitivity
     (p_spam in {0.5%, 1.0%, 2.0%}, 20 MC trials each) on 2-stage decoded W* hit rate!
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from scipy import stats
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gadget-reduction"))
from planA_local_reducer import build_adj, is_independent_set, lift, reduce_mwis  # noqa: E402

DATA_V2 = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact")
MCWF_DIR = DATA_V2 / "mcwf_main"
OUT_JSON = REPO_ROOT / "results" / "revision_v2_exact" / "m1_table12_decoded_and_paired_stats.json"


def paired_test(a_list: list[float], b_list: list[float], label: str) -> dict:
    a = np.asarray(a_list, dtype=float)
    b = np.asarray(b_list, dtype=float)
    d = a - b
    mean_d = float(np.mean(d))
    se_d = float(np.std(d, ddof=1) / math.sqrt(len(d)))
    t_stat, p_t = stats.ttest_rel(a, b)
    # Wilcoxon signed-rank (handle all-zero edge case)
    if np.all(np.abs(d) < 1e-12):
        w_stat, p_w = 0.0, 1.0
    else:
        w_res = stats.wilcoxon(d, zero_method="wilcox")
        w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
    return {
        "comparison": label,
        "n_pairs": len(d),
        "diff_pp": 100.0 * mean_d,
        "se_diff_pp": 100.0 * se_d,
        "t_stat": float(t_stat),
        "p_paired_t": float(p_t),
        "wilcoxon_stat": w_stat,
        "p_wilcoxon": p_w,
    }


def decode_topology(topo: str, runs: list[str], data_dir: Path, enable_fold2: bool) -> tuple[list[dict], dict[str, dict]]:
    orig_info = json.loads((data_dir / "orig_graph.json").read_text(encoding="utf-8"))
    kern_info = json.loads((data_dir / "kernel_graph.json").read_text(encoding="utf-8"))
    emb_info = json.loads((data_dir / "kernel_emb.json").read_text(encoding="utf-8"))
    centers: list[int] = [int(c) for c in emb_info["center_atoms"]]
    kern_adj, _ = build_adj(kern_info["n"], [tuple(e) for e in kern_info["edges"]])
    orig_adj, _ = build_adj(orig_info["n"], [tuple(e) for e in orig_info["edges"]])
    res = reduce_mwis(
        orig_info["n"], [tuple(e) for e in orig_info["edges"]], orig_info["weights"], enable_fold2=enable_fold2
    )
    perm = kern_info["perm_new_to_old"]
    orig_weights = orig_info["weights"]
    opt_orig_w = int(orig_info["opt_weight"])

    rows = []
    trajs_by_run: dict[str, dict] = {}
    spam_results = {}

    for rname in runs:
        csv_path = DATA_V2 / f"pulses_{topo}" / rname / "best_atom_detuning_MHz.csv"
        mpath = MCWF_DIR / f"{topo}_{rname}_full_mcwf.json"
        spath = MCWF_DIR / f"{topo}_{rname}_full_mcwf_shots.json"
        ppath = DATA_V2 / f"pulses_{topo}" / rname / "run_summary.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        sdata = json.loads(spath.read_text(encoding="utf-8"))
        pdata = json.loads(ppath.read_text(encoding="utf-8"))

        # Strict SHA-256 pulse/parameter provenance verification across pulse CSV, summary, MCWF, and shots
        actual_csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        for label, obj in (("run_summary", pdata), ("full_mcwf", mdata), ("full_mcwf_shots", sdata)):
            stored_sha = obj.get("pulse_csv_sha256")
            if not stored_sha:
                raise ValueError(
                    f"[{topo}/{rname}] Missing pulse_csv_sha256 in {label}; run audit_and_stamp_v2_fingerprints.py or recompute."
                )
            if stored_sha != actual_csv_sha:
                raise ValueError(
                    f"[{topo}/{rname}] SHA-256 mismatch in {label}: stored={stored_sha[:12]} != csv={actual_csv_sha[:12]}"
                )
        if pdata.get("problem_sha256") and mdata.get("problem_sha256") and pdata["problem_sha256"] != mdata["problem_sha256"]:
            raise ValueError(f"[{topo}/{rname}] problem_sha256 mismatch between run_summary and full_mcwf")
        if pdata.get("mode") != mdata.get("mode"):
            raise ValueError(f"[{topo}/{rname}] mode mismatch: {pdata.get('mode')} vs {mdata.get('mode')}")
        if abs(float(pdata["T_max_us"]) - float(mdata["T_max_us"])) > 1e-6:
            raise ValueError(f"[{topo}/{rname}] T_max_us mismatch: {pdata['T_max_us']} vs {mdata['T_max_us']}")

        n_total = int(sdata["n_shots_total"])
        bitstrings: list[str] = sdata["bitstrings_survived"]
        n_surv = len(bitstrings)

        n_legal = 0
        n_orig_opt = 0
        for bs in bitstrings:
            k_bits_new = [int(bs[c]) for c in centers]
            if not is_independent_set(kern_adj, k_bits_new):
                continue
            n_legal += 1
            k_bits_old = [k_bits_new[perm.index(old_i)] for old_i in range(res.kernel_n)]
            orig_bits = lift(res, k_bits_old)
            w_orig = sum(orig_weights[v] for v, b in enumerate(orig_bits) if b)
            if w_orig == opt_orig_w:
                n_orig_opt += 1

        p_wstar_j = n_orig_opt / n_total
        p_wstar_post = (n_orig_opt / n_surv) if n_surv > 0 else 0.0
        se_wstar_shot = math.sqrt(p_wstar_j * (1.0 - p_wstar_j) / n_total)
        se_mcwf_j = float(mdata["se_P_emb_opt_joint"])
        se_wstar_comb = math.sqrt(se_mcwf_j * se_mcwf_j + se_wstar_shot * se_wstar_shot)

        trajs_by_run[rname] = {
            "traj_pj": mdata["traj_P_joint_strat"],
            "traj_surv": mdata["traj_surv_strat"],
        }

        # SPAM readout bit-flip test on gadget_role_T2 (Referee #8)
        if rname == "gadget_role_T2":
            rng = random.Random(20269888 if topo == "k23" else 20269889)
            spam_list = []
            for p_spam in [0.005, 0.01, 0.02]:
                w_rates = []
                leg_rates = []
                for _ in range(20):
                    nl = 0; no = 0
                    for bs in bitstrings:
                        k_bits_new = [
                            (1 - int(bs[c])) if rng.random() < p_spam else int(bs[c])
                            for c in centers
                        ]
                        if not is_independent_set(kern_adj, k_bits_new):
                            continue
                        nl += 1
                        k_bits_old = [k_bits_new[perm.index(old_i)] for old_i in range(res.kernel_n)]
                        orig_bits = lift(res, k_bits_old)
                        if sum(orig_weights[v] for v, b in enumerate(orig_bits) if b) == opt_orig_w:
                            no += 1
                    w_rates.append(no / n_total)
                    leg_rates.append(nl / max(1, n_surv))
                spam_list.append({
                    "p_spam_per_atom": p_spam,
                    "ref_P_Wstar_joint": p_wstar_j,
                    "P_Wstar_joint_mean": float(np.mean(w_rates)),
                    "P_Wstar_joint_std": float(np.std(w_rates, ddof=1)),
                    "retention_pct": 100.0 * float(np.mean(w_rates)) / max(p_wstar_j, 1e-12),
                    "legal_rate_mean": float(np.mean(leg_rates)),
                })
            spam_results[f"{topo}_{rname}"] = spam_list

        rows.append({
            "topology": topo,
            "run_name": rname,
            "mode": str(pdata["mode"]),
            "pulse_csv_sha256": actual_csv_sha,
            "problem_sha256": str(pdata.get("problem_sha256", "")),
            "n_channels": int(pdata["n_channels"]),
            "T_max_us": float(mdata["T_max_us"]),
            "fine_grid_P_emb_opt": float(pdata["fine_grid_P_emb_opt"]),
            "max_abs_delta_MHz": float(pdata["max_abs_delta_MHz"]),
            "n_starts_used": int(pdata.get("n_starts_used", 1)),
            "n_cond_traj": int(mdata["n_cond_traj"]),
            "survival": float(mdata["survival"]),
            "se_survival": float(mdata["se_survival"]),
            "P_emb_opt_joint": float(mdata["P_emb_opt_joint"]),
            "se_P_emb_opt_joint": se_mcwf_j,
            "P_emb_opt_post": float(mdata["P_emb_opt_post"]),
            "se_P_emb_opt_post": float(mdata["se_P_emb_opt_post"]),
            "legal_rate_of_survived": n_legal / max(1, n_surv),
            "P_Wstar_joint": p_wstar_j,
            "se_Wstar_combined": se_wstar_comb,
            "P_Wstar_post": p_wstar_post,
        })
    return rows, {"trajs": trajs_by_run, "spam": spam_results}


def main() -> None:
    k23_runs = [
        "baseline_T2", "global_d_T2", "grouped_T2", "parity_role_T2", "gadget_role_T2", "per_ancilla_T2", "all31_T2",
        "baseline_T4", "global_d_T4", "grouped_T4", "parity_role_T4", "gadget_role_T4", "per_ancilla_T4", "all31_T4",
    ]
    c5_runs = [
        "baseline_T2", "global_d_T2", "grouped_T2", "parity_role_T2", "gadget_role_T2", "per_ancilla_T2",
        "baseline_T4", "global_d_T4", "grouped_T4", "parity_role_T4", "gadget_role_T4", "per_ancilla_T4",
    ]
    rows_k, aux_k = decode_topology("k23", k23_runs, Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"), enable_fold2=True)
    rows_c, aux_c = decode_topology("c5", c5_runs, Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"), enable_fold2=False)

    # CRN paired significance tests (same-T comparisons share exact CRN seed!)
    tk = aux_k["trajs"]; tc = aux_c["trajs"]
    paired_tests = [
        paired_test(tk["gadget_role_T2"]["traj_pj"], tk["baseline_T2"]["traj_pj"], "K23 T2: gadget_role vs baseline"),
        paired_test(tk["gadget_role_T2"]["traj_pj"], tk["global_d_T2"]["traj_pj"], "K23 T2: gadget_role vs global_d"),
        paired_test(tk["gadget_role_T2"]["traj_pj"], tk["grouped_T2"]["traj_pj"], "K23 T2: gadget_role vs grouped"),
        paired_test(tk["gadget_role_T2"]["traj_pj"], tk["parity_role_T2"]["traj_pj"], "K23 T2: gadget_role vs parity_role"),
        paired_test(tk["per_ancilla_T2"]["traj_pj"], tk["gadget_role_T2"]["traj_pj"], "K23 T2: per_ancilla vs gadget_role"),
        paired_test(tc["gadget_role_T2"]["traj_pj"], tc["baseline_T2"]["traj_pj"], "C5 T2: gadget_role vs baseline"),
        paired_test(tc["gadget_role_T2"]["traj_pj"], tc["global_d_T2"]["traj_pj"], "C5 T2: gadget_role vs global_d"),
        paired_test(tc["gadget_role_T2"]["traj_pj"], tc["grouped_T2"]["traj_pj"], "C5 T2: gadget_role vs grouped"),
        paired_test(tc["gadget_role_T2"]["traj_pj"], tc["parity_role_T2"]["traj_pj"], "C5 T2: gadget_role vs parity_role"),
        paired_test(tc["per_ancilla_T2"]["traj_pj"], tc["gadget_role_T2"]["traj_pj"], "C5 T2: per_ancilla vs gadget_role"),
    ]
    # Unpaired (Welch) T2 vs T4 comparisons with exact error propagation (independent CRN seeds for T2 vs T4)
    row_map = {(r["topology"], r["run_name"]): r for r in rows_k + rows_c}
    t2_vs_t4 = []
    for topo, mode in [("k23", "parity_role"), ("k23", "gadget_role"), ("k23", "per_ancilla"), ("c5", "gadget_role"), ("c5", "per_ancilla")]:
        r2 = row_map[(topo, f"{mode}_T2")]; r4 = row_map[(topo, f"{mode}_T4")]
        diff = r2["P_emb_opt_joint"] - r4["P_emb_opt_joint"]
        se = math.sqrt(r2["se_P_emb_opt_joint"]**2 + r4["se_P_emb_opt_joint"]**2)
        z = diff / max(se, 1e-12)
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        t2_vs_t4.append({
            "label": f"{topo} {mode}: T2 - T4",
            "diff_pp": 100.0 * diff, "se_diff_pp": 100.0 * se, "z_score": z, "p_two_sided": p_val,
        })

    payload = {
        "regime": "87Rb_80S1_2_a5.60um_d16MHz_IsingCentered_c0.50",
        "rows": rows_k + rows_c,
        "crn_paired_tests": paired_tests,
        "t2_vs_t4_propagated": t2_vs_t4,
        "spam_sensitivity": {**aux_k["spam"], **aux_c["spam"]},
    }
    tmp_out = OUT_JSON.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_out, OUT_JSON)
    print(f"Wrote {OUT_JSON} (all {len(rows_k) + len(rows_c)} runs SHA-256 verified)")
    for pt in paired_tests:
        print(f"  [CRN PAIRED] {pt['comparison']:<38} | diff={pt['diff_pp']:+6.2f} +- {pt['se_diff_pp']:.2f} pp | p_t={pt['p_paired_t']:.2e} | p_W={pt['p_wilcoxon']:.2e}")
    for tv in t2_vs_t4:
        print(f"  [T2 vs T4]   {tv['label']:<38} | diff={tv['diff_pp']:+6.2f} +- {tv['se_diff_pp']:.2f} pp | z={tv['z_score']:+.2f} | p={tv['p_two_sided']:.2e}")


if __name__ == "__main__":
    main()

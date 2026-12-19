#!/usr/bin/env python3
"""
scripts/revision_v2_exact/apply_k23_gadget_T2_update.py

Two-step helper to cleanly promote the converged 150-iter K23 9ch gadget_role_T2
pulse (m1b: smooth_rand2_lam001, closed 95.66% / open 76.00% +- 1.28%, max|d|=6.326 MHz)
into the official v2_exact dataset while archiving the old 40-iter files:
  --promote           Archives old 40-iter pulse/MCWF, promotes m1b pulse + MCWF + shots.
  --patch-and-rebuild Applies Julia downstream patches to m2/m6/m7 JSONs, removes temp
                      patch files, and runs m8_decode_stats_spam.py + build_summary_v2_exact.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "revision_v2_exact"
DATA_V2 = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact")


def promote() -> None:
    m1b_path = RES_DIR / "m1b_k23_gadget_T2_deep_opt.json"
    m1b = json.loads(m1b_path.read_text(encoding="utf-8"))
    best_label = m1b["best_std_label"]
    best_trial = next(t for t in m1b["trials"] if t["label"] == best_label)

    pulse_dir = DATA_V2 / "pulses_k23" / "gadget_role_T2"
    deep_dir = DATA_V2 / "pulses_k23" / "gadget_role_T2_deep"
    arch_pulse_dir = DATA_V2 / "pulses_k23" / "gadget_role_T2_40iter_archive"
    mcwf_dir = DATA_V2 / "mcwf_main"
    arch_mcwf_dir = mcwf_dir / "archive_40iter"

    # 1. Safely archive old 40-iter pulse & MCWF files (only once)
    if not arch_pulse_dir.exists():
        shutil.copytree(pulse_dir, arch_pulse_dir)
        print(f"[ARCHIVE] Copied old 40-iter pulse dir -> {arch_pulse_dir}")
    arch_mcwf_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("k23_gadget_role_T2_full_mcwf.json", "k23_gadget_role_T2_full_mcwf_shots.json"):
        src = mcwf_dir / fname
        dst = arch_mcwf_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[ARCHIVE] Copied old 40-iter {fname} -> {dst}")

    # 2. Promote best_std CSV & update run_summary.json
    shutil.copy2(deep_dir / "best_atom_detuning_MHz.csv", pulse_dir / "best_atom_detuning_MHz.csv")
    old_sum = json.loads((arch_pulse_dir / "run_summary.json").read_text(encoding="utf-8"))
    new_sum = dict(old_sum)
    new_sum.update({
        "max_iters": int(best_trial["max_iters"]),
        "fg_evals": int(best_trial["fg_evals"]),
        "n_starts_used": len([t for t in m1b["trials"] if abs(t["lambda_smooth"] - best_trial["lambda_smooth"]) < 1e-9]),
        "best_start_label": best_label,
        "opt_wall_sec": float(best_trial["wall_sec"]),
        "stop_reason": str(best_trial["stop_reason"]),
        "max_abs_delta_MHz": float(best_trial["max_abs_delta_MHz"]),
        "fine_grid_P_emb_opt": float(best_trial["fine_P_emb_opt"]),
        "fine_grid_mean_emb_w": float(best_trial["fine_mean_emb_w"]),
    })
    (pulse_dir / "run_summary.json").write_text(json.dumps(new_sum, indent=2), encoding="utf-8")

    # 3. Promote MCWF JSON & 4,096 shots JSON
    mcwf = dict(m1b["best_std_mcwf"])
    mcwf.update({
        "topology": "k23",
        "run_name": "gadget_role_T2",
        "mode": "gadget_role",
        "regime": m1b["regime"],
        "opt_emb_w": 131,
    })
    (mcwf_dir / "k23_gadget_role_T2_full_mcwf.json").write_text(json.dumps(mcwf), encoding="utf-8")
    shutil.copy2(
        deep_dir / "k23_gadget_role_T2_deep_shots.json",
        mcwf_dir / "k23_gadget_role_T2_full_mcwf_shots.json",
    )
    print(
        f"[PROMOTED] K23 gadget_role_T2 ({best_label}): "
        f"closed={100*new_sum['fine_grid_P_emb_opt']:.2f}%, "
        f"open P_j={100*mcwf['P_emb_opt_joint']:.2f}% +- {100*mcwf['se_P_emb_opt_joint']:.2f}%, "
        f"max|d|={new_sum['max_abs_delta_MHz']:.3f} MHz"
    )


def patch_and_rebuild() -> None:
    # 1. Patch m2
    p2_file = RES_DIR / "_patch_m2_k23_gr.json"
    m2_file = RES_DIR / "m2_full_array_nodiag_verify.json"
    p2 = json.loads(p2_file.read_text(encoding="utf-8"))
    m2 = json.loads(m2_file.read_text(encoding="utf-8"))
    replaced_m2 = False
    for i, row in enumerate(m2["rows"]):
        if row["topology"] == "k23" and row["run_name"] == "gadget_role_T2":
            m2["rows"][i] = p2
            replaced_m2 = True
            break
    assert replaced_m2, "Could not find k23 gadget_role_T2 row in m2!"
    m2_file.write_text(json.dumps(m2, indent=2), encoding="utf-8")
    print(f"[PATCHED] {m2_file.name}: NoDiag P_opt={100*p2['P_opt_full_no_diag_trunc']:.2f}%, P_diag_leak={100*p2['P_diag_leak_total_array']:.2f}%")

    # 2. Patch m6
    p6_file = RES_DIR / "_patch_m6_k23_gr.json"
    m6_file = RES_DIR / "m6_spectrum_and_counterfactual.json"
    p6 = json.loads(p6_file.read_text(encoding="utf-8"))
    m6 = json.loads(m6_file.read_text(encoding="utf-8"))
    m6["k23"]["spectrum_gadget_role_T2"] = p6["spectrum_gadget_role_T2"]
    m6["k23"]["counterfactual_ablation"] = p6["counterfactual_ablation"]
    m6_file.write_text(json.dumps(m6, indent=2), encoding="utf-8")
    print(f"[PATCHED] {m6_file.name}: K23 min_gap10={p6['spectrum_gadget_role_T2']['min_gap10_MHz']:.4f} MHz")

    # 3. Patch m7
    p7_file = RES_DIR / "_patch_m7_k23_gr.json"
    m7_file = RES_DIR / "m7_noise_deph_crosstalk_transfer.json"
    p7 = json.loads(p7_file.read_text(encoding="utf-8"))
    m7 = json.loads(m7_file.read_text(encoding="utf-8"))
    m7["ref_closed_P_opt"] = p7["ref_closed_P_opt"]
    m7["ref_open_P_joint"] = p7["ref_open_P_joint"]

    for row_old, row_new in zip(m7["dephasing_scan"], p7["dephasing_scan_T2"]):
        assert abs(row_old["gamma_deph_per_us"] - row_new["gamma_deph_per_us"]) < 1e-9
        row_old["T2"] = row_new["T2"]
        row_old["diff_T2_minus_T4_pp"] = 100.0 * (row_old["T2"]["P_emb_opt_joint"] - row_old["T4"]["P_emb_opt_joint"])

    for row_old, row_new in zip(m7["tau_scan"], p7["tau_scan_T2"]):
        assert abs(row_old["tau_us"] - row_new["tau_us"]) < 1e-6
        row_old["T2"] = row_new["T2"]
        row_old["diff_T2_minus_T4_pp"] = 100.0 * (row_old["T2"]["P_emb_opt_joint"] - row_old["T4"]["P_emb_opt_joint"])

    for row_old, row_new in zip(m7["branching_ratio_scan"], p7["branching_ratio_scan_T2"]):
        assert abs(row_old["frac_to_g"] - row_new["frac_to_g"]) < 1e-9
        row_old["T2"] = row_new["T2"]

    m7["ac_stark_crosstalk"] = p7["ac_stark_crosstalk"]
    m7["position_jitter_closed"] = p7["position_jitter_closed"]
    m7["position_jitter_open"] = p7["position_jitter_open"]
    m7["rabi_jitter"] = p7["rabi_jitter"]
    m7["detuning_jitter"] = p7["detuning_jitter"]
    m7["transfer_16_instances"]["gadget_role"] = p7["transfer_gadget_role"]
    m7_file.write_text(json.dumps(m7, indent=2), encoding="utf-8")
    print(f"[PATCHED] {m7_file.name}: ref_open={100*p7['ref_open_P_joint']:.2f}%, transfer_same_open={100*p7['transfer_gadget_role']['same_open_mean']:.2f}%")

    # Remove temp patch files
    for tmp in (p2_file, p6_file, p7_file):
        tmp.unlink(missing_ok=True)

    # 4. Run m8 and build_summary_v2_exact.py
    scripts_dir = REPO_ROOT / "scripts" / "revision_v2_exact"
    subprocess.run([sys.executable, str(scripts_dir / "m8_decode_stats_spam.py")], check=True)
    subprocess.run([sys.executable, str(scripts_dir / "build_summary_v2_exact.py")], check=True)
    print("[REBUILD COMPLETE] m1/m2/m3/m6/m7/m8 + SUMMARY_V2_EXACT.md + paper workspace synced!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--patch-and-rebuild", action="store_true")
    args = ap.parse_args()
    if args.promote:
        promote()
    if args.patch_and_rebuild:
        patch_and_rebuild()


if __name__ == "__main__":
    main()

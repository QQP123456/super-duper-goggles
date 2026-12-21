#!/usr/bin/env python3
r"""
scripts/revision_v2_exact/export_crab_waveforms_csv.py

Reconstructs smooth per-channel CRAB auxiliary detuning waveforms
  delta_ch(t) [MHz] = sin^2(pi*t/T) * sum_{b=1}^B theta_{ch, b} * sin(b*pi*t/T)
from optimal theta vectors stored in:
  - results/revision_v2_exact/m5_adaptive_crab_closedloop.json   (K23, 9ch, B=4, 36p)
  - results/revision_v2_exact/m5b_hardware_closedloop_enhanced.json (C5 10ch B=6 60p & K23 9ch B=6 54p)

Exports directly plottable wide CSVs `(t_us, <channel_1>_MHz, ..., <channel_M>_MHz)`
on a smooth 401-point grid (dt = 0.005 us, 0.000..2.000 us; contains both exact endpoints
and all 40 simulation slice midpoints 0.025, 0.075, ..., 1.975 us) to:
  - D:\Desktop\学习课件\论文撰写\data\revision_v2_exact\
  - results/revision_v2_exact/

Cross-verifies reconstruction error against saved atom-level simulation CSVs
(`closedloop_enhanced_{c5,k23}/best_s2_atom_detuning_MHz.csv`) and JSON `max_abs_delta_MHz`.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "revision_v2_exact"
PAPER_DATA_DIR = Path(r"D:\Desktop\学习课件\论文撰写\data\revision_v2_exact")
DATA_V2 = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact")

T_MAX = 2.0
K_SLICES = 40
SLICE_DT = 0.05


def eval_crab_channels_MHz(theta_vec: list[float], M: int, B: int, t_grid: np.ndarray, T: float = T_MAX) -> np.ndarray:
    """Evaluate per-channel delta_ch(t) in MHz.
    Julia stores `reshape(theta_vec, M, B)` in column-major (Fortran) order!
    """
    th = np.asarray(theta_vec, dtype=np.float64).reshape((M, B), order="F")
    # Phi[b, k] = sin((b+1) * pi * t[k] / T); factor 2*pi cancels when converting rad/us -> MHz
    b_idx = np.arange(1, B + 1, dtype=np.float64)[:, None]
    Phi = np.sin(b_idx * math.pi * t_grid[None, :] / T)  # (B, N_t)
    win = np.sin(math.pi * t_grid / T) ** 2              # (N_t,)
    delta_MHz = (th @ Phi) * win[None, :]                # (M, N_t)
    return delta_MHz


def write_channel_csv(out_paths: list[Path], t_grid: np.ndarray, ch_names: list[str], delta_MHz: np.ndarray) -> None:
    header = ["t_us"] + [f"{name}_MHz" for name in ch_names]
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for k in range(len(t_grid)):
                row = [f"{t_grid[k]:.6f}"] + [f"{delta_MHz[m, k]:.8f}" for m in range(len(ch_names))]
                w.writerow(row)


def verify_against_saved_atom_csv(
    delta_slice_MHz: np.ndarray,
    saved_atom_csv: Path,
    topo_dir: Path,
    ch_names: list[str],
    w_in: list[int],
    orig_denom: int,
) -> float:
    """Verify reconstructed per-channel delta at the 40 slice midpoints against saved atom CSV."""
    roles = json.loads((topo_dir / "atom_roles.json").read_text(encoding="utf-8"))
    emb = json.loads((topo_dir / "kernel_emb.json").read_text(encoding="utf-8"))
    centers_list = emb["center_atoms"]
    centers = set(centers_list)
    c_map = {centers_list[k]: w_in[k] for k in range(len(w_in))}
    new_denom = max(w_in)
    new_w = []
    for rec in roles["atoms"]:
        a = int(rec["idx"])
        bw = int(rec["base_weight"])
        new_w.append(bw * new_denom + c_map.get(a, 0))
    w_tilde = [w / float(max(new_w)) for w in new_w]

    name_to_idx = {nm: i for i, nm in enumerate(ch_names)}
    atom_to_ch = [
        name_to_idx.get(rname, -1) if i not in centers else -1
        for i, rname in enumerate(roles["gadget_role_channels"])
    ]

    # Baseline linear detuning schedule: -10 -> +16 MHz with t_ramp=0.25 us
    t_ramp = 0.25
    def pulse_delta_MHz(t: float) -> float:
        if t <= t_ramp:
            return -10.0
        elif t >= T_MAX - t_ramp:
            return 16.0
        else:
            return -10.0 + 26.0 * (t - t_ramp) / (T_MAX - 2.0 * t_ramp)

    max_err = 0.0
    n_checked = 0
    with saved_atom_csv.open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for s_idx, row in enumerate(rdr):
            t_mid = float(row["t_mid_us"])
            db = pulse_delta_MHz(t_mid)
            for a, ch in enumerate(atom_to_ch):
                if ch < 0:
                    continue
                tot_saved = float(row[f"atom_{a}_MHz"])
                delta_saved = tot_saved - w_tilde[a] * db
                err = abs(delta_saved - delta_slice_MHz[ch, s_idx])
                if err > max_err:
                    max_err = err
                n_checked += 1
    assert n_checked > 0, f"No atoms matched for {saved_atom_csv}"
    return max_err


def main() -> None:
    m5 = json.loads((RES_DIR / "m5_adaptive_crab_closedloop.json").read_text(encoding="utf-8"))
    m5b = json.loads((RES_DIR / "m5b_hardware_closedloop_enhanced.json").read_text(encoding="utf-8"))

    k23_ch = json.loads((DATA_V2 / "pulses_k23" / "gadget_role_T2" / "run_summary.json").read_text(encoding="utf-8"))["channel_names"]
    c5_ch = json.loads((DATA_V2 / "pulses_c5" / "gadget_role_T2" / "run_summary.json").read_text(encoding="utf-8"))["channel_names"]

    # Smooth 401-point grid (dt=0.005 us) includes exact 0, 2.0 endpoints & all 40 slice midpoints
    t_smooth = np.linspace(0.0, T_MAX, 401)
    t_slices = (np.arange(K_SLICES, dtype=np.float64) + 0.5) * SLICE_DT

    exports = [
        (
            "m5_k23_crab36_shot_closedloop_channels.csv",
            m5["part_B_adaptive_cvar_cmaes"]["stage2_36p"]["mean_theta"],
            k23_ch, 4, None, None,
            "m5 K23 9ch 36p CRAB shot-based closed-loop (closed 40.35% / open 32.91%)",
        ),
        (
            "m5_k23_crab36_exact_lbfgsb_channels.csv",
            m5["part_A_crab_lbfgsb_36p"]["best_theta"],
            k23_ch, 4, None, None,
            "m5 K23 9ch 36p CRAB exact L-BFGS-B upper bound (closed 35.65% / open 27.60%)",
        ),
        (
            "m5b_c5_crab60_shot_closedloop_channels.csv",
            m5b["c5_10ch"]["shot_based_stage2"]["mean_theta"],
            c5_ch, 6,
            m5b["c5_10ch"]["shot_based_stage2"]["max_abs_delta_MHz"],
            (DATA_V2 / "closedloop_enhanced_c5" / "best_s2_atom_detuning_MHz.csv",
             Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"), [7, 6, 4, 1, 3], 14),
            "m5b C5 10ch 60p CRAB shot-based closed-loop (closed 41.22% / open 34.14%)",
        ),
        (
            "m5b_c5_crab60_exact_lbfgsb_channels.csv",
            m5b["c5_10ch"]["exact_ub_crab_B6"]["best_theta"],
            c5_ch, 6,
            m5b["c5_10ch"]["exact_ub_crab_B6"]["max_abs_delta_MHz"],
            None,
            "m5b C5 10ch 60p CRAB exact L-BFGS-B upper bound (closed 77.78% / open 62.71%)",
        ),
        (
            "m5b_k23_crab54_exact_lbfgsb_channels.csv",
            m5b["k23_9ch"]["exact_ub_crab_B6"]["best_theta"],
            k23_ch, 6,
            m5b["k23_9ch"]["exact_ub_crab_B6"]["max_abs_delta_MHz"],
            None,
            "m5b K23 9ch 54p CRAB exact L-BFGS-B upper bound (closed 88.70% / open 68.08%)",
        ),
    ]

    for fname, theta, ch_names, B, ref_max_d, csv_check, desc in exports:
        M = len(ch_names)
        assert len(theta) == M * B, f"Length mismatch for {fname}: {len(theta)} vs {M}*{B}"
        d_smooth = eval_crab_channels_MHz(theta, M, B, t_smooth)
        d_slices = eval_crab_channels_MHz(theta, M, B, t_slices)
        max_slice = float(np.max(np.abs(d_slices)))
        max_smooth = float(np.max(np.abs(d_smooth)))

        check_msg = ""
        if ref_max_d is not None:
            diff_ref = abs(max_slice - ref_max_d)
            assert diff_ref < 5e-4, f"max|delta| mismatch for {fname}: {max_slice} vs {ref_max_d}"
            check_msg += f" | max|d|_err={diff_ref:.2e}"
        if csv_check is not None:
            saved_csv, topo_dir, w_in, orig_denom = csv_check
            if saved_csv.exists():
                atom_err = verify_against_saved_atom_csv(d_slices, saved_csv, topo_dir, ch_names, w_in, orig_denom)
                assert atom_err < 1e-6, f"Atom CSV mismatch for {fname}: {atom_err}"
                check_msg += f" | atom_csv_max_err={atom_err:.2e} MHz"

        targets = [PAPER_DATA_DIR / fname, RES_DIR / fname]
        write_channel_csv(targets, t_smooth, ch_names, d_smooth)
        print(f"[OK] {fname:45s} | M={M:2d}, B={B} | max|d|(slice/smooth)={max_slice:.3f}/{max_smooth:.3f} MHz{check_msg}")
        print(f"     {desc}")


if __name__ == "__main__":
    main()

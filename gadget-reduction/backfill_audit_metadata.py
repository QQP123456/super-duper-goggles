#!/usr/bin/env python3
"""
backfill_audit_metadata.py

Applies Audit Items #1 and #2 retroactively across all saved K23 and C5 run directories:
  1. Measures actual discrete first-slice (t1) and last-slice (tK) |delta|/2pi residuals
     directly from best_pulse.csv instead of hardcoded 0.0, while recording
     boundary_envelope_t0_tT_MHz = 0.0 for the continuous sin^2 envelope.
  2. Corrects global_od labeling from center_locked -> global_modulated, sets
     center_atoms_locked = [] for global_od, and updates global_T2/T4
     best_atom_detuning_MHz.csv column headers cleanly.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

DATA_DIRS = [
    (
        Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape"),
        [
            "baseline_T2", "baseline_T4",
            "grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4",
            "global_T2", "all31_T2", "global_T4", "all31_T4",
        ],
    ),
    (
        Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"),
        [
            "baseline_T2", "baseline_T4",
            "grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4",
        ],
    ),
]


def measure_boundary_deltas(pulse_csv: Path, mode: str) -> tuple[float, float]:
    with pulse_csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows, f"Empty {pulse_csv}"
    if mode == "global_od":
        cols = ["global_delta_delta_MHz"]
    else:
        cols = [c for c in rows[0].keys() if c.endswith("_delta_MHz")]
    assert cols, f"No delta columns in {pulse_csv}"
    b_t0 = max(abs(float(rows[0][c])) for c in cols)
    b_tT = max(abs(float(rows[-1][c])) for c in cols)
    return round(b_t0, 8), round(b_tT, 8)


def main() -> None:
    for base_dir, run_names in DATA_DIRS:
        for rname in run_names:
            rdir = base_dir / rname
            if not rdir.exists():
                print(f"[SKIP missing] {rdir}")
                continue
            sum_path = rdir / "run_summary.json"
            qs = json.loads(sum_path.read_text(encoding="utf-8"))
            mode = qs["mode"]

            b_t0, b_tT = measure_boundary_deltas(rdir / "best_pulse.csv", mode)
            qs["boundary_envelope_t0_tT_MHz"] = 0.0
            qs["boundary_delta_t0_MHz"] = b_t0
            qs["boundary_delta_tT_MHz"] = b_tT

            if mode == "all_atoms":
                policy = "center_unlocked"
                qs["center_atoms_locked"] = []
            elif mode == "global_od":
                policy = "global_modulated"
                qs["center_atoms_locked"] = []
            else:
                policy = "center_locked"
            qs["center_control_policy"] = policy

            sum_path.write_text(json.dumps(qs, sort_keys=True) + "\n", encoding="utf-8")

            det_path = rdir / "best_atom_detuning_MHz.csv"
            if mode == "global_od" and det_path.exists():
                lines = det_path.read_text(encoding="utf-8").splitlines()
                new_hdr = (
                    lines[0]
                    .replace("_center_locked_", "_center_global_modulated_")
                    .replace("_ancilla_global_locked_", "_ancilla_global_modulated_")
                )
                if new_hdr != lines[0]:
                    lines[0] = new_hdr
                    det_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            print(
                f"Updated {rdir.name:16s} | policy={policy:16s} | "
                f"b_t0={b_t0:.2e} MHz | b_tT={b_tT:.2e} MHz"
            )


if __name__ == "__main__":
    main()

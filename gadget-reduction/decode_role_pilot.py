#!/usr/bin/env python3
"""Decode 4,096 unrepaired shots for the T=4.0 us role-grouping pilot runs
and write a clean comparison table in `role_grouping_pilot_summary.json`
without modifying frozen canonical summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import planA_v2_ancilla_grape_decode as k23_dec  # noqa: E402
import planA_v3_c5_decode as c5_dec  # noqa: E402
from planA_local_reducer import build_adj, reduce_mwis  # noqa: E402


def extract_row(topology: str, name: str, qsim: dict, dsum: dict) -> dict:
    return {
        "topology": topology,
        "name": name,
        "mode": qsim["mode"],
        "M": 0 if name.startswith("baseline_") else qsim["n_channels"],
        "fine_grid_P_emb_opt": round(qsim["fine_grid_P_emb_opt"], 6),
        "fine_grid_mean_emb_w": round(qsim["fine_grid_mean_emb_w"], 4),
        "shot_W_opt_rate": dsum["shot_orig_exact_opt_rate"],
        "legal_rate": dsum["shot_decoded_legal_rate"],
        "illegal_rate": dsum["decoded_illegal_rate"],
        "max_abs_delta_MHz": qsim["max_abs_delta_MHz"],
        "overlap_fidelity_opt_vs_fine": round(qsim["overlap_fidelity_opt_vs_fine"], 8),
        "channel_names": qsim["channel_names"],
    }


def main() -> None:
    # 1. Decode C5 pilot runs (parity_role_T4, gadget_role_T4)
    c5_data = Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5")
    c5_orig = json.loads((c5_data / "orig_graph.json").read_text(encoding="utf-8"))
    c5_kern = json.loads((c5_data / "kernel_graph.json").read_text(encoding="utf-8"))
    c5_map = c5_data / "kernel_emb.mapping.jls"
    c5_adj, _ = build_adj(c5_orig["n"], [tuple(e) for e in c5_orig["edges"]])
    c5_res = reduce_mwis(c5_orig["n"], [tuple(e) for e in c5_orig["edges"]], c5_orig["weights"], enable_fold2=False)

    c5_canon = json.loads((HERE / "planA_v3_c5_summary.json").read_text(encoding="utf-8"))
    c5_rows = [
        extract_row("C5", "baseline_T4", c5_canon["baseline_runs"]["baseline_T4"]["quantum_summary"], c5_canon["baseline_runs"]["baseline_T4"]["shots_decoded_summary"]),
        extract_row("C5", "grouped_T4", c5_canon["runs"]["grouped_T4"]["quantum_summary"], c5_canon["runs"]["grouped_T4"]["shots_decoded_summary"]),
    ]
    for rname in ("parity_role_T4", "gadget_role_T4"):
        rdir = c5_data / rname
        c5_dec.ensure_udm_decoded(c5_map, rdir)
        info = c5_dec.lift_and_analyze(rdir, c5_orig, c5_kern, c5_res, c5_adj)
        c5_rows.append(extract_row("C5", rname, info["quantum_summary"], info["shots_decoded_summary"]))
    c5_rows.append(
        extract_row("C5", "per_ancilla_T4", c5_canon["runs"]["per_ancilla_T4"]["quantum_summary"], c5_canon["runs"]["per_ancilla_T4"]["shots_decoded_summary"])
    )

    # 2. Decode K23 pilot run (parity_role_T4)
    k23_cyc = Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic")
    k23_grape = Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape")
    k23_orig = json.loads((k23_cyc / "orig_graph.json").read_text(encoding="utf-8"))
    k23_kern = json.loads((k23_cyc / "kernel_graph.json").read_text(encoding="utf-8"))
    k23_map = k23_cyc / "kernel_emb.mapping.jls"
    k23_adj, _ = build_adj(k23_orig["n"], [tuple(e) for e in k23_orig["edges"]])
    k23_res = reduce_mwis(k23_orig["n"], [tuple(e) for e in k23_orig["edges"]], k23_orig["weights"])

    k23_canon = json.loads((HERE / "planA_v2_ancilla_grape_summary.json").read_text(encoding="utf-8"))
    k23_rows = [
        extract_row("K23", "baseline_T4", k23_canon["baseline_runs"]["baseline_T4"]["quantum_summary"], k23_canon["baseline_runs"]["baseline_T4"]["shots_decoded_summary"]),
        extract_row("K23", "grouped_T4", k23_canon["runs"]["grouped_T4"]["quantum_summary"], k23_canon["runs"]["grouped_T4"]["shots_decoded_summary"]),
    ]
    rdir = k23_grape / "parity_role_T4"
    k23_dec.ensure_udm_decoded(k23_map, rdir)
    info = k23_dec.lift_and_analyze(rdir, k23_orig, k23_kern, k23_res, k23_adj)
    k23_rows.append(extract_row("K23", "parity_role_T4", info["quantum_summary"], info["shots_decoded_summary"]))
    k23_rows.append(
        extract_row("K23", "per_ancilla_T4", k23_canon["runs"]["per_ancilla_T4"]["quantum_summary"], k23_canon["runs"]["per_ancilla_T4"]["shots_decoded_summary"])
    )

    out = {
        "T_max_us": 4.0,
        "notes": "Canonical baseline/grouped/per_ancilla rows read unchanged from planA_v2_ancilla_grape_summary.json and planA_v3_c5_summary.json; pilot role-grouping rows decoded on 4,096 unrepaired shots.",
        "C5": c5_rows,
        "K23": k23_rows,
    }
    out_path = HERE / "role_grouping_pilot_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    for topo, rows in (("C5 (W*=35)", c5_rows), ("K23 (W*=45)", k23_rows)):
        print(f"\n=== {topo} ===")
        for r in rows:
            print(
                f"  {r['name']:16s} | M={r['M']:2d} | P_fine={r['fine_grid_P_emb_opt']*100:6.2f}% | "
                f"<W>={r['fine_grid_mean_emb_w']:7.3f} | W*_shot={r['shot_W_opt_rate']*100:6.2f}% | "
                f"legal={r['legal_rate']*100:6.2f}% | illegal={r['illegal_rate']*100:5.2f}% | "
                f"max|d|={r['max_abs_delta_MHz']:.3f} MHz | ov={r['overlap_fidelity_opt_vs_fine']:.6f}"
            )


if __name__ == "__main__":
    main()

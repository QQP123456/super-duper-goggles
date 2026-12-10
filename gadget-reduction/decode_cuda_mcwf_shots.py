#!/usr/bin/env python3
"""
Two-stage exact lift-back decoding of all 24 open-system MCWF 4,096-shot files
produced by CUDA.jl in D:/Desktop/DATA/gadget-runs/open_system_mcwf/cuda_prod/mcwf_main/.
"""
from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import planA_v2_ancilla_grape_decode as k23_dec  # noqa: E402
from planA_local_reducer import build_adj, is_independent_set, lift, reduce_mwis  # noqa: E402


def decode_open_shots_for_topo(
    topo: str,
    runs: list[str],
    data_dir: Path,
    mcwf_dir: Path,
    enable_fold2: bool,
) -> list[dict]:
    orig_info = json.loads((data_dir / "orig_graph.json").read_text(encoding="utf-8"))
    kern_info = json.loads((data_dir / "kernel_graph.json").read_text(encoding="utf-8"))
    map_jls = data_dir / "kernel_emb.mapping.jls"
    orig_adj, _ = build_adj(orig_info["n"], [tuple(e) for e in orig_info["edges"]])
    res = reduce_mwis(
        orig_info["n"],
        [tuple(e) for e in orig_info["edges"]],
        orig_info["weights"],
        enable_fold2=enable_fold2,
    )
    perm = kern_info["perm_new_to_old"]
    orig_weights = orig_info["weights"]
    opt_orig_w = orig_info["opt_weight"]

    rows = []
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for rname in runs:
            mcwf_json = mcwf_dir / f"{topo}_{rname}_full_mcwf.json"
            shots_json = mcwf_dir / f"{topo}_{rname}_full_mcwf_shots.json"
            mdata = json.loads(mcwf_json.read_text(encoding="utf-8"))
            sdata = json.loads(shots_json.read_text(encoding="utf-8"))

            n_total = sdata["n_shots_total"]
            n_lost = sdata["n_shots_lost"]
            bitstrings = sdata["bitstrings_survived"]
            n_surv = len(bitstrings)

            shots_txt = tmp / f"{topo}_{rname}_shots.txt"
            shots_txt.write_text("\n".join(bitstrings) + "\n", encoding="utf-8")
            dec_txt = tmp / f"{topo}_{rname}_dec.txt"
            dec_json = tmp / f"{topo}_{rname}_dec.json"

            k23_dec.decode_udm_shots(map_jls, shots_txt, dec_txt, dec_json)

            n_legal = 0
            n_orig_opt = 0
            w_hist: Counter[int] = Counter()
            for raw_ln in dec_txt.read_text(encoding="utf-8").splitlines():
                s = raw_ln.strip()
                if not s:
                    continue
                toks = [int(x) for x in s.split()]
                in_legal, _w_in, _w_emb = toks[0], toks[1], toks[2]
                k_bits_new = toks[3:]
                if in_legal != 1:
                    continue
                n_legal += 1
                k_bits_old = [k_bits_new[perm.index(old_i)] for old_i in range(res.kernel_n)]
                orig_bits = lift(res, k_bits_old)
                assert is_independent_set(orig_adj, orig_bits)
                w_orig = sum(orig_weights[v] for v, b in enumerate(orig_bits) if b)
                w_hist[w_orig] += 1
                if w_orig == opt_orig_w:
                    n_orig_opt += 1

            rows.append({
                "topology": topo,
                "run_name": rname,
                "n_channels": mdata["n_channels"],
                "unitary_P_opt": mdata.get("unitary_P_emb_opt_ref"),
                "mcwf_S": mdata["survival"],
                "mcwf_P_emb_joint": mdata["P_emb_opt_joint"],
                "mcwf_P_emb_joint_se": mdata["se_P_emb_opt_joint"],
                "mcwf_P_emb_post": mdata["P_emb_opt_post"],
                "n_shots_total": n_total,
                "n_shots_survived": n_surv,
                "n_shots_lost": n_lost,
                "shots_decoded_legal": n_legal,
                "shots_orig_exact_opt": n_orig_opt,
                "shot_legal_joint_rate": n_legal / n_total,
                "shot_legal_post_rate": n_legal / n_surv if n_surv > 0 else 0.0,
                "shot_orig_opt_joint_rate": n_orig_opt / n_total,
                "shot_orig_opt_post_rate": n_orig_opt / n_surv if n_surv > 0 else 0.0,
            })
    return rows


def main() -> None:
    mcwf_dir = Path(r"D:\Desktop\DATA\gadget-runs\open_system_mcwf\cuda_prod\mcwf_main")
    k23_runs = [
        "baseline_T2", "baseline_T4", "global_T2", "global_T4",
        "grouped_T2", "grouped_T4", "parity_role_T2", "parity_role_T4",
        "gadget_role_T2", "gadget_role_T4", "per_ancilla_T2", "per_ancilla_T4",
        "all31_T2", "all31_T4",
    ]
    c5_runs = [
        "baseline_T2", "baseline_T4", "grouped_T2", "grouped_T4",
        "parity_role_T2", "parity_role_T4", "gadget_role_T2", "gadget_role_T4",
        "per_ancilla_T2", "per_ancilla_T4",
    ]

    k23_rows = decode_open_shots_for_topo(
        "k23", k23_runs, Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"), mcwf_dir, enable_fold2=True
    )
    c5_rows = decode_open_shots_for_topo(
        "c5", c5_runs, Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"), mcwf_dir, enable_fold2=False
    )

    out = {
        "description": "End-to-end 2-stage exact lift-back decoding of 4,096 open-system Full MCWF shots (N_cond=160) from CUDA L4/T4.",
        "k23": k23_rows,
        "c5": c5_rows,
    }
    out_path = HERE / "open_system_mcwf_main_summary.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Saved:", out_path)

    for label, rows in (("K23 (W*=45)", k23_rows), ("C5 (W*=35)", c5_rows)):
        print(f"\n=== {label} ===")
        for r in rows:
            print(
                f"  {r['run_name']:15s} ({r['n_channels']:2d}ch) | "
                f"P_emb_j={r['mcwf_P_emb_joint']*100:5.2f}% | "
                f"W*_orig_joint={r['shot_orig_opt_joint_rate']*100:5.2f}% | "
                f"W*_orig_post={r['shot_orig_opt_post_rate']*100:5.2f}% | "
                f"legal_post={r['shot_legal_post_rate']*100:5.2f}%"
            )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
planA_v2_double_lift.py

Performs the second lift (reordered 5-vertex K_{2,3} kernel -> 20-vertex
2-connected leaf-free cyclic ER non-UDG `er20_cyclic_nonudg`) on all 4,096
quantum measurement shots decoded by UnitDiskMapping.map_config_back, verifies
100% legal independence and exact weight identity `w_orig == w_k + 34`, and
writes compact summaries to both DATA and the repo directory.
"""
from __future__ import annotations

import json
import shutil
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
    run_self_test,
)

DATA_DIR = Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic")
REPO_DIR = HERE / "planA_v2_cyclic"


def main() -> None:
    orig_info = json.loads((DATA_DIR / "orig_graph.json").read_text(encoding="utf-8"))
    kernel_info = json.loads((DATA_DIR / "kernel_graph.json").read_text(encoding="utf-8"))
    embed_info = json.loads((DATA_DIR / "embed_summary.json").read_text(encoding="utf-8"))
    qsim_info = json.loads((DATA_DIR / "quantum_sim_summary.json").read_text(encoding="utf-8"))
    udm_decode_info = json.loads((DATA_DIR / "shots_udm_decode.json").read_text(encoding="utf-8"))

    n_orig = orig_info["n"]
    orig_edges = [tuple(e) for e in orig_info["edges"]]
    orig_weights = orig_info["weights"]
    opt_orig_w = orig_info["opt_weight"]
    orig_adj, _ = build_adj(n_orig, orig_edges)

    res = reduce_mwis(n_orig, orig_edges, orig_weights)
    assert res.kernel_n == kernel_info["n"]
    assert res.offset == kernel_info["offset"]
    perm = kernel_info["perm_new_to_old"]  # new_k -> old_k in res.kernel_to_internal

    lines = (DATA_DIR / "shots_decoded_kernel.txt").read_text(encoding="utf-8").splitlines()
    n_shots = 0
    n_decoded_legal = 0
    n_lifted_legal = 0
    n_orig_exact_opt = 0
    n_weight_identity = 0

    lifted_weight_hist: Counter[int] = Counter()
    kernel_state_hist: Counter[str] = Counter()
    best_lifted_w = -1
    best_lifted_bits: list[int] | None = None

    for raw_ln in lines:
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
            assert is_independent_set(orig_adj, lifted_bits), f"Illegal lift on shot {n_shots}"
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

    assert n_shots == qsim_info["n_shots"]
    assert best_lifted_w == opt_orig_w
    assert best_lifted_bits is not None

    top_kernel_states = [
        {"state": st, "count": cnt, "rate": round(cnt / n_shots, 6)}
        for st, cnt in kernel_state_hist.most_common(12)
    ]

    shots_summary = {
        "n_shots": n_shots,
        "shot_emb_opt_count": qsim_info["shot_emb_opt_count"],
        "shot_emb_opt_rate": round(qsim_info["shot_emb_opt_rate"], 6),
        "shot_decoded_legal_count": n_decoded_legal,
        "shot_decoded_legal_rate": round(n_decoded_legal / n_shots, 6),
        "shot_decoded_opt_count": udm_decode_info["n_decoded_opt"],
        "shot_decoded_opt_rate": round(udm_decode_info["shot_decoded_opt_rate"], 6),
        "shot_center_legal_count": udm_decode_info["n_center_legal"],
        "shot_center_legal_rate": round(udm_decode_info["shot_center_legal_rate"], 6),
        "shot_center_opt_count": udm_decode_info["n_center_opt"],
        "shot_center_opt_rate": round(udm_decode_info["shot_center_opt_rate"], 6),
        "shot_lifted_legal_count": n_lifted_legal,
        "shot_lifted_legal_rate": round(n_lifted_legal / n_shots, 6),
        "shot_orig_exact_opt_count": n_orig_exact_opt,
        "shot_orig_exact_opt_rate": round(n_orig_exact_opt / n_shots, 6),
        "n_lifted_weight_identity_match": n_weight_identity,
        "lifted_weight_histogram": {str(k): v for k, v in sorted(lifted_weight_hist.items(), reverse=True)},
        "top_kernel_outcomes": top_kernel_states,
        "best_lifted_solution": {
            "weight": best_lifted_w,
            "exact_opt_weight": opt_orig_w,
            "is_exact_optimal": best_lifted_w == opt_orig_w,
            "vertices": [i for i, b in enumerate(best_lifted_bits) if b == 1],
            "bits": best_lifted_bits,
        },
    }

    r0 = embed_info["route0_direct"]
    r2 = embed_info["route2_kernel"]
    planA_summary = {
        "pipeline": "Plan A v2: Natural 2-Connected Leaf-Free ER20 Non-UDG -> Deep Pure Local Reduction (2x nbr_dom, 3x pendant_fold, 2x fold2) -> 31-Atom Weighted K_{2,3} Gadget -> Exact 1,096,580-dim Rydberg Evolution -> 4,096 Shots -> Double-Lift",
        "reducer_self_test": run_self_test(num_graphs=200, seed=20261205),
        "original_instance": {
            "name": orig_info["name"],
            "source": orig_info["source"],
            "is_2_connected": orig_info["is_2_connected"],
            "min_degree": orig_info["min_degree"],
            "max_degree": orig_info["max_degree"],
            "n_orig": n_orig,
            "m_orig": orig_info["m"],
            "induced_K23_witness": orig_info["induced_K23_witness"],
            "opt_weight": opt_orig_w,
            "opt_vertices": orig_info["opt_vertices"],
            "opt_degeneracy": orig_info["opt_degeneracy"],
        },
        "local_reduction": {
            "kernel_n": res.kernel_n,
            "kernel_m": res.kernel_m,
            "kernel_weights": kernel_info["weights"],
            "kernel_to_internal": kernel_info["kernel_to_internal"],
            "merged_super_vertices": kernel_info["merged_super_vertices"],
            "offset": res.offset,
            "reduction_ratio_pct": round(100.0 * res.reduction_ratio, 2),
            "rule_counts": res.rule_counts,
        },
        "udg_embedding_comparison": {
            "route0_direct": r0,
            "route2_kernel": r2,
            "atom_saving_pct": round(100.0 * (1.0 - r2["n_emb"] / r0["n_emb"]), 2),
        },
        "quantum_simulation": qsim_info,
        "double_lift_4096_shots": shots_summary,
    }

    for out_d in (DATA_DIR, REPO_DIR):
        (out_d / "shots_decoded_summary.json").write_text(json.dumps(shots_summary, indent=2) + "\n", encoding="utf-8")
        (out_d / "planA_v2_summary.json").write_text(json.dumps(planA_summary, indent=2) + "\n", encoding="utf-8")
    for compact_name in ("emb_coords.csv", "site_densities.csv", "sweep_results.csv", "quantum_sim_summary.json"):
        shutil.copy2(DATA_DIR / compact_name, REPO_DIR / compact_name)

    print(json.dumps({
        "atom_saving_pct": planA_summary["udg_embedding_comparison"]["atom_saving_pct"],
        "shot_emb_opt_rate": shots_summary["shot_emb_opt_rate"],
        "shot_decoded_legal_rate": shots_summary["shot_decoded_legal_rate"],
        "shot_orig_exact_opt_rate": shots_summary["shot_orig_exact_opt_rate"],
        "best_lifted_w": best_lifted_w,
    }, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
planA_double_lift.py

Performs the second lift (5-vertex K_{2,3} kernel -> 16-vertex original Non-UDG)
on all 4,096 quantum measurement shots decoded by UnitDiskMapping.map_config_back,
verifies exact legality and weight identities, and writes `shots_decoded_summary.json`
and `planA_summary.json` in `planA_showcase/`.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from planA_local_reducer import (
    build_adj,
    is_independent_set,
    lift,
    reduce_mwis,
    run_self_test,
)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "planA_showcase"


def main() -> None:
    orig_info = json.loads((OUT_DIR / "orig_graph.json").read_text(encoding="utf-8"))
    kernel_info = json.loads((OUT_DIR / "kernel_graph.json").read_text(encoding="utf-8"))
    embed_info = json.loads((OUT_DIR / "embed_summary.json").read_text(encoding="utf-8"))
    qsim_info = json.loads((OUT_DIR / "quantum_sim_summary.json").read_text(encoding="utf-8"))
    udm_decode_info = json.loads((OUT_DIR / "shots_udm_decode.json").read_text(encoding="utf-8"))

    n_orig = orig_info["n"]
    orig_edges = [tuple(e) for e in orig_info["edges"]]
    orig_weights = orig_info["weights"]
    opt_orig_w = orig_info["opt_weight"]
    opt_orig_bits = orig_info["opt_bits"]
    orig_adj, _ = build_adj(n_orig, orig_edges)

    res = reduce_mwis(n_orig, orig_edges, orig_weights)
    assert res.kernel_n == kernel_info["n"]
    assert res.offset == kernel_info["offset"]

    lines = (OUT_DIR / "shots_decoded_kernel.txt").read_text(encoding="utf-8").splitlines()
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
        k_bits = toks[3:]
        assert len(k_bits) == res.kernel_n
        n_shots += 1

        k_str = "".join(str(b) for b in k_bits)
        kernel_state_hist[f"{k_str}(legal={in_legal},w={w_in})"] += 1

        if in_legal == 1:
            n_decoded_legal += 1
            lifted_bits = lift(res, k_bits)
            is_valid = is_independent_set(orig_adj, lifted_bits)
            assert is_valid, f"Lifted shot {n_shots} is NOT independent on original graph!"
            n_lifted_legal += 1

            w_orig = sum(lifted_bits[i] * orig_weights[i] for i in range(n_orig))
            assert w_orig == w_in + res.offset, f"Weight identity failed: {w_orig} != {w_in} + {res.offset}"
            n_weight_identity += 1
            lifted_weight_hist[w_orig] += 1

            if w_orig > best_lifted_w:
                best_lifted_w = w_orig
                best_lifted_bits = lifted_bits

            if w_orig == opt_orig_w:
                assert lifted_bits == opt_orig_bits
                n_orig_exact_opt += 1

    best_lifted_vertices = [i for i, b in enumerate(best_lifted_bits or []) if b == 1]

    shots_summary = {
        "n_shots": n_shots,
        "shot_emb_opt_count": udm_decode_info["n_emb_opt"],
        "shot_emb_opt_rate": round(udm_decode_info["shot_emb_opt_rate"], 6),
        "shot_decoded_legal_count": n_decoded_legal,
        "shot_decoded_legal_rate": round(n_decoded_legal / n_shots, 6) if n_shots else 0.0,
        "shot_decoded_opt_count": udm_decode_info["n_decoded_opt"],
        "shot_decoded_opt_rate": round(udm_decode_info["shot_decoded_opt_rate"], 6),
        "shot_center_legal_count": udm_decode_info["n_center_legal"],
        "shot_center_legal_rate": round(udm_decode_info["shot_center_legal_rate"], 6),
        "shot_center_opt_count": udm_decode_info["n_center_opt"],
        "shot_center_opt_rate": round(udm_decode_info["shot_center_opt_rate"], 6),
        "shot_lifted_legal_count": n_lifted_legal,
        "shot_lifted_legal_rate": round(n_lifted_legal / n_shots, 6) if n_shots else 0.0,
        "shot_orig_exact_opt_count": n_orig_exact_opt,
        "shot_orig_exact_opt_rate": round(n_orig_exact_opt / n_shots, 6) if n_shots else 0.0,
        "n_lifted_weight_identity_match": n_weight_identity,
        "lifted_weight_histogram": {str(k): v for k, v in sorted(lifted_weight_hist.items(), reverse=True)},
        "top_kernel_outcomes": [
            {"state": k, "count": v, "rate": round(v / n_shots, 6)}
            for k, v in kernel_state_hist.most_common(10)
        ],
        "best_lifted_solution": {
            "weight": best_lifted_w,
            "exact_opt_weight": opt_orig_w,
            "is_exact_optimal": (best_lifted_w == opt_orig_w),
            "vertices": best_lifted_vertices,
            "bits": best_lifted_bits,
        },
    }
    (OUT_DIR / "shots_decoded_summary.json").write_text(
        json.dumps(shots_summary, indent=2), encoding="utf-8"
    )

    # Re-run 200-graph reducer self-test for certified audit record
    self_test = run_self_test(200, seed=20261205)

    r0_n_emb = embed_info["route0_direct"]["n_emb"]
    r2_n_emb = embed_info["route2_kernel"]["n_emb"]
    atom_saving_pct = round(100.0 * (1.0 - r2_n_emb / r0_n_emb), 2)

    planA_summary = {
        "pipeline": "Plan A: Pure Local Reduction -> 31-atom Weighted K_{2,3} King's-Grid Gadget -> Exact 1,096,580-dim Rydberg Adiabatic Evolution -> 4,096 Shots -> Double-Lift",
        "reducer_self_test": self_test,
        "original_instance": {
            "name": orig_info["name"],
            "n_orig": orig_info["n"],
            "m_orig": orig_info["m"],
            "induced_K23_verified": orig_info["induced_K23_verified"],
            "induced_K16_verified": orig_info["induced_K16_verified"],
            "opt_weight": orig_info["opt_weight"],
            "opt_vertices": orig_info["opt_vertices"],
            "opt_unique": orig_info["opt_unique"],
        },
        "local_reduction": {
            "kernel_n": kernel_info["n"],
            "kernel_m": kernel_info["m"],
            "kernel_weights": kernel_info["weights"],
            "offset": kernel_info["offset"],
            "reduction_ratio_pct": round(100.0 * kernel_info["reduction_ratio"], 2),
            "rule_counts": kernel_info["rule_counts"],
        },
        "udg_embedding_comparison": {
            "route0_direct": embed_info["route0_direct"],
            "route2_kernel": embed_info["route2_kernel"],
            "atom_saving_pct": atom_saving_pct,
        },
        "quantum_simulation": qsim_info,
        "double_lift_4096_shots": shots_summary,
    }
    (OUT_DIR / "planA_summary.json").write_text(
        json.dumps(planA_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(shots_summary, indent=2))


if __name__ == "__main__":
    main()

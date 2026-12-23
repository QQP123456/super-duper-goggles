#!/usr/bin/env python3
"""
scripts/revision_v2_exact/merge_m5c_runs.py

Validates all standalone atomic per-run outputs in `results/revision_v2_exact/m5c_runs/*.json`
and atomically publishes `results/revision_v2_exact/m5c_winknot_closedloop.json` ONLY when
both K23 and C5 complete-provenance WinKnot runs pass all schema & isolation checks.
"""
from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "revision_v2_exact"
RUNS_DIR = RES_DIR / "m5c_runs"
OUT_PATH = RES_DIR / "m5c_winknot_closedloop.json"


def validate_run(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("damping_lut_isolated") is not True:
        raise ValueError(f"{path.name}: damping_lut_isolated is not true")
    for skey in ("stage1_B2", "stage2_B4"):
        st = data.get(skey)
        if not isinstance(st, dict):
            raise ValueError(f"{path.name}: missing {skey}")
        for req in ("n_params", "n_evals", "fine_P_opt", "best_theta", "history", "mcwf"):
            if req not in st or (req in ("best_theta", "history") and not st[req]):
                raise ValueError(f"{path.name}: {skey} missing non-empty '{req}'")
        mc = st["mcwf"]
        if mc.get("n_cond_traj") != 256:
            raise ValueError(f"{path.name}: {skey}.mcwf n_cond_traj={mc.get('n_cond_traj')} != 256")
    return data


def summarize_group(runs: list[dict]) -> dict:
    if not runs:
        return {}
    closed_s1 = [float(r["stage1_B2"]["fine_P_opt"]) for r in runs]
    open_s1 = [float(r["stage1_B2"]["mcwf"]["P_emb_opt_joint"]) for r in runs]
    closed_s2 = [float(r["stage2_B4"]["fine_P_opt"]) for r in runs]
    open_s2 = [float(r["stage2_B4"]["mcwf"]["P_emb_opt_joint"]) for r in runs]
    surv_s2 = [float(r["stage2_B4"]["mcwf"]["survival"]) for r in runs]
    ms_closed = [float(r["milestone_1068"]["fine_P_opt"]) for r in runs if r.get("milestone_1068")]
    ms_open = [float(r["milestone_1068"]["mcwf"]["P_emb_opt_joint"]) for r in runs if r.get("milestone_1068")]

    def stats_pack(vals: list[float]) -> dict:
        return {
            "n": len(vals),
            "mean": statistics.fmean(vals),
            "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min": min(vals),
            "max": max(vals),
            "values": vals,
        }

    out = {
        "n_seeds": len(runs),
        "run_ids": [r["run_id"] for r in runs],
        "rng_seeds": [r["rng_seed"] for r in runs],
        "total_evals": runs[0]["total_evals"],
        "n_shots_per_eval": runs[0]["n_shots_per_eval"],
        "stage1_900_closed_P_opt": stats_pack(closed_s1),
        "stage1_900_open_P_joint": stats_pack(open_s1),
        "stage2_2580_closed_P_opt": stats_pack(closed_s2),
        "stage2_2580_open_P_joint": stats_pack(open_s2),
        "stage2_2580_survival": stats_pack(surv_s2),
    }
    if ms_closed:
        out["milestone_1068_closed_P_opt"] = stats_pack(ms_closed)
        out["milestone_1068_open_P_joint"] = stats_pack(ms_open)
    return out


def main() -> None:
    if not RUNS_DIR.exists():
        raise FileNotFoundError(f"Missing {RUNS_DIR}")
    runs: dict[str, dict] = {}
    for p in sorted(RUNS_DIR.glob("*.json")):
        d = validate_run(p)
        runs[d["run_id"]] = d

    for required in ("k23_winknot_s1", "c5_winknot_s1"):
        if required not in runs:
            raise RuntimeError(f"Refusing to publish partial summary: missing required run '{required}'")

    groups = {
        "k23_winknot": [v for k, v in sorted(runs.items()) if k.startswith("k23_winknot_")],
        "k23_crab_matched": [v for k, v in sorted(runs.items()) if k.startswith("k23_crab_")],
        "c5_winknot": [v for k, v in sorted(runs.items()) if k.startswith("c5_winknot_")],
        "c5_crab_matched": [v for k, v in sorted(runs.items()) if k.startswith("c5_crab_")],
    }
    summary = {g: summarize_group(lst) for g, lst in groups.items() if lst}

    # Compact per-run metadata table (full trajectories & best_theta remain in m5c_runs/*.json
    # and in top-level k23 / c5 primary entries)
    run_index = {}
    for rid, d in sorted(runs.items()):
        run_index[rid] = {
            "topology": d["topology"],
            "basis_family": d["basis_family"],
            "rng_seed": d["rng_seed"],
            "total_evals": d["total_evals"],
            "n_shots_per_eval": d["n_shots_per_eval"],
            "stage1_fine_P_opt": d["stage1_B2"]["fine_P_opt"],
            "stage1_open_P_joint": d["stage1_B2"]["mcwf"]["P_emb_opt_joint"],
            "stage1_open_se": d["stage1_B2"]["mcwf"]["se_P_emb_opt_joint"],
            "milestone_1068_fine_P_opt": d.get("milestone_1068", {}).get("fine_P_opt"),
            "milestone_1068_open_P_joint": d.get("milestone_1068", {}).get("mcwf", {}).get("P_emb_opt_joint"),
            "stage2_fine_P_opt": d["stage2_B4"]["fine_P_opt"],
            "stage2_open_P_joint": d["stage2_B4"]["mcwf"]["P_emb_opt_joint"],
            "stage2_open_se": d["stage2_B4"]["mcwf"]["se_P_emb_opt_joint"],
            "stage2_survival": d["stage2_B4"]["mcwf"]["survival"],
            "stage2_final_alpha": d["stage2_B4"]["final_alpha"],
            "stage2_max_abs_delta_MHz": d["stage2_B4"]["max_abs_delta_MHz"],
            "wall_min": d["wall_min"],
            "source_file": f"m5c_runs/{rid}.json",
        }

    payload = {
        "stage": "m5c_winknot_closedloop",
        "pipeline_version": "v2_exact_r2",
        "damping_lut_isolated": True,
        "simulation_notice": runs["k23_winknot_s1"]["simulation_notice"],
        "k23": runs["k23_winknot_s1"],
        "c5": runs["c5_winknot_s1"],
        "budget_matched_summary": summary,
        "all_runs_index": run_index,
        "total_wall_min": round(sum(float(d["wall_min"]) for d in runs.values()), 2),
    }
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_PATH)
    print(f"Published validated {OUT_PATH} ({len(runs)} runs: {', '.join(sorted(runs))})")
    for g, s in summary.items():
        c2 = s["stage2_2580_closed_P_opt"]
        o2 = s["stage2_2580_open_P_joint"]
        print(
            f"  [{g:<18}] n={s['n_seeds']} | 2580 evals: closed={100*c2['mean']:.2f}%+-{100*c2['std']:.2f}% "
            f"| open={100*o2['mean']:.2f}%+-{100*o2['std']:.2f}%"
        )


if __name__ == "__main__":
    main()

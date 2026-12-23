#!/usr/bin/env python3
"""
scripts/revision_v2_exact/stamp_v2_fingerprints.py

Reads GPU recomputed audit values from `results/revision_v2_exact/_m1_fingerprint_audit.json`,
strictly verifies that all 26 existing Stage-1 (m1) `run_summary.json`, `full_mcwf.json`,
and `full_mcwf_shots.json` files numerically match their exact CSV pulses on disk (tol=1e-6),
and ONLY upon 100% pass stamps `pulse_csv_sha256`, `problem_sha256`, and `pipeline_version`
atomically into all 26 x 3 artifact files.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = REPO_ROOT / "results" / "revision_v2_exact"
AUDIT_JSON = RES_DIR / "_m1_fingerprint_audit.json"
DATA_V2 = Path(r"D:\Desktop\DATA\gadget-runs\runs_80S_v2_exact")
MCWF_DIR = DATA_V2 / "mcwf_main"


def atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    regime = audit["regime"]
    pipe_ver = audit["pipeline_version"]
    utc_now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    failures: list[str] = []
    verified_records = []

    for row in audit["rows"]:
        topo = row["topology"]
        rname = row["run_name"]
        csv_path = DATA_V2 / f"pulses_{topo}" / rname / "best_atom_detuning_MHz.csv"
        ppath = DATA_V2 / f"pulses_{topo}" / rname / "run_summary.json"
        mpath = MCWF_DIR / f"{topo}_{rname}_full_mcwf.json"
        spath = MCWF_DIR / f"{topo}_{rname}_full_mcwf_shots.json"

        py_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
        if py_sha != row["pulse_csv_sha256"]:
            failures.append(f"{topo}/{rname}: Julia vs Python SHA-256 mismatch")
            continue

        pdata = json.loads(ppath.read_text(encoding="utf-8"))
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        sdata = json.loads(spath.read_text(encoding="utf-8"))

        dfine = abs(float(pdata["fine_grid_P_emb_opt"]) - float(row["recomputed_fine_P_opt"]))
        dp0 = abs(float(mdata["P0_nojump"]) - float(row["recomputed_P0_nojump"]))
        dpost0 = abs(float(mdata["P_opt_nojump_post"]) - float(row["recomputed_P_opt_nojump_post"]))

        n_tot = int(sdata["n_shots_total"])
        n_surv = len(sdata["bitstrings_survived"])
        s_emp = n_surv / max(1, n_tot)
        s_mcwf = float(mdata["survival"])
        s_se_bound = max(0.02, 5.0 * math.sqrt(max(s_mcwf * (1.0 - s_mcwf), 1e-4) / max(1, n_tot)) + 3.0 * float(mdata["se_survival"]))
        ds = abs(s_emp - s_mcwf)

        if dfine > 1e-6 or dp0 > 1e-6 or dpost0 > 1e-6 or ds > s_se_bound or n_tot != 4096:
            failures.append(
                f"{topo}/{rname}: dfine={dfine:.2e}, dp0={dp0:.2e}, dpost0={dpost0:.2e}, |S_shots-S_mcwf|={ds:.4f} (bound {s_se_bound:.4f})"
            )
            continue

        verified_records.append((topo, rname, row, ppath, pdata, mpath, mdata, spath, sdata, dfine, dp0, dpost0))

    if failures:
        print("AUDIT FAILED — refusing to stamp mismatched runs:")
        for f in failures:
            print("  FAIL:", f)
        raise SystemExit(1)

    for topo, rname, row, ppath, pdata, mpath, mdata, spath, sdata, dfine, dp0, dpost0 in verified_records:
        stamp = {
            "pulse_csv_sha256": row["pulse_csv_sha256"],
            "problem_sha256": row["problem_sha256"],
            "pipeline_version": pipe_ver,
            "regime": regime,
            "fingerprint_verified_utc": utc_now,
        }
        pdata.update(stamp)
        mdata.update(stamp)
        sdata.update(stamp)
        sdata["topology"] = topo
        sdata["run_name"] = rname
        sdata["mode"] = row["mode"]
        sdata["T_max_us"] = row["T_max_us"]
        sdata["seed"] = mdata["seed"]
        sdata["n_cond_traj"] = mdata["n_cond_traj"]

        atomic_write_json(ppath, pdata)
        atomic_write_json(mpath, mdata)
        atomic_write_json(spath, sdata)
        print(
            f"  [VERIFIED & STAMPED] {topo:<3} {rname:<16} | sha={row['pulse_csv_sha256'][:12]} "
            f"| dfine={dfine:.1e} dp0={dp0:.1e} dpost0={dpost0:.1e}"
        )

    print(f"\nALL {len(verified_records)}/{len(audit['rows'])} STAGE-1 RUNS NUMERICALLY VERIFIED (tol<1e-6) AND SHA-256 STAMPED.")


if __name__ == "__main__":
    main()

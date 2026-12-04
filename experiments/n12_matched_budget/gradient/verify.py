"""Verify B's saved outputs without re-running the model or the optimizer."""

import csv
import hashlib
import json
import math
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "reports/n12-matched-budget-20261125"
OUT = RUN / "gradient"


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pulse(path):
    items = rows(path)
    assert len(items) == 301
    assert list(items[0]) == ["t", "omega_re", "omega_im", "delta"]
    return [tuple(map(float, row.values())) for row in items]


def data(name):
    return tomllib.loads((OUT / name).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    start_file = RUN / "input/start_pulse.csv"
    best_file = OUT / "best_pulse.csv"
    start, best = pulse(start_file), pulse(best_file)
    assert pulse(RUN / "lowdim/baseline_pulse.csv") == start
    assert best[0] == start[0] and best[-1] == start[-1]
    for row, original in zip(best, start):
        t, x, y, d = row
        assert t == original[0] and all(map(math.isfinite, row))
        assert math.hypot(x, y) <= 32 + 1e-12 and -40 <= d <= 45

    setup, summary, verified = map(data, ("setup.toml", "training_summary.toml", "verified.toml"))
    launch = json.loads((OUT / "launch.json").read_text(encoding="utf-8"))
    assert launch["exit"] == 0
    assert summary["active_elapsed"] <= 600 and summary["completed_fg"] > 0
    assert summary["all_completed_fg_no_truncation"] and setup["pair_count"] == 66
    assert setup["input_sha"]["start_pulse"] == digest(start_file)
    assert setup["input_sha"]["geometry"] == digest(ROOT / setup["geometry"])
    assert setup["lowdim_marker_sha"] == digest(RUN / "lowdim/FINISHED.txt")
    assert verified["inputs_and_backend_sources_unchanged"]
    assert verified["best_pulse_sha"] == digest(best_file)
    for path, checksum in setup["source_sha"].items():
        assert digest(ROOT / path) == checksum
    history = rows(OUT / "history.csv")
    expected_ids = list(range(1, summary["completed_fg"]+1))
    assert [int(r["evaluation"]) for r in history] == expected_ids
    assert sorted(p.name for p in OUT.glob("fg_*.jls")) == [f"fg_{i:03d}.jls" for i in expected_ids]
    assert float(history[0]["cost"]) == summary["initial_cost"]
    winner = min(history, key=lambda row: float(row["cost"]))
    assert int(winner["evaluation"]) == verified["best_fg"] == summary["best_fg"]
    assert float(winner["cost"]) == summary["best_cost"]
    for row in history:
        assert int(row["maxlinkdim"]) <= 64 and int(row["capped"]) == 0
        assert float(row["max_discarded"]) <= 1e-12 and abs(float(row["norm"])-1) <= 1e-10
        assert float(row["active_elapsed"]) <= summary["active_elapsed"]
    grad_check = rows(OUT / "short_gradient_check.csv")
    assert [r["direction"] for r in grad_check] == ["amplitude", "phase", "detuning"]
    for row in grad_check:
        fd = (float(row["plus"])-float(row["minus"])) / (2*float(row["epsilon"]))
        assert math.isclose(fd,float(row["fd"]),rel_tol=1e-12,abs_tol=1e-12)
        assert float(row["relative"]) <= 1e-4 and float(row["gate_error"]) <= 1e-13
    print("Verified saved B outputs, costs, budget, endpoints, input hashes and full-capacity diagnostics.")


if __name__ == "__main__":
    main()

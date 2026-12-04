"""Verify C's frozen output without evolving any state."""
import csv
import hashlib
import math
import tomllib
from pathlib import Path

from run import OUT, ROOT, RUN


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_toml(name):
    with (OUT / name).open("rb") as file:
        return tomllib.load(file)


def recompute(name):
    path = ROOT / "reports/n12-performance-job-20261112/input/geometry.tsv"
    rows = [line.split() for line in path.read_text().splitlines()]
    weights = {int(r[1]): int(r[2]) for r in rows if r[0] == "V"}
    edges = [tuple(map(int, r[1:])) for r in rows if r[0] == "E"]
    probs = read_csv(OUT / f"{name}_distribution.csv")
    assert [r["bitstring"] for r in probs] == [f"{n:012b}" for n in range(4096)]
    legal, cost, popt = [], [], -1
    for r in probs:
        bits, p = r["bitstring"], float(r["probability"])
        w = sum(weights[i] for i, b in enumerate(bits) if b == "1")
        c = sum(bits[i] == bits[j] == "1" for i, j in edges)
        assert p >= 0
        cost.append(p * (-w + 11*c))
        if c == 0:
            legal.append(p)
        if bits == "011000100101":
            assert w == 33 and c == 0
            popt = p
    assert abs(math.fsum(float(r["probability"]) for r in probs) - 1) < 1e-10 and popt >= 0
    return math.fsum(cost), popt, math.fsum(legal)


def main():
    summary = read_toml("summary.toml")
    assert "error" not in summary and summary["active_seconds"] <= 600
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha
               for p, sha in summary["source_hashes"].items())
    assert read_toml("fd_gate.toml")["pass"]
    gates = read_toml("fine_gate.toml")
    assert gates[str(round(.01 / summary["selected_dt"]))]["pass"]
    history = read_csv(OUT / "history.csv")
    assert [int(r["call_id"]) for r in history] == list(range(1, len(history) + 1))
    assert len(history) == sum(summary["completed"].values())
    best = next(r for r in history if int(r["call_id"]) == summary["best_call_id"])
    baseline = next(r for r in history if r["phase"] == "baseline_fg"
                    and float(r["dt"]) == summary["selected_dt"])
    relevant = [baseline, *(r for r in history if r["phase"] == "candidate_fg")]
    assert float(best["cost"]) == min(float(r["cost"]) for r in relevant) == summary["best_cost"]
    for name, r in (("baseline", baseline), ("best", best)):
        expected = [float(r[k]) for k in ("cost", "popt", "legal_rate")]
        assert all(abs(a-b) < 1e-10 for a, b in zip(recompute(name), expected, strict=True))
    cols = ("t", "omega_re", "omega_im", "delta")
    pulses = [[tuple(float(r[k]) for k in cols) for r in read_csv(p)] for p in
              (RUN / "input/start_pulse.csv", OUT / "baseline_pulse.csv", OUT / "best_pulse.csv")]
    assert all(len(p) == 301 for p in pulses) and pulses[0] == pulses[1]
    assert pulses[2][0] == pulses[0][0] and pulses[2][-1] == pulses[0][-1]
    assert [r[0] for r in pulses[2]] == [r[0] for r in pulses[0]]
    print("C output verified", len(history), "completed propagations", summary["completed_actual_fg"], "FG")


if __name__ == "__main__":
    main()

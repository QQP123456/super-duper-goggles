"""Validate completed search artifacts without evolving a quantum state."""
import csv
import hashlib
import math
import tomllib

from run import GEOMETRY, OUT, RUN


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pulse_rows(path):
    return [tuple(float(r[k]) for k in ("t", "omega_re", "omega_im", "delta"))
            for r in records(path)]


def geometry():
    tokens = [line.split() for line in GEOMETRY.read_text().splitlines()]
    weights = {int(t[1]): int(t[2]) for t in tokens if t[0] == "V"}
    edges = [tuple(map(int, t[1:])) for t in tokens if t[0] == "E"]
    return weights, edges


def score(path):
    weights, edges = geometry()
    rows = records(path)
    assert [r["bitstring"] for r in rows] == [f"{i:012b}" for i in range(4096)]
    legal = []
    contributions = []
    for r in rows:
        bits = r["bitstring"]
        w = sum(weights[i] for i, b in enumerate(bits) if b == "1")
        c = sum(bits[i] == bits[j] == "1" for i, j in edges)
        d = -w + 11*c
        p = float(r["probability"])
        assert p >= 0.0 and abs(p - abs(complex(float(r["real"]), float(r["imag"])))**2) < 1e-12
        assert (w, c, d) == tuple(int(r[k]) for k in ("weight", "conflicts", "cost"))
        contributions.append(p * d)
        if not c:
            legal.append((p, bits, w))
    opt = [(p, b) for p, b, w in legal if w >= 33]
    assert len(opt) == 1 and opt[0][1] == "011000100101" and len(legal) == 155
    assert abs(math.fsum(float(r["probability"]) for r in rows) - 1) < 1e-6
    leader = max(legal)
    return dict(cost=math.fsum(contributions), popt=opt[0][0],
                legal_rate=math.fsum(p for p, _, _ in legal), legal_leader=leader[1],
                leader_probability=leader[0], leader_weight=leader[2])


def check_formula(x, pulse):
    a, start, finish, bend = x
    assert len(pulse) == 301
    for i, (t, re, im, delta) in enumerate(pulse):
        fraction = t / 3
        assert abs(t - i / 100) <= 1e-12 and im == 0
        assert abs(re - a * math.sin(math.pi * fraction)**2) <= 1e-12
        assert abs(delta - (start - (start + finish)
                             * (fraction + bend * fraction * (1 - fraction)))) <= 1e-12


def main():
    assert (OUT / "FINISHED.txt").read_text().strip() == "SUCCESS exit=0"
    summary = tomllib.loads((OUT / "summary.toml").read_text())
    identity = tomllib.loads((OUT / "identity.toml").read_text())
    start = RUN / "input/start_pulse.csv"
    assert hashlib.sha256(start.read_bytes()).hexdigest() == identity["source_sha256"]
    assert max(identity["max_abs_re_im_delta"]) <= 1e-12
    assert pulse_rows(start) == pulse_rows(OUT / "baseline_pulse.csv")
    check_formula(summary["best_parameters"], pulse_rows(OUT / "best_pulse.csv"))
    trials = records(OUT / "evaluations.csv")
    assert [int(t["id"]) for t in trials] == list(range(1 + summary["completed_candidate_evaluations"]))
    times = [float(t["active_elapsed_s"]) for t in trials]
    assert times == sorted(times) and times[-1] <= 600
    assert summary["started_candidate_evaluations"] - len(trials) + 1 == summary["incomplete_candidate_evaluations"]
    incumbent = trials[0]
    updates = 0
    for t in trials[1:]:
        better = float(t["cost"]) < float(incumbent["cost"]) - 1e-8
        assert (t["best_update"] == "true") == better
        if better:
            incumbent = t
            updates += 1
    assert int(incumbent["id"]) == summary["best_id"] and updates == summary["best_updates"]
    for name in ("baseline", "best"):
        for key, value in score(OUT / f"{name}_distribution.csv").items():
            original = summary[name][key]
            assert (value == original if isinstance(value, str) else abs(value - original) < 1e-10)
    print(f"Verified {len(trials)} search rows including baseline, two 4096-row distributions, "
          "and byte-verified shared pulse identity.")


if __name__ == "__main__":
    main()

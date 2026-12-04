"""Verify the frozen inputs and score distributions on all original bitstrings."""
import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

from run import OUT, ROOT

JOB = ROOT / "reports/n12-performance-job-20261112"
ARCHIVE = (
    Path("D:/Desktop/DATA/GRAPE/reference-archive-20261116")
    / "independent_reference_n12/input"
)
C6 = 5517711.009961534
PENALTY = 11
N = 12
OPT = "011000100101"
INPUTS = [
    JOB / "input/geometry.tsv",
    JOB / "presentation/lift_run/kernel.coords.tsv",
    JOB / "evaluation/geometry.csv",
    JOB / "evaluation/edges.csv",
    JOB / "train/best_pulse.csv",
    JOB / "evaluation/best_mps_dt0005_probabilities.csv",
    JOB / "evaluation/best_mps_dt001_probabilities.csv",
    JOB / "source/exp/recovery_mps_backend.jl",
    JOB / "source/MPS-UDG-Framework/mps_grape_core.jl",
    ARCHIVE / "model.json",
    ARCHIVE / "optimized_pulse.csv",
    JOB / "presentation/kernel_original_mapping.csv",
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_csv(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def inputs():
    lines = [line.split() for line in INPUTS[0].read_text().splitlines()]
    attrs = {row[0]: row[1] for row in lines if row[0] not in ("V", "E")}
    vertices = [tuple(map(int, row[1:])) for row in lines if row[0] == "V"]
    edges = {tuple(map(int, row[1:])) for row in lines if row[0] == "E"}
    scale, rb = float(attrs["SCALE"]), int(attrs["RB"])
    assert attrs["LABEL"] == "n050_d16_010" and int(attrs["N"]) == N
    assert [row[0] for row in vertices] == list(range(N))
    raw = [(x, y) for _, _, x, y in vertices]
    atoms = [(x * scale, y * scale) for x, y in raw]
    weights = [w for _, w, _, _ in vertices]
    coords = [line.split() for line in INPUTS[1].read_text().splitlines() if not line.startswith("#")]
    assert len(coords) == N
    for (i, original, x, y, w), (j, weight, a, b), mapping in zip(
        coords, vertices, read_csv(INPUTS[11]), strict=True
    ):
        assert int(i) == j == int(mapping["kernel_0based"])
        assert int(original) == int(mapping["original_0based"])
        assert float(x) == a and float(y) == b
        assert int(w) == int(mapping["original_weight"]) and weight == int(mapping["kernel_weight"])
    for row, (x, y), w in zip(read_csv(INPUTS[2]), atoms, weights, strict=True):
        assert int(row["weight"]) == w
        assert math.dist((float(row["x"]), float(row["y"])), (x, y)) < 1e-12
    assert edges == {(int(r["i"]), int(r["j"])) for r in read_csv(INPUTS[3])}
    model = json.loads(INPUTS[9].read_text())
    assert model["c6"] == C6 and model["penalty"] == PENALTY
    assert model["bit_order"] == "vertex0 leftmost; 0=ground,1=rydberg"
    assert model["delta_convention"] == "+n" and model["duration_us"] == 3
    assert weights == model["weights"] and edges == set(map(tuple, model["edges"]))
    assert max(math.dist(a, b) for a, b in zip(atoms, model["positions_um"], strict=True)) < 1e-12
    assert f"const C6={C6}" in INPUTS[7].read_text(encoding="utf-8")
    assert "Node controls interpolate linearly; Strang evolution uses interval midpoints" in INPUTS[8].read_text(encoding="utf-8")
    pulse = read_csv(INPUTS[4])
    archived = read_csv(INPUTS[10])
    assert len(pulse) == len(archived) == 301
    keys = ("t", "omega_re", "omega_im", "delta")
    pulse_difference = max(
        abs(float(a[k]) - float(b[k]))
        for a, b in zip(pulse, archived, strict=True) for k in keys
    )
    assert pulse_difference < 1e-12
    assert all(abs(float(row["t"]) - i * .01) < 1e-12 for i, row in enumerate(pulse))
    pairs = []
    radius = scale * rb
    for i, j in itertools.combinations(range(N), 2):
        dist2 = sum((a - b) ** 2 for a, b in zip(raw[i], raw[j], strict=True))
        distance = math.dist(atoms[i], atoms[j])
        edge = (i, j) in edges
        assert edge == (dist2 <= rb ** 2) == (distance <= radius)
        pairs.append((i, j, distance, C6 / distance ** 6, edge))
    assert len(pairs) == 66 and len(edges) == 21
    state_info = {}
    for k in range(2 ** N):
        bits = f"{k:0{N}b}"
        w = sum(weight for weight, bit in zip(weights, bits, strict=True) if bit == "1")
        violations = sum(bits[i] == bits[j] == "1" for i, j in edges)
        state_info[bits] = (w, violations, -w + PENALTY * violations)
    assert [bits for bits, (w, v, _) in state_info.items() if not v and w >= 33] == [OPT]
    assert min(row[2] for row in state_info.values()) == -33
    mps = {}
    for label, path in zip(("mps_fine", "mps_coarse"), INPUTS[5:7], strict=True):
        rows = read_csv(path)
        assert len(rows) == len(state_info)
        for row in rows:
            w, v, c = state_info[row["bitstring"]]
            assert (int(row["weight"]), row["independent"] == "true", float(row["cost"])) == (w, not v, c)
        mps[label] = {r["bitstring"]: float(r["probability"]) for r in rows}
        assert mps[label].keys() == state_info.keys()
        assert abs(math.fsum(mps[label].values()) - 1) < 1e-8
    write_csv("pair_reference.csv", ("i", "j", "distance_um", "V_rad_us", "edge"), pairs)
    save("input_check.json", {
        "N": N, "label": attrs["LABEL"], "coordinates_um": atoms, "weights": weights,
        "scale": scale, "raw_radius": rb, "radius_um": radius,
        "max_edge_um": max(p[2] for p in pairs if p[4]),
        "min_nonedge_um": min(p[2] for p in pairs if not p[4]),
        "min_pair_um": min(p[2] for p in pairs), "C6": C6,
        "pulse_nodes": len(pulse), "archive_pulse_max_abs_diff": pulse_difference,
        "enumerated_independent_sets": sum(v == 0 for _, v, _ in state_info.values()),
        "unique_optimal_bitstring": OPT, "optimal_weight": 33, "min_cost": -33,
    })
    return state_info, mps, pairs


def summarize(state_info, probs, bases, rhs_checks):
    metrics = {}
    for name, p in probs.items():
        total = math.fsum(p.values())
        assert all(math.isfinite(x) and x >= 0 for x in p.values())
        assert abs(total - 1.0) < 1e-6
        metrics[name] = {
            "sum_probability": total,
            "cost": math.fsum(p[b] * c for b, (_, _, c) in state_info.items()),
            "legal_rate": math.fsum(p[b] for b, (_, v, _) in state_info.items() if not v),
            "popt": p[OPT],
        }
    comparisons = {}
    pairs = [
        ("mps_coarse", "mps_fine"),
        ("full", "mps_fine"),
        ("blockade", "full"),
        ("blockade", "mps_fine"),
        ("full_tight", "full"),
        ("blockade_tight", "blockade"),
        ("blockade", "full_conditioned"),
    ]
    for a, b in pairs:
        if not {a, b} <= probs.keys():
            continue
        diff = {s: probs[a][s] - probs[b][s] for s in state_info}
        worst = max(diff, key=lambda s: abs(diff[s]))
        comparisons[f"{a}_minus_{b}"] = {
            "max_abs_delta_p": abs(diff[worst]), "worst_bitstring": worst,
            "total_variation": math.fsum(map(abs, diff.values())) / 2,
            **{f"delta_{k}": metrics[a][k] - metrics[b][k] for k in ("cost", "legal_rate", "popt")},
        }
    evidence = {
        "metrics": metrics,
        "comparisons": comparisons,
        "native_basis_dimensions": {k: len(v) for k, v in bases.items()},
        "rhs_pair_checks": rhs_checks,
    }
    if "blockade" in bases:
        evidence["removed_states"] = len(state_info) - len(bases["blockade"])
        if "full" in probs:
            evidence["removed_full_probability"] = math.fsum(
                p for b, p in probs["full"].items() if b not in bases["blockade"]
            )
    save("metrics.json", evidence)
    return metrics


def main(mode):
    assert mode in ("before", "after")
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in INPUTS}
    if mode == "before":
        save("input_sha256_before.json", hashes)
    else:
        save("input_sha256_after.json", hashes)
        assert hashes == json.loads((OUT / "input_sha256_before.json").read_text())
    state_info, probs, pairs = inputs()
    bases = {}
    rhs_checks = {}
    if mode == "after":
        last_line = (OUT / "replay.log").read_text(encoding="utf-8", errors="replace").splitlines()[-1]
        assert last_line.startswith("exit=0 "), last_line
    modes = ("full", "blockade", "full_tight", "blockade_tight") if mode == "after" else ()
    for name in modes:
        path = OUT / f"{name}_state.csv"
        rows = read_csv(path)
        basis = {r["bitstring"]: int(r["basis_index"]) for r in rows}
        assert list(basis.values()) == list(range(1, len(rows) + 1))
        assert len(basis) == len(rows) and all(b in state_info for b in basis)
        assert set(basis) == {b for b, (_, v, _) in state_info.items() if name.startswith("full") or not v}
        for row in rows:
            b = row["bitstring"]
            assert int(row["native_mask"]) == int(b[::-1], 2)
        p = dict.fromkeys(state_info, 0.0)
        p.update({r["bitstring"]: abs(complex(float(r["real"]), float(r["imag"]))) ** 2 for r in rows})
        probs[name], bases[name] = p, basis
        native_pairs = read_csv(OUT / f"{name}_rhs_pairs.csv")
        ref = {(i, j): v for i, j, _, v, edge in pairs if name.startswith("full") or not edge}
        actual = {(int(r["i"]), int(r["j"])): float(r["actual_V"]) for r in native_pairs}
        assert actual.keys() == ref.keys() and len(actual) == len(native_pairs)
        max_diff = max(abs(actual[k] - ref[k]) for k in ref)
        assert max_diff < 1e-9
        rhs_checks[name] = {"count": len(actual), "max_abs_error_rad_us": max_diff}
    if "full" in probs and "blockade" in probs:
        kept = bases["blockade"]
        mass = math.fsum(probs["full"][b] for b in kept)
        probs["full_conditioned"] = {b: p / mass if b in kept else 0.0 for b, p in probs["full"].items()}
        write_csv(
            "removed_states.csv", ("bitstring", "weight", "violated_edges", "cost", "full_probability"),
            ((b, *info, probs["full"][b]) for b, info in state_info.items() if b not in kept),
        )
    if "full" in probs or "blockade" in probs:
        write_csv(
            "distributions.csv", ("bitstring", "weight", "violated_edges", "cost", *probs),
            ((b, *info, *(p[b] for p in probs.values())) for b, info in state_info.items()),
        )
    print(json.dumps(summarize(state_info, probs, bases, rhs_checks), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])

"""Independently score the saved distributions and check search provenance."""
import csv
import itertools
import json
import math
import tomllib

from run import GEOMETRY, REPORT


def rows(name):
    with (REPORT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def certificate():
    tokens = [line.split() for line in GEOMETRY.read_text().splitlines()]
    vertices = [tuple(map(int, row[1:])) for row in tokens if row[0] == "V"]
    edges = [tuple(map(int, row[1:])) for row in tokens if row[0] == "E"]
    assert [i for i, *_ in vertices] == list(range(12))
    result = {}
    for mask in range(4096):
        b = f"{mask:012b}"
        weight = sum(w for i, w, _, _ in vertices if b[i] == "1")
        conflicts = sum(b[i] == b[j] == "1" for i, j in edges)
        result[b] = weight, conflicts, -weight + 11 * conflicts
    optimal = [b for b, (w, c, _) in result.items() if not c and w >= 33]
    assert optimal == ["011000100101"] and min(r[2] for r in result.values()) == -33
    return result, optimal[0]


def evaluate_distributions(meta, optimal):
    distributions = {}
    models = ("global_initial", "global_final", "local_tutorial", "local_transfer")
    scores = {}
    for model in models:
        dist = {}
        for r in rows(f"{model}_distribution.csv"):
            b = r["bitstring"]
            assert b not in dist
            assert tuple(int(r[k]) for k in ("weight", "conflicts", "cost")) == meta[b]
            p = float(r["probability"])
            assert abs(abs(complex(float(r["real"]), float(r["imag"]))) ** 2 - p) < 1e-12
            dist[b] = p
        assert dist.keys() == meta.keys()
        assert abs(math.fsum(dist.values()) - 1) < 1e-6
        legal = {b: p for b, p in dist.items() if meta[b][1] == 0}
        if model == "local_tutorial":
            assert all(p == 0.0 for b, p in dist.items() if b not in legal)
        top = max(legal, key=legal.get)
        scores[model] = {
            "cost": math.fsum(p * meta[b][2] for b, p in dist.items()),
            "legal_rate": math.fsum(legal.values()), "popt": dist[optimal],
            "legal_leader": top, "leader_weight": meta[top][0], "leader_probability": legal[top],
        }
        distributions[model] = dist
    differences = {}
    for a, b in (("global_final", "global_initial"), ("local_transfer", "local_tutorial")):
        diff = [abs(distributions[a][s] - distributions[b][s]) for s in meta]
        differences[f"{a}_vs_{b}"] = {
            "tv": math.fsum(diff) / 2, "max_abs_delta_p": max(diff),
            **{f"delta_{k}": scores[a][k] - scores[b][k] for k in ("cost", "legal_rate", "popt")},
        }
    return scores, differences


def verify_wave(name, x):
    amp, start_mag, finish, bend = x
    wave = rows(f"{name}_waveform.csv")
    assert len(wave) == 601
    for i, r in enumerate(wave):
        t = float(r["t_us"])
        s = t / 3
        assert abs(t - i * .005) < 1e-12
        assert abs(float(r["omega_re"]) - amp * math.sin(math.pi * s) ** 2) < 1e-12
        assert float(r["omega_im"]) == 0
        assert abs(float(r["delta_bloqade"]) + start_mag -
                   (start_mag + finish) * (s + bend * s * (1 - s))) < 1e-12


def verify_local_wave(meta):
    weights = [meta["0" * i + "1" + "0" * (11 - i)][0] for i in range(12)]
    wave = rows("local_qaa_waveform.csv")
    amp = 2 * math.pi * 4
    assert len(wave) == 601
    for i, r in enumerate(wave):
        t = float(r["t_us"])
        s = t / 3
        assert abs(t - i * .005) < 1e-12
        assert abs(float(r["omega_re"]) - amp * math.sin(math.pi * s) ** 2) < 1e-12
        assert float(r["omega_im"]) == 0
        for j, w in enumerate(weights):
            expected = 3 * amp * w / max(weights) * (2 * s - 1)
            assert abs(float(r[f"delta_bloqade_{j}"]) - expected) < 1e-12


def verify_pairs():
    tokens = [line.split() for line in GEOMETRY.read_text().splitlines()]
    params = {r[0]: r[1] for r in tokens if r[0] not in ("V", "E")}
    scale = float(params["SCALE"])
    radius = int(params["RB"]) * scale
    positions = {int(r[1]): (int(r[3]) * scale, int(r[4]) * scale) for r in tokens if r[0] == "V"}
    edges = {tuple(map(int, r[1:])) for r in tokens if r[0] == "E"}
    distances = {(i, j): math.dist(positions[i], positions[j])
                 for i, j in itertools.combinations(positions, 2)}
    assert {key for key, distance in distances.items() if distance <= radius} == edges
    actual = {}
    for r in rows("pair_check.csv"):
        key = (int(r["i"]), int(r["j"]))
        assert key not in actual
        assert abs(float(r["distance_um"]) - distances[key]) < 1e-12
        actual[key] = float(r["measured_V"])
    assert actual.keys() == distances.keys() and len(actual) == 66
    pair_error = max(abs(actual[key] - 5517711.009961534 / d**6) for key, d in distances.items())
    assert pair_error < 1e-9
    return pair_error


def main():
    with (REPORT / "summary.toml").open("rb") as f:
        run = tomllib.load(f)
    with (REPORT / "budget.toml").open("rb") as f:
        budget = tomllib.load(f)
    before = json.loads((REPORT / "sha256_before.json").read_text())
    after = json.loads((REPORT / "sha256_after.json").read_text())
    assert before == after
    assert "exit=0 " in (REPORT / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()[-1]
    meta, optimal = certificate()
    scores, differences = evaluate_distributions(meta, optimal)
    history = rows("evaluations.csv")
    assert len(history) == run["total_evolutions"] == run["search_evals"] + 5
    assert run["search_evals"] <= budget["max_search_evals"]
    assert run["search_wall_seconds"] <= budget["search_seconds"]
    assert [int(r["id"]) for r in history] == list(range(1, len(history) + 1))
    candidates = [r for r in history if r["phase"] in ("pilot_search_tolerance", "global_search")]
    best = min(candidates, key=lambda r: float(r["cost"]))
    assert int(best["id"]) == run["selected_id"]
    keys = ("omega_peak", "delta_start_mag", "delta_finish", "bend")
    assert [float(best[k]) for k in keys] == run["selected_parameters"]
    distinct = {}
    near_repeats = {}
    for candidate in candidates:
        key = tuple(round(float(candidate[k]), 12) for k in keys)
        previous = distinct.setdefault(key, int(candidate["id"]))
        if previous != int(candidate["id"]):
            near_repeats[candidate["id"]] = previous
    verify_wave("global_initial", run["start_parameters"])
    verify_wave("global_final", run["selected_parameters"])
    verify_local_wave(meta)
    assert run["replay_tv"] < 1e-4 and run["replay_cost_difference"] < 1e-3
    pair_error = verify_pairs()
    result = {
        "scores": scores, "differences": differences, "pair_max_abs_error": pair_error,
        "search_points_distinct_at_12_decimal_places_including_initial": len(distinct),
        "near_repeat_ids": near_repeats,
    }
    (REPORT / "verified_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

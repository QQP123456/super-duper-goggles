"""Validate strict Bloqade replays and render the N12 comparison."""

import argparse
import csv
import hashlib
import json
import tomllib
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


REPO = Path(__file__).resolve().parents[2]
N12 = REPO / "reports/n12-performance-job-20261112"
EXPERIMENT = REPO / "reports/n12-matched-budget-20261125"
METHODS = ("Shared start", "Four-parameter search", "MPS–GRAPE (300 steps)", "Full-state GRAPE")
OPTIMUM = "011000100101"
SHOTS = 100
COLORS = ("#626c80", "#bd581d", "#1766a1", "#6847a5")
DENSITY_CMAP = LinearSegmentedColormap.from_list("green_yellow_orange", ["#146642", "#f4db45", "#e87924"])


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def graph():
    geometry = sorted(csv_rows(N12 / "evaluation/geometry.csv"),
                      key=lambda row: int(row["vertex"]))
    assert [int(row["vertex"]) for row in geometry] == list(range(12))
    points = np.array([[float(row["x"]), float(row["y"])] for row in geometry])
    weights = np.array([int(row["weight"]) for row in geometry])
    rows = [line.split() for line in (N12 / "input/geometry.tsv").read_text().splitlines()]
    scale = next(float(row[1]) for row in rows if row[0] == "SCALE")
    vertices = np.array([[int(value) for value in row[1:]] for row in rows if row[0] == "V"])
    assert np.array_equal(vertices[:, 0], np.arange(12))
    assert np.array_equal(vertices[:, 1], weights)
    assert np.allclose(vertices[:, 2:] * scale, points, atol=1e-12, rtol=0)
    edges = np.array([[int(i) for i in row[1:]] for row in rows if row[0] == "E"])
    assert edges.shape == (21, 2) and edges.min() == 0 and edges.max() == 11
    return points, weights, edges


def score(path, graph_weights, edges):
    rows = csv_rows(path)
    # Require all basis states, including zero probabilities, in the original graph bit order.
    recorded = {row["bitstring"]: row for row in rows}
    states = ["".join(state) for state in product("01", repeat=12)]
    if len(rows) != 4096 or recorded.keys() != set(states):
        raise ValueError(f"Expected all 4096 original-order bitstrings: {path}")
    p = np.array([float(recorded[state]["probability"]) for state in states])
    if not (np.isfinite(p).all() and p.min() >= 0 and abs(p.sum() - 1) <= 1e-8):
        raise ValueError(f"Invalid probabilities or norm: {path}")
    bits = np.array([list(state) for state in states], dtype=int)
    weights = bits @ graph_weights
    conflicts = (bits[:, edges[:, 0]] * bits[:, edges[:, 1]]).sum(axis=1)
    legal = conflicts == 0
    optimum = states.index(OPTIMUM)
    assert [states[i] for i in np.flatnonzero(legal & (weights == weights[legal].max()))] == [OPTIMUM]
    costs = -weights + 11 * conflicts
    assert costs.min() == -33
    if "cost" in rows[0]:
        assert np.array_equal(costs, [float(recorded[state]["cost"]) for state in states])
    if "real" in rows[0] and "imag" in rows[0]:
        amplitude = np.array([complex(float(recorded[state]["real"]), float(recorded[state]["imag"]))
                              for state in states])
        assert np.max(np.abs(np.abs(amplitude)**2 - p)) <= 1e-12
    ranks = sorted(range(len(p)), key=lambda i: (-p[i], states[i]))
    density = p @ bits
    assert np.isclose(density.sum(), p @ bits.sum(axis=1), atol=1e-12)
    assert np.all((density >= 0) & (density <= 1 + 1e-8))
    # Each shot is an independent draw. Report the best legal weight, using 0 if none are legal.
    threshold = {}
    masses = {w: float(p[legal & (weights >= w)].sum()) for w in range(1, 34)}
    for shots in (10, SHOTS):
        threshold[shots] = {
            w: float(-np.expm1(shots * np.log1p(-mass))) if mass < 1 else 1.0
            for w, mass in masses.items()
        }
    return {
        "cost": float(p @ costs), "legal": float(p[legal].sum()), "popt": float(p[optimum]),
        "optimum_rank": ranks.index(optimum) + 1, "norm_squared": float(p.sum()),
        "density": density.tolist(), "threshold_hits": threshold,
        "expected_best_legal_weight_in_10": sum(threshold[10].values()),
        "expected_best_legal_weight_in_100": sum(threshold[SHOTS].values()),
        "top10": [
            {"bitstring": states[i], "weight": int(weights[i]), "probability": float(p[i]),
             "independent": bool(legal[i])} for i in ranks[:10]
        ],
    }


def pulse(path):
    rows = csv_rows(path)
    data = np.array([[float(row[key]) for key in ("t", "omega_re", "omega_im", "delta")]
                     for row in rows])
    if data.shape != (301, 4) or not np.allclose(data[:, 0], np.linspace(0, 3, 301), atol=1e-12, rtol=0):
        raise ValueError(f"Expected 301 pulse nodes on [0, 3] µs: {path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite pulse: {path}")
    if (np.hypot(data[:, 1], data[:, 2]).max() > 32 + 1e-12
            or data[:, 3].min() < -40 - 1e-12 or data[:, 3].max() > 45 + 1e-12):
        raise ValueError(f"Pulse outside shared physical bounds: {path}")
    return data


def training_records(include_vector):
    lowdim = EXPERIMENT / "lowdim"
    gradient = EXPERIMENT / "gradient"
    with (lowdim / "summary.toml").open("rb") as stream:
        a = tomllib.load(stream)
    with (gradient / "training_summary.toml").open("rb") as stream:
        b = tomllib.load(stream)
    a_rows = csv_rows(lowdim / "evaluations.csv")
    b_rows = csv_rows(gradient / "history.csv")
    assert len(a_rows) == a["baseline_evaluations"] + a["completed_candidate_evaluations"]
    assert len(b_rows) == b["completed_fg"] and b["all_completed_fg_no_truncation"]
    traces = [[(float(row["active_elapsed_s"]), float(row["cost"])) for row in a_rows],
              [(float(row["active_elapsed"]), float(row["cost"])) for row in b_rows]]
    assert all(0 <= elapsed <= 600 for trace in traces for elapsed, _ in trace)
    counts = [
        f'A: {len(a_rows)} completed scores · {a["best_updates"]} improvements · {a["stop_reason"]}',
        f'B: {len(b_rows)} completed FG · {b["accepted_iterations"]} updates · {b["stop_reason"]}',
        f'Training-grid scores at the shared start: A {traces[0][0][1]:.3f}, B {traces[1][0][1]:.3f}.',
    ]
    if include_vector:
        vector = EXPERIMENT / "vector"
        with (vector / "summary.toml").open("rb") as stream:
            c = tomllib.load(stream)
        c_rows = [row for row in csv_rows(vector / "history.csv")
                  if row["phase"] in ("baseline_fg", "candidate_fg") and float(row["dt"]) == c["selected_dt"]]
        assert c_rows and all(0 <= float(row["active_elapsed"]) <= 600 for row in c_rows)
        traces.append([(float(row["active_elapsed"]), float(row["cost"])) for row in c_rows])
        counts.insert(2, f'C: {c["completed_actual_fg"]} completed FG · {c["accepted_iterations"]} updates · {c["stop_reason"]}')
    return traces, counts


def density_figure(points, edges, scores, labels, out):
    rows = 2 if len(scores) == 4 else 1
    cols = 2 if rows == 2 else len(scores)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols + .8, 4.8 * rows),
                             sharex=True, sharey=True, layout="constrained")
    flat = np.atleast_1d(axes).ravel()
    for ax, result, label in zip(flat, scores, labels):
        for i, j in edges:
            ax.plot(points[[i, j], 0], points[[i, j], 1], color="#c8cfda", lw=1.1, zorder=1)
        dots = ax.scatter(*points.T, c=result["density"], vmin=0, vmax=1, cmap=DENSITY_CMAP,
                          s=320, edgecolors="#263141", lw=0.8, zorder=2)
        for (x, y), (i, p) in zip(points, enumerate(result["density"])):
            ax.annotate(f"{i}", (x, y), xytext=(0, 0), textcoords="offset points",
                        ha="center", va="center", weight="bold",
                        color="black" if p > .22 else "white")
            ax.annotate(f"{p:.2f}", (x, y), xytext=(0, -13), textcoords="offset points",
                        ha="center", va="top", color="#242f40", fontsize=8)
        ax.set(title=label, xlabel="x (µm)", ylabel="y (µm)", aspect="equal")
        ax.margins(.15)
    fig.colorbar(dots, ax=list(flat), label="Rydberg excitation probability", ticks=np.linspace(0, 1, 6))
    fig.suptitle("N12 • site-resolved Rydberg density at T = 3 µs", fontweight="bold")
    fig.savefig(out, dpi=180)
    plt.close(fig)


def comparison_figure(pulses, scores, histories, counts, out):
    fig, axes = plt.subplots(3, 2, figsize=(21, 12), gridspec_kw={"width_ratios": (1, 2.1)},
                             layout="constrained")
    for row, title in enumerate(("In-phase drive Ωre", "Quadrature drive Ωim", "Detuning +Δ")):
        ax = axes[row, 0]
        for i, data in enumerate(pulses):
            ax.plot(data[:, 0], data[:, row + 1], "--" if i == 0 else "-", lw=1.7,
                    color=COLORS[i], label=METHODS[i])
        ax.set(title=title, xlabel="Time (µs)", ylabel="rad/µs")
        ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=9)
    history_ax = axes[0, 1]
    for i, history in enumerate(histories, start=1):
        if history:
            history_ax.plot(*np.asarray(history).T, marker=".", color=COLORS[i], label=METHODS[i])
    history_ax.axhline(-33, color="#7b4bb4", ls=":", label="Classical exact −33")
    history_ax.set(title="Recorded search costs on each training propagator",
                   xlabel="Elapsed search time (s)", ylabel="Expected cost", xlim=(0, 610))
    history_ax.grid(alpha=.18)
    history_ax.legend(fontsize=9)
    top_container = axes[1, 1]
    top_container.axis("off")
    limit = max(score["top10"][0]["probability"] for score in scores[1:]) * 100
    for i, score in enumerate(scores[1:]):
        slot = 1 / (len(scores) - 1)
        top_ax = top_container.inset_axes([slot * (i + .4), .11, slot * .56, .78])
        states = score["top10"]
        for rank, state in enumerate(states):
            p = 100 * state["probability"]
            top_ax.barh(rank, p, color="#268069" if state["independent"] else "#bb5b31")
            top_ax.text(p + limit * .02, rank, f"{p:.2f}%", va="center", fontsize=8)
        top_ax.set_yticks(np.arange(len(states)),
                         [f'{s["bitstring"]} W{s["weight"]} {"L" if s["independent"] else "X"}' for s in states],
                         fontfamily="monospace", fontsize=8)
        for tick, state in zip(top_ax.get_yticklabels(), states):
            if state["bitstring"] == OPTIMUM:
                tick.set_fontweight("bold")
        top_ax.set(title=("Four-parameter", "MPS–GRAPE (300 steps)", "Full-state GRAPE")[i], xlim=(0, limit * 1.25),
                   xlabel="Raw probability (%)")
        top_ax.invert_yaxis()
    summary = axes[2, 1]
    summary.axis("off")
    summary.set_title("Common strict full-space replay • L legal, X conflict • bold exact MWIS", loc="left")
    lines = [f"Exact MWIS {OPTIMUM} · W=33 · 12 vertices · all 66 finite interactions",
             f"{'Method':26s} {'Cost':>9s} {'Legal':>9s} {'Popt':>9s} {'E[best W]':>11s}"]
    for label, score in zip(METHODS, scores):
        lines.append(f"{label:26s} {score['cost']:9.3f} {score['legal']:9.2%} "
                     f"{score['popt']:9.2%} {score['expected_best_legal_weight_in_10']:11.5f}")
    lines += ["E[best W] uses 10 independent draws from the exact distribution.",
              "The threshold CSV includes 10- and 100-draw probabilities.", *counts]
    summary.text(0, .93, "\n".join(lines), va="top", family="monospace", fontsize=10, linespacing=1.65)
    fig.suptitle("N12 • matched starting pulse and 600 s search allowance", fontweight="bold", fontsize=16)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview-density", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    points, weights, edges = graph()
    if args.preview_density:
        archive = REPO / "reports/n12-bloqade-native-opt-20261124"
        previous = [score(N12 / "evaluation/best_mps_dt0005_probabilities.csv", weights, edges),
                    score(archive / "global_final_distribution.csv", weights, edges)]
        density_figure(points, edges, previous, ["MPS–GRAPE optimized pulse", "Bloqade optimized pulse"],
                       args.output / "N12_MPS_BLOQADE_RYDBERG_DENSITY.png")
        return
    names = ("start", "lowdim", "gradient")
    inputs = ("input/start_pulse.csv", "lowdim/best_pulse.csv", "gradient/best_pulse.csv")
    include_vector = (args.judge / "vector_distribution.csv").is_file()
    histories, counts = training_records(include_vector)
    if include_vector:
        names += ("vector",)
        inputs += ("vector/best_pulse.csv",)
    scores = []
    for name, path in zip(names, inputs):
        result = score(args.judge / f"{name}_distribution.csv", weights, edges)
        with (args.judge / f"{name}_score.toml").open("rb") as stream:
            recorded = tomllib.load(stream)
        assert recorded["pulse_sha256"] == hashlib.sha256((EXPERIMENT / path).read_bytes()).hexdigest()
        assert recorded["basis"] == 4096
        for field, label in (("cost", "cost"), ("legal", "legal_rate"), ("popt", "popt")):
            assert abs(result[field] - recorded[label]) <= 1e-10
        scores.append(result)
    pulses = [pulse(EXPERIMENT / path) for path in inputs]
    (args.output / "METRICS.json").write_text(json.dumps(dict(zip(names, scores)), indent=2) + "\n", encoding="utf-8")
    with (args.output / "rydberg_density.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(("vertex", "weight", "x_um", "y_um", *names))
        for i, (x, y) in enumerate(points):
            writer.writerow((i, weights[i], x, y, *(s["density"][i] for s in scores)))
    with (args.output / "shot_thresholds.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(("minimum_legal_weight", "independent_shots", *names))
        for shots in (10, SHOTS):
            for w in range(1, 34):
                writer.writerow((w, shots, *(s["threshold_hits"][shots][w] for s in scores)))
    density_figure(points, edges, scores, METHODS[:len(scores)], args.output / "N12_RYDBERG_DENSITY.png")
    comparison_figure(pulses, scores, histories, counts, args.output / "N12_MATCHED_BUDGET_RESULT.png")


if __name__ == "__main__":
    main()

import csv
import hashlib
import math
import statistics
import sys
import tomllib
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


GRAPHS = ("chain8", "ladder8", "grid9")
PULSES = ("original", "reverse_stronger")
STEPS = (36, 72)
CAPS = (2, 4, 8)
METHODS = ("hard", "smooth")
SEEDS = (117, 239, 503)
EPSILONS = (1e-2, 1e-3, 1e-4)
COLORS = {"hard": "#2166ac", "smooth": "#b35806", "dense": "#007854"}


def read(out, name):
    with (out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(out, name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def index(rows, key, expected):
    indexed = {key(row): row for row in rows}
    assert len(indexed) == len(rows)
    assert set(indexed) == set(expected)
    return indexed


def equal(a, b, tol=1e-12):
    assert math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=tol), (a, b)


def verify_hashes(out):
    root = Path(__file__).resolve().parents[2]
    exp = Path(__file__).resolve().parent
    for meta in ("provenance.toml", "supplement_provenance.toml"):
        if not (out / meta).is_file():
            continue
        data = tomllib.loads((out / meta).read_text(encoding="utf-8"))
        for path, digest in data["source_sha"].items():
            assert hashlib.sha256((root / Path(path.replace("\\", "/"))).read_bytes()).hexdigest() == digest, path
        for key, filename in [("helper_sha", "compare.jl"), ("sweep_sha", "sweep.jl"),
                              ("supplement_sha", "supplement.jl")]:
            if key in data:
                assert hashlib.sha256((exp / filename).read_bytes()).hexdigest() == data[key], filename


def forward_analysis(out):
    def forward_key(row):
        return row["graph"], row["variant"], int(row["steps"]), int(row["chi"]), row["method"]

    mesh = index(read(out, "mesh_reference"),
                 lambda r: (r["graph"], r["variant"], int(r["steps"])), product(GRAPHS, PULSES, STEPS))
    data = index(read(out, "forward"), forward_key, product(GRAPHS, PULSES, STEPS, CAPS, METHODS))
    rows = []
    for graph, variant, steps, chi in product(GRAPHS, PULSES, STEPS, CAPS):
        row = dict(graph=graph, variant=variant, steps=steps, dt=2.88 / steps, chi=chi)
        ref = mesh[graph, variant, steps]
        row["mesh_tv"] = float(ref["tv"])
        for method in METHODS:
            raw = data[graph, variant, steps, chi, method]
            equal(raw["dt"], row["dt"])
            n = 9 if graph == "grid9" else 8
            assert int(raw["splits"]) == (steps+1)*n*(n-1)//2
            assert 0 <= int(raw["cap_over_budget"]) <= int(raw["splits"])
            for field in ("popt", "legal", "cost"):
                equal(raw[field + "_ref"], ref[field])
                row[method + "_" + field + "_bias"] = float(raw[field]) - float(ref[field])
            for field in ("tv", "max_p_error", "max_local_error", "fidelity"):
                row[method + "_" + field] = float(raw[field])
            row[method + "_cap_over_budget"] = int(raw["cap_over_budget"])
        for metric in ("tv", "fidelity", "max_p_error"):
            row["smooth_minus_hard_" + metric] = row["smooth_" + metric] - row["hard_" + metric]
        row["smooth_over_hard_tv"] = row["smooth_tv"] / row["hard_tv"]
        rows.append(row)
    save(out, "paired_forward", rows)

    strata = []
    for dimension, groups in (("all", ("all",)), ("graph", GRAPHS), ("variant", PULSES),
                              ("steps", STEPS), ("chi", CAPS)):
        for group in groups:
            selected = [r for r in rows if dimension == "all" or r[dimension] == group]
            strata.append(dict(
                dimension=dimension, group=group, pairs=len(selected),
                hard_tv_median=statistics.median(r["hard_tv"] for r in selected),
                smooth_tv_median=statistics.median(r["smooth_tv"] for r in selected),
                smooth_minus_hard_tv_median=statistics.median(r["smooth_minus_hard_tv"] for r in selected),
                smooth_over_hard_tv_median=statistics.median(r["smooth_over_hard_tv"] for r in selected),
                smooth_tv_wins=sum(r["smooth_minus_hard_tv"] < 0 for r in selected),
                smooth_fidelity_wins=sum(r["smooth_minus_hard_fidelity"] > 0 for r in selected),
                smooth_max_p_error_wins=sum(r["smooth_minus_hard_max_p_error"] < 0 for r in selected),
                **{f"smooth_{field}_wins": sum(abs(r[f"smooth_{field}_bias"]) <
                    abs(r[f"hard_{field}_bias"]) for r in selected) for field in ("popt", "legal", "cost")}))
    save(out, "forward_strata", strata)

    fig, axes = plt.subplots(1, 2, figsize=(10.3, 5.2), sharey=True, layout="constrained")
    bound = max(abs(r["smooth_minus_hard_tv"]) for r in rows)
    labels = [(g, p) for g, p in product(GRAPHS, PULSES)]
    for ax, steps in zip(axes, STEPS):
        values = [[next(r["smooth_minus_hard_tv"] for r in rows if
                         (r["graph"], r["variant"], r["steps"], r["chi"]) == (g, p, steps, chi))
                   for chi in CAPS] for g, p in labels]
        image = ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(0, -bound, bound), aspect="auto")
        for y, group in enumerate(values):
            for x, value in enumerate(group):
                ax.text(x, y, f"{value:+.3f}", ha="center", va="center",
                        color="white" if abs(value) > 0.63*bound else "#202020")
        ax.set(title=f"Δt = {2.88/steps:.2f}", xlabel="Bond-dimension cap χ",
               xticks=range(3), xticklabels=CAPS, yticks=range(len(labels)),
               yticklabels=[f"{g} · {'original' if p == 'original' else 'stronger reverse'}" for g, p in labels])
    fig.colorbar(image, ax=axes, label="TV(smooth) − TV(hard)")
    fig.suptitle("Paired error against the full state on each time grid")
    fig.savefig(out / "paired_conditions.png", dpi=190)
    plt.close(fig)
    return rows


def fd_analysis(out):
    def key(r):
        return r["graph"], int(r["chi"]), int(r["seed"]), r["method"], float(r["epsilon"])

    keys = tuple(product(GRAPHS[1:], CAPS, SEEDS, METHODS))
    slopes = index(read(out, "directional_fd"), key, ((*k, e) for k, e in product(keys, EPSILONS)))
    rows = []
    for graph, chi, seed, method in keys:
        values = []
        for epsilon in EPSILONS:
            raw = slopes[graph, chi, seed, method, epsilon]
            equal(raw["slope"], (float(raw["plus"])-float(raw["minus"]))/(2*epsilon))
            values.append(float(raw["slope"]))
        a, b, c = values
        rows.append(dict(graph=graph, chi=chi, seed=seed, method=method,
                         slope_1e2=a, slope_1e3=b, slope_1e4=c,
                         drift_large=abs(a-b), drift_small=abs(b-c)))
    save(out, "fd_stability", rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    for ax, graph in zip(axes, GRAPHS[1:]):
        for method in METHODS:
            for i, chi in enumerate(CAPS):
                for j, field in enumerate(("drift_large", "drift_small")):
                    select = [r[field] for r in rows if (r["graph"], r["chi"], r["method"]) == (graph, chi, method)]
                    x = i + (-0.16 if method == "hard" else 0.16) + (j-0.5)*0.10
                    marker = "o" if j == 0 else "^"
                    ax.scatter([x]*len(select), [max(1e-14, v) for v in select], marker=marker,
                               label=f"{method}, {'1e−2 → 1e−3' if j == 0 else '1e−3 → 1e−4'}" if i == 0 else None,
                               color=COLORS[method], alpha=0.75)
        ax.set(title=graph, xlabel="Bond-dimension cap χ", xticks=range(3), xticklabels=CAPS, yscale="log")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Absolute change in centered secant")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Finite-difference stability on the original pulse, Δt = 0.08")
    fig.savefig(out / "fd_stability.png", dpi=190)
    plt.close(fig)


def supplemental_analysis(out, pairs):
    cuts = read(out, "cutoff_probe")
    assert len(cuts) == 8
    gradients = read(out, "gradient_probe")
    assert len(gradients) == 27
    for r in gradients:
        slope = (float(r["plus"])-float(r["minus"])) / (2*float(r["epsilon"]))
        equal(r["smooth_fd"], slope)
        equal(r["dense_tangent"], r["dense_fd_check"], tol=1e-8)
    assert len({(r["graph"], r["chi"], r["seed"], r["epsilon"]) for r in gradients}) == 27
    replay = read(out, "gradient_replay")
    assert len(replay) == 18 and all(int(r["rank_checks"]) > 0 for r in replay)
    optim = read(out, "optimization")
    assert len(optim) == 18
    attempts = read(out, "optimization_attempts")
    terminal = index(read(out, "optimization_cross_eval"), lambda r: (r["optimized_with"], r["evaluator"]),
                     product((*METHODS, "dense"), METHODS))
    for method in (*METHODS, "dense"):
        trajectory = sorted((r for r in optim if r["method"] == method), key=lambda r: int(r["iteration"]))
        assert [int(r["iteration"]) for r in trajectory] == list(range(6))
        for evaluator in METHODS:
            equal(terminal[method, evaluator]["cost_ref"], trajectory[-1]["cost_ref"])
            if method == evaluator:
                equal(terminal[method, evaluator]["cost"], trajectory[-1]["cost"])
        for current, following in zip(trajectory, trajectory[1:]):
            i = current["iteration"]
            accepted = [r for r in attempts if r["method"] == method and r["iteration"] == i and r["accepted"] == "true"]
            assert len(accepted) <= 1
            if accepted:
                equal(accepted[0]["trial_cost"], following["cost"], tol=1e-10)
            else:
                equal(current["cost"], following["cost"], tol=1e-10)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.35), layout="constrained")
    for graph, chi, marker in (("chain8", 2, "o"), ("ladder8", 8, "s")):
        for method in METHODS:
            base = next(r for r in pairs if (r["graph"], r["variant"], r["steps"], r["chi"]) ==
                        (graph, "original", 36, chi))
            y = {float(r["cutoff"]): float(r["tv"]) for r in cuts if r["graph"] == graph and r["method"] == method}
            y[1e-6] = base[method+"_tv"]
            x = sorted(y)
            axes[0].plot(x, [y[v] for v in x], marker=marker, color=COLORS[method],
                         label=f"{graph} χ={chi}, {method}")
    axes[0].set(xscale="log", yscale="log", xlabel="Local cutoff", ylabel="Probability TV", title="Threshold sensitivity")
    axes[0].legend(fontsize=7)

    for x, (graph, chi) in enumerate((("ladder8", 4), ("ladder8", 8), ("grid9", 2))):
        selected = [r for r in gradients if (r["graph"], int(r["chi"]), float(r["epsilon"])) == (graph, chi, 1e-4)]
        for offset, column, label, color in ((-0.12, "smooth_fd", "V4 FD", "#b35806"),
                                             (0.12, "dense_tangent", "full-state tangent", "#007854")):
            err = [max(1e-12, abs(float(r["smooth_ad"])-float(r[column]))) for r in selected]
            axes[1].scatter([x+offset]*len(err), err, color=color, label=label if x == 0 else None)
    axes[1].set(yscale="log", ylabel="Absolute directional slope difference", title="V4 reverse-mode check",
                xticks=range(3), xticklabels=["ladder8\nχ=4", "ladder8\nχ=8", "grid9\nχ=2"])
    axes[1].legend(fontsize=8)

    for method in (*METHODS, "dense"):
        subset = [r for r in optim if r["method"] == method]
        x = [int(r["iteration"]) for r in subset]
        axes[2].plot(x, [float(r["cost_ref"]) for r in subset], "o-", color=COLORS[method], label=method)
    axes[2].set(xlabel="Update", ylabel="Full-state expectation cost", title="Three-parameter pulse optimization")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.23)
    fig.savefig(out / "supplement.png", dpi=190)
    plt.close(fig)


def main():
    out = Path(sys.argv[1])
    verify_hashes(out)
    pairs = forward_analysis(out)
    fd_analysis(out)
    if (out / "supplement_provenance.toml").is_file():
        supplemental_analysis(out, pairs)
    print("Verified and analyzed 36 forward pairs, 12 mesh references and 108 directional secants.")


if __name__ == "__main__":
    main()

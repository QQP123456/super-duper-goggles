"""Plot saved site occupations on the N20 kernel geometry."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


DENSITY_CMAP = LinearSegmentedColormap.from_list("green_yellow_orange", ["#146642", "#f4db45", "#e87924"])


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    graph = root / "reports/random-udg-kernels-20261103/cases/n100_d16_006/reduced/kernel.kernel_graph"
    links = [line.split() for line in graph.read_text().splitlines()
             if line.strip() and not line.startswith("%")][1:]
    edges = [(i, j - 1) for i, row in enumerate(links) for j in map(int, row[1:]) if i < j - 1]
    assert len(links) == 20 and len(edges) == 38
    results = rows(args.result / "results.csv")
    figure, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True,
                               layout="constrained")
    for i, axis in enumerate(axes.flat):
        if i >= len(results):
            axis.set_visible(False)
            continue
        result = results[i]
        samples = rows(args.result / f"chi{result['chi']}_steps{result['steps']}" / "density.csv")
        assert [int(s["atom"]) for s in samples] == list(range(1, 21))
        x, y, density = np.array([[float(s[key]) for key in ("x", "y", "excitation")]
                                  for s in samples]).T
        for a, b in edges:
            axis.plot(x[[a, b]], y[[a, b]], c="#d2d8e1", lw=1, zorder=1)
        dots = axis.scatter(x, y, c=density, s=220, cmap=DENSITY_CMAP, vmin=0, vmax=1,
                            edgecolors="#243040", lw=.7, zorder=2)
        for site, (a, b, p) in enumerate(zip(x, y, density), 1):
            axis.text(a, b, str(site), va="center", ha="center", fontsize=8,
                      color="#101820" if p > .22 else "white", zorder=3)
        count, total = int(result["legal_samples"]), int(result["shots"])
        axis.set(title=f"χ={result['chi']} · {result['steps']} steps · {count}/{total} legal draws",
                 xlabel="x (µm)", ylabel="y (µm)", aspect="equal")
        axis.margins(.12)
    figure.colorbar(dots, ax=list(axes.flat), label="Rydberg excitation probability",
                    ticks=np.linspace(0, 1, 6))
    figure.suptitle("N20 fixed pulse · final Rydberg density (T = 3 µs)", weight="bold")
    figure.savefig(args.result / "N20_RYDBERG_DENSITY.png", dpi=180)


if __name__ == "__main__":
    main()

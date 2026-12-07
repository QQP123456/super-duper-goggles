#!/usr/bin/env python3
"""
plot_route2_results.py

Generate refactored macro compression publication figures (de-cluttered & split):
  1. gadget-reduction/figures/fig_macro_grid_compare.{png,pdf}  (symmetric 1x2 Core30-P36 grid comparison)
  2. gadget-reduction/figures/fig_macro_atom_saving.{png,pdf}   (standalone single-panel atom saving %)
  3. gadget-reduction/figures/fig_macro_vertex_scaling.{png,pdf}(standalone single-panel vertex compression vs saving)

All metrics use 100% Pure-Local (no-struction, no tiny_solver) embeddings from
pure_local_15_summary.json and the canonical physical layout in
D:/Desktop/DATA/gadget-runs/planB_runs/core30_periph36_w/pure_local/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = BASE_DIR / "pure_local_15_summary.json"
CORE36_DIRECT_DIR = Path(r"D:\Desktop\DATA\gadget-runs\route2_runs\core30_periph36_w\route0_direct")
CORE36_PL_DIR = Path(r"D:\Desktop\DATA\gadget-runs\planB_runs\core30_periph36_w\pure_local")
FIGURES_DIR = BASE_DIR / "figures"

# Consistent colorblind-friendly palette
C_SLATE_DARK = "#1E293B"
C_SLATE_MID = "#64748B"
C_SLATE_LIGHT = "#CBD5E1"
C_SLATE_FAINT = "#E2E8F0"
C_BLUE = "#2563EB"
C_BLUE_SOFT = "#3B82F6"
C_TEAL = "#0D9488"
C_GOLD = "#F59E0B"
C_GOLD_DARK = "#92400E"
C_CORAL = "#E11D48"


def configure_matplotlib() -> None:
    """Apply clean publication-grade matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.2,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.4,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_coords(path: Path) -> List[Tuple[float, float, float]]:
    """Return list of (x, y, weight) ordered by 0-based vertex idx."""
    coords: Dict[int, Tuple[float, float, float]] = {}
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            idx = int(row["idx"])
            coords[idx] = (float(row["x"]), float(row["y"]), float(row["weight"]))
    return [coords[i] for i in range(len(coords))]


def load_metis_edges(path: Path) -> Tuple[int, List[Tuple[int, int]]]:
    """Parse METIS graph file (1-based) and return (n_vertices, 0-based unique edge list)."""
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("%")
    ]
    header = lines[0].split()
    n = int(header[0])
    edges: Set[Tuple[int, int]] = set()
    for u in range(n):
        parts = [int(tok) for tok in lines[u + 1].split()]
        neighbors = parts[1:] if len(header) >= 3 and header[2] in {"10", "11"} else parts
        for v1 in neighbors:
            v = v1 - 1
            if u < v:
                edges.add((u, v))
            elif v < u:
                edges.add((v, u))
    return n, sorted(edges)


def load_gadget_embedding(emb_dir: Path, prefix: str) -> Dict:
    """Load King's-grid gadget coordinates, METIS edges, and metadata JSON."""
    coords = load_coords(emb_dir / f"{prefix}.coords.tsv")
    n_emb, edges = load_metis_edges(emb_dir / f"{prefix}.metis")
    meta = json.loads((emb_dir / f"{prefix}.json").read_text(encoding="utf-8"))
    return {
        "coords": coords,
        "n_emb": n_emb,
        "edges": edges,
        "meta": meta,
    }


def draw_edges_fast(
    ax: plt.Axes,
    pos: Sequence[Tuple[float, float]],
    edges: Sequence[Tuple[int, int]],
    color: str,
    lw: float,
    alpha: float,
    zorder: int = 1,
) -> None:
    segments = [(pos[u], pos[v]) for u, v in edges]
    lc = LineCollection(segments, colors=color, linewidths=lw, alpha=alpha, zorder=zorder, capstyle="round")
    ax.add_collection(lc)


def plot_gadget_panel(
    ax: plt.Axes,
    emb: Dict,
    title: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    show_xlabel: bool = True,
    show_ylabel: bool = True,
) -> None:
    """Plot a King's-grid gadget rotated 90 deg (y horizontal, x vertical) on a shared physical scale."""
    rot_pos = [(y, x) for x, y, _ in emb["coords"]]
    centers = set(emb["meta"]["center_atoms"])
    ancillas = [i for i in range(emb["n_emb"]) if i not in centers]
    center_list = sorted(centers)

    draw_edges_fast(ax, rot_pos, emb["edges"], color="#94A3B8", lw=0.38, alpha=0.45, zorder=1)
    ax.scatter(
        [rot_pos[i][0] for i in ancillas],
        [rot_pos[i][1] for i in ancillas],
        s=3.4,
        facecolor=C_BLUE_SOFT,
        edgecolor="none",
        alpha=0.84,
        zorder=2,
    )
    ax.scatter(
        [rot_pos[i][0] for i in center_list],
        [rot_pos[i][1] for i in center_list],
        s=20.0,
        facecolor=C_GOLD,
        edgecolor=C_GOLD_DARK,
        linewidths=0.65,
        zorder=4,
    )

    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_yticks([0, 20, 40, 60])
    if show_xlabel:
        ax.set_xlabel("King's-Grid Long Axis (grid units)")
    else:
        ax.tick_params(axis="x", labelbottom=False)
    if show_ylabel:
        ax.set_ylabel("Short Axis")
    ax.grid(True, linestyle=":", linewidth=0.6, color=C_SLATE_FAINT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, pad=6, fontsize=10.2)


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for ext in ("png", "pdf"):
        out_p = out_dir / f"{stem}.{ext}"
        fig.savefig(out_p, dpi=220, facecolor="white", bbox_inches="tight")
        saved.append(out_p)
    plt.close(fig)
    return saved


def make_fig_grid_compare(out_dir: Path) -> List[Path]:
    """Vertical 2x1: Core30-P36 Direct Embedding vs. Pure-Local Kernelization + Embedding."""
    emb_dir = load_gadget_embedding(CORE36_DIRECT_DIR, "g_emb_direct")
    emb_pl = load_gadget_embedding(CORE36_PL_DIR, "g_emb_pl")

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.0, 4.55), dpi=220, facecolor="white", sharex=True)
    shared_xlim = (-5.0, 272.0)
    shared_ylim = (-4.0, 64.0)

    plot_gadget_panel(
        ax_a,
        emb_dir,
        title="(a) Direct Embedding (Core30-P36): 66 vertices -> 2,960 atoms on 53x265 grid",
        xlim=shared_xlim,
        ylim=shared_ylim,
        show_xlabel=False,
        show_ylabel=True,
    )
    ax_a.add_patch(Rectangle((0, 0), 265, 53, fill=False, edgecolor=C_SLATE_MID, ls="--", lw=0.95, alpha=0.8))

    plot_gadget_panel(
        ax_b,
        emb_pl,
        title="(b) Pure-Local Kernelization + Embedding: 66 -> 30 kernel -> 1,595 atoms on 53x121 grid (-46.1%)",
        xlim=shared_xlim,
        ylim=shared_ylim,
        show_xlabel=True,
        show_ylabel=True,
    )
    ax_b.add_patch(Rectangle((0, 0), 265, 53, fill=False, edgecolor=C_SLATE_LIGHT, ls="--", lw=1.0, zorder=1))
    ax_b.add_patch(Rectangle((0, 0), 121, 53, fill=False, edgecolor=C_TEAL, ls="--", lw=1.25, alpha=0.9, zorder=2))

    ax_b.annotate("", xy=(124, 56.5), xytext=(265, 56.5),
                  arrowprops=dict(arrowstyle="<->", color=C_CORAL, lw=1.45), zorder=5)
    ax_b.text(194.5, 58.0, "Grid width: 265 -> 121 (-54.3%)",
              ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_CORAL)
    ax_b.text(
        195.0, 24.5,
        "-1,365 atoms (-46.1%)\nKernel: 66 -> 30 (-54.5%)\nExact recovery: 255 / 255",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=1.0),
        zorder=6,
    )

    top_legend = [
        Line2D([0], [0], marker="o", color="w", label="Logical Center (66 Direct / 30 Pure-Local)",
               markerfacecolor=C_GOLD, markeredgecolor=C_GOLD_DARK, markersize=7.2),
        Line2D([0], [0], marker="o", color="w", label="Copy-Line / Crossing Ancilla (2,894 vs. 1,565)",
               markerfacecolor=C_BLUE_SOFT, markeredgecolor="none", markersize=5.8),
        Patch(facecolor="none", edgecolor=C_SLATE_MID, linestyle="--", linewidth=1.0, label="Direct Grid (53x265)"),
        Patch(facecolor="none", edgecolor=C_TEAL, linestyle="--", linewidth=1.2, label="Pure-Local Grid (53x121)"),
    ]
    fig.legend(handles=top_legend, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncol=2, frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=8.2, columnspacing=1.2)
    fig.subplots_adjust(top=0.80, bottom=0.11, left=0.09, right=0.985, hspace=0.45)
    return save_both(fig, out_dir, "fig_macro_grid_compare")


def make_fig_atom_saving(rows_by_id: Dict[str, Dict], out_dir: Path) -> List[Path]:
    """Standalone figure: Pure-Local physical atom saving (%) across 10 weighted/regular benchmarks (↑)."""
    rep_specs = [
        ("ba_n30_m2_w", "BA-30\n(m=2)", C_TEAL),
        ("ba_n60_m3_w", "BA-60\n(m=3)", C_TEAL),
        ("ba_n45_m3_w", "BA-45*\n(m=3)", C_SLATE_MID),
        ("core30_periph36_w", "Core30-\nP36", C_CORAL),
        ("core30d5_periph25_w", "Core30d5-\nP25", C_CORAL),
        ("core30_periph24_w", "Core30-\nP24", C_CORAL),
        ("er_n35_p22_w", "ER-35", C_BLUE),
        ("er_n55_p14_w", "ER-55", C_BLUE),
        ("er_n45_p18_w", "ER-45", C_BLUE),
        ("reg4_n30_w", "4-Reg-\n30", C_SLATE_DARK),
    ]
    labels = [lbl for _, lbl, _ in rep_specs]
    colors = [col for _, _, col in rep_specs]
    savings = [float(rows_by_id[k]["atom_saving_pl_pct"]) for k, _, _ in rep_specs]
    nks = [int(rows_by_id[k]["n_k_pl"]) for k, _, _ in rep_specs]

    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=220, facecolor="white", layout="constrained")
    x = np.arange(len(rep_specs), dtype=float)
    bars = ax.bar(x, savings, width=0.60, color=colors, edgecolor="white", linewidth=0.6, alpha=0.92, zorder=3)
    ax.axhline(0.0, color=C_SLATE_DARK, linewidth=0.9, zorder=2)

    for xi, _, sav, nk in zip(x, bars, savings, nks):
        if nk == 0:
            ax.text(xi, sav + 2.2, "100%\n(K=0)", ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color=C_TEAL, linespacing=0.95)
        elif sav >= 0:
            ax.text(xi, sav + 2.2, f"+{sav:.1f}%", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", color=C_SLATE_DARK)
        else:
            ax.text(xi, sav - 2.3, f"{sav:.1f}%*", ha="center", va="top",
                    fontsize=7.8, fontweight="bold", color=C_SLATE_MID)

    for sep in (2.5, 5.5, 8.5):
        ax.axvline(sep, color=C_SLATE_LIGHT, linestyle="--", linewidth=0.95, zorder=1)

    ax.text(1.0, 121.0, "Scale-Free", ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_TEAL)
    ax.text(4.0, 121.0, "Core-Periphery", ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_CORAL)
    ax.text(7.0, 121.0, "Sparse ER", ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_BLUE)
    ax.text(9.0, 121.0, "Regular", ha="center", va="top", fontsize=8.6, fontweight="bold", color=C_SLATE_DARK)

    ax.set_xticks(x, labels, fontsize=8.3)
    ax.set_ylim(-15, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Physical Atom Saving (%)")
    ax.set_title("Pure-Local Physical Atom Saving vs. Direct Embedding", pad=8)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        0.975, 0.89,
        "Post-embedding UDG reduction saves <2.3% (0.00%–2.29%)\n*BA-45 (m=3): 0 reductions triggered (dense 3-core)",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=7.8, color=C_SLATE_MID,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor=C_SLATE_LIGHT, lw=0.75),
    )
    return save_both(fig, out_dir, "fig_macro_atom_saving")


def make_fig_vertex_scaling(results: List[Dict], out_dir: Path) -> List[Path]:
    """Standalone figure: Kernel Vertex Compression (↑) vs Physical Atom Saving (↑) across all 15 graphs."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    xs_grid = np.linspace(0.0, 100.0, 300)
    quad_y = 100.0 * (1.0 - (1.0 - xs_grid / 100.0) ** 2)
    ax.plot(xs_grid, xs_grid, linestyle="--", color=C_SLATE_MID, linewidth=1.4, label=r"Linear scaling ($y=x$)", zorder=1)
    ax.plot(xs_grid, quad_y, linestyle=":", color=C_BLUE, linewidth=1.8, label="Ideal quadratic gain", zorder=1)
    ax.fill_between(xs_grid, xs_grid, quad_y, color="#DBEAFE", alpha=0.30, zorder=0)

    family_style = {
        "BA_scale_free": dict(color=C_TEAL, marker="^", size=68, label="Scale-Free (3 empty at 100%)"),
        "Core_Periphery": dict(color=C_CORAL, marker="D", size=60, label="Core-Periphery (3)"),
        "ER_moderate": dict(color=C_BLUE, marker="o", size=56, label="Sparse Random ER (5)"),
        "Hard_Regular": dict(color=C_SLATE_DARK, marker="s", size=52, label="Regular Graphs (2)"),
    }

    pretty_labels = {
        "ba_n30_m2_w": ("BA-30/60\n(3 graphs)", (-14, -32), "right"),
        "core30_periph36_w": ("Core30-P36", (10, -4), "left"),
        "core30d5_periph25_w": ("Core30d5-P25", (-10, 14), "right"),
        "core30_periph24_w": ("Core30-P24", (10, -10), "left"),
        "er_n35_p22_w": ("ER-35", (-2, 26), "left"),
        "er_n55_p14_w": ("ER-55", (28, 10), "left"),
        "er_n45_p18_w": ("ER-45", (28, -4), "left"),
        "reg4_n30_w": ("4-Reg-30", (24, -18), "left"),
    }

    plotted_families: Set[str] = set()
    st_ba = family_style["BA_scale_free"]
    ax.scatter([100.0], [100.0], s=82, facecolor=st_ba["color"], edgecolor="white", linewidth=0.9,
               marker=st_ba["marker"], label=st_ba["label"], zorder=5)
    plotted_families.add("BA_scale_free")
    txt, off, ha = pretty_labels["ba_n30_m2_w"]
    ax.annotate(txt, xy=(100.0, 100.0), xytext=off, textcoords="offset points",
                ha=ha, va="top", fontsize=7.6, fontweight="bold", color=C_TEAL,
                arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.75))

    for r in results:
        if r["n_k_pl"] == 0:
            continue
        x_val = float(r["xi_pl_pct"])
        y_val = float(r["atom_saving_pl_pct"])
        fam = r["family"]
        st = family_style[fam]
        lbl = st["label"] if fam not in plotted_families else None
        plotted_families.add(fam)

        ax.scatter([x_val], [y_val], s=st["size"], facecolor=st["color"], edgecolor="white",
                   linewidth=0.8, marker=st["marker"], label=lbl, zorder=4)

        inst = r["instance"]
        if inst in pretty_labels:
            txt, off, ha = pretty_labels[inst]
            ax.annotate(txt, xy=(x_val, y_val), xytext=off, textcoords="offset points",
                        ha=ha, va="center", fontsize=7.5, color=C_SLATE_DARK,
                        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=0, shrinkB=3),
                        zorder=5)

    ax.axhline(0.0, color=C_SLATE_LIGHT, lw=0.8, zorder=1)
    ax.set_xlim(-5.0, 107.0)
    ax.set_ylim(-12.0, 109.0)
    ax.set_xlabel("Kernel Vertex Compression (%)")
    ax.set_ylabel("Physical Atom Saving (%)")
    ax.set_title("Atom Saving vs. Kernel Vertex Compression (All 15 Graphs)", pad=8)
    ax.grid(True, linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=7.8, ncol=1)
    return save_both(fig, out_dir, "fig_macro_vertex_scaling")


def main() -> None:
    configure_matplotlib()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    results = summary["results"]
    rows_by_id = {r["instance"]: r for r in results}

    outputs = (
        make_fig_grid_compare(FIGURES_DIR)
        + make_fig_atom_saving(rows_by_id, FIGURES_DIR)
        + make_fig_vertex_scaling(results, FIGURES_DIR)
    )
    for p in outputs:
        print(f"Created {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

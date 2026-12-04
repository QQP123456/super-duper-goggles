#!/usr/bin/env python3
"""
plot_route2_results.py

Generate publication-quality Figure 4 (PNG at 220 dpi and PDF) summarizing
Route 2 (Unrestricted Reduce First -> King's-Grid Gadget -> Solve -> Double-Lift)
vs. Route 0 (Direct Gadget) and Route 1 (Gadget -> --preserve_udg):
  udg_reduction_pipeline/figures/fig4_route2_reduce_then_gadget.{png,pdf}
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
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = BASE_DIR / "route2_summary.json"
CORE36_DIR = BASE_DIR / "route2_runs" / "core30_periph36_w"
FIGURES_DIR = BASE_DIR / "figures"

# Consistent colorblind-friendly palette (matching plot_grid_results.py)
C_SLATE_DARK = "#1E293B"
C_SLATE_MID = "#64748B"
C_SLATE_LIGHT = "#CBD5E1"
C_SLATE_FAINT = "#E2E8F0"
C_BLUE = "#2563EB"
C_BLUE_SOFT = "#3B82F6"
C_TEAL = "#0D9488"
C_EMERALD = "#059669"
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
            "font.size": 10,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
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
    """Draw thousands of graph edges efficiently using LineCollection."""
    segments = [(pos[u], pos[v]) for u, v in edges]
    lc = LineCollection(segments, colors=color, linewidths=lw, alpha=alpha, zorder=zorder, capstyle="round")
    ax.add_collection(lc)


def plot_gadget_panel(
    ax: plt.Axes,
    emb: Dict,
    title: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    show_ylabel: bool = True,
) -> None:
    """Plot a King's-grid gadget rotated 90 deg (y horizontal, x vertical) on a shared physical scale."""
    # Rotate (x, y) -> (y, x) so the long grid axis lies horizontally
    rot_pos = [(y, x) for x, y, _ in emb["coords"]]
    centers = set(emb["meta"]["center_atoms"])
    ancillas = [i for i in range(emb["n_emb"]) if i not in centers]
    center_list = sorted(centers)

    draw_edges_fast(ax, rot_pos, emb["edges"], color="#94A3B8", lw=0.35, alpha=0.42, zorder=1)
    ax.scatter(
        [rot_pos[i][0] for i in ancillas],
        [rot_pos[i][1] for i in ancillas],
        s=3.4,
        facecolor=C_BLUE_SOFT,
        edgecolor="none",
        alpha=0.82,
        zorder=2,
        rasterized=False,
    )
    ax.scatter(
        [rot_pos[i][0] for i in center_list],
        [rot_pos[i][1] for i in center_list],
        s=19.0,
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
    ax.set_xlabel("King's Grid Long Axis y (rotated 90°)")
    if show_ylabel:
        ax.set_ylabel("Grid Axis x")
    ax.grid(True, linestyle=":", linewidth=0.6, color=C_SLATE_FAINT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(title, pad=8)


def plot_panel_c_bars(fig: plt.Figure, slot: matplotlib.gridspec.SubplotSpec, rows_by_id: Dict[str, Dict]) -> None:
    """
    Panel (c): Grouped bar chart comparing Route 0 vs Route 1 vs Route 2 atom counts
    across 10 representative instances using a broken log-y / zero-baseline axis.
    """
    rep_specs = [
        ("ba_n30_m2_w", "ba_n30_w"),
        ("ba_n45_m3_w", "ba_n45_w"),
        ("ba_n60_m3_w", "ba_n60_w"),
        ("core30_periph24_w", "core30_p24_w"),
        ("core30_periph36_w", "core30_p36_w"),
        ("core30d5_periph25_w", "core30d5_p25_w"),
        ("er_n35_p22_w", "er_n35_w"),
        ("er_n45_p18_w", "er_n45_w"),
        ("er_n55_p14_w", "er_n55_w"),
        ("reg4_n30_w", "reg4_n30_w"),
    ]

    labels = [lbl for _, lbl in rep_specs]
    r0 = np.array([rows_by_id[k]["n_emb_direct"] for k, _ in rep_specs], dtype=float)
    r1 = np.array([rows_by_id[k]["n_k_route1"] for k, _ in rep_specs], dtype=float)
    r2 = np.array([rows_by_id[k]["n_emb_route2"] for k, _ in rep_specs], dtype=float)
    savings = np.array([rows_by_id[k]["atom_saving_pct"] for k, _ in rep_specs], dtype=float)

    sub_gs = slot.subgridspec(2, 1, height_ratios=[7.2, 1.15], hspace=0.07)
    ax_top = fig.add_subplot(sub_gs[0])
    ax_bot = fig.add_subplot(sub_gs[1], sharex=ax_top)

    x = np.arange(len(rep_specs), dtype=float)
    w = 0.255

    # Draw bars on both top (log) and bottom (zero-baseline linear) axes
    for ax in (ax_top, ax_bot):
        ax.bar(x - w, r0, width=w, color=C_SLATE_DARK, edgecolor="white", linewidth=0.5,
               label="Route 0: Direct Gadget ($N_{\\mathrm{emb}}$)", zorder=3)
        ax.bar(x, r1, width=w, color=C_GOLD, edgecolor="white", linewidth=0.5,
               label="Route 1: Gadget $\\rightarrow$ --preserve_udg ($N_K$)", zorder=3)
        pos_r2 = r2 > 0
        ax.bar(x[pos_r2] + w, r2[pos_r2], width=w, color=C_TEAL, edgecolor="white", linewidth=0.5,
               label="Route 2: Reduce-First $\\rightarrow$ Gadget ($N_{\\mathrm{emb}}$)", zorder=3)

    # Configure top log axis
    ax_top.set_yscale("log")
    ax_top.set_ylim(500, 22000)
    ax_top.yaxis.set_major_locator(FixedLocator([500, 1000, 2000, 5000, 10000, 20000]))
    ax_top.yaxis.set_major_formatter(FixedFormatter(["500", "1k", "2k", "5k", "10k", "20k"]))
    ax_top.yaxis.set_minor_locator(FixedLocator([]))
    ax_top.grid(True, axis="y", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_top.set_xlim(-0.58, len(rep_specs) - 0.42)

    # Configure bottom 0-baseline axis
    ax_bot.set_ylim(0, 120)
    ax_bot.yaxis.set_major_locator(FixedLocator([0]))
    ax_bot.yaxis.set_major_formatter(FixedFormatter(["0"]))
    ax_bot.grid(False)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels, rotation=26, ha="right")

    # Mark empty-kernel Route 2 = 0 cleanly on the baseline
    for xi, val, sav in zip(x, r2, savings):
        if val == 0:
            ax_bot.scatter([xi + w], [18], marker="v", s=34, color=C_TEAL, zorder=5)
            ax_bot.text(xi + w, 40, "0", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)

    # Add matched-angle axis-break diagonal ticks on left spine between top & bottom axes
    d_x = 0.012
    d_y_top = 0.035
    d_y_bot = d_y_top * (7.2 / 1.15)
    kwargs = dict(transform=ax_top.transAxes, color="#64748B", clip_on=False, linewidth=1.1)
    ax_top.plot((-d_x, +d_x), (-d_y_top, +d_y_top), **kwargs)
    kwargs_b = dict(transform=ax_bot.transAxes, color="#64748B", clip_on=False, linewidth=1.1)
    ax_bot.plot((-d_x, +d_x), (1 - d_y_bot, 1 + d_y_bot), **kwargs_b)

    # Annotate Route 2 atom savings above the bar groups
    for i, (xi, v0, v2, sav) in enumerate(zip(x, r0, r2, savings)):
        y_anchor = max(v0, v2)
        if v2 == 0:
            ax_top.text(
                xi,
                v0 * 1.13,
                "−100%\n(K=0)",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color=C_TEAL,
                linespacing=0.95,
            )
        else:
            ax_top.text(
                xi + 0.05,
                y_anchor * 1.13,
                f"−{sav:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=C_TEAL if sav >= 10.0 else C_SLATE_DARK,
            )

    # Family separator lines and subtle headers
    for sep in (2.5, 5.5, 8.5):
        ax_top.axvline(sep, color=C_SLATE_LIGHT, linestyle="--", linewidth=0.95, zorder=1)
        ax_bot.axvline(sep, color=C_SLATE_LIGHT, linestyle="--", linewidth=0.95, zorder=1)

    ax_top.text(1.0, 19500, "BA Scale-Free", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax_top.text(4.0, 19500, "Core-Periphery", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_CORAL)
    ax_top.text(7.0, 19500, "ER Moderate", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_BLUE)
    ax_top.text(9.0, 19500, "4-Reg", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_SLATE_MID)

    # Shared y-axis label spanning top + bottom sub-axes
    fig.text(
        0.018,
        0.285,
        "King's-Grid Atom / Kernel Count (log scale)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=9.5,
        color=C_SLATE_DARK,
    )
    ax_top.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=7.6)
    ax_top.set_title("(c) Embedded Atom Counts: Route 0 vs. Route 1 (--preserve_udg) vs. Route 2", pad=8)


def plot_panel_d_scaling(ax: plt.Axes, results: List[Dict]) -> None:
    """
    Panel (d): Scatter plot of Actual Atom Retention N_emb(Route2)/N_emb(Direct)
    vs. Kernel Vertex Retention N_K/N_orig for the 10 non-empty instances,
    overlaid with linear y = x and ideal quadratic y = x^2 reference curves.
    """
    xs_grid = np.linspace(0.38, 1.03, 300)
    ax.plot(xs_grid, xs_grid, linestyle="--", color=C_SLATE_MID, linewidth=1.4, label=r"Linear scaling $y = x$", zorder=1)
    ax.plot(xs_grid, xs_grid ** 2, linestyle=":", color=C_BLUE, linewidth=1.7, label=r"Ideal quadratic $y = x^2$", zorder=1)
    ax.fill_between(
        xs_grid,
        xs_grid ** 2,
        xs_grid,
        color="#DBEAFE",
        alpha=0.38,
        zorder=0,
        label=r"Sub-linear / above-quadratic regime ($x^2 \leq y \leq x$)",
    )

    family_style = {
        "Core_Periphery": dict(color=C_CORAL, marker="D", size=58, label="Core-Periphery (3)"),
        "ER_moderate": dict(color=C_TEAL, marker="o", size=58, label="ER Moderate (5)"),
        "Hard_Regular": dict(color=C_SLATE_DARK, marker="s", size=54, label="Hard Regular (2)"),
    }

    # Explicit non-overlapping label offsets (dx, dy) in points for the 10 non-empty instances
    label_specs = {
        "core30_periph36_w": ("core30_p36_w", (8, -10), "left"),
        "core30_periph24_w": ("core30_p24_w", (10, 6), "left"),
        "core30d5_periph25_w": ("core30d5_p25_w", (10, -6), "left"),
        "er_n45_p18_w": ("er_n45_w", (-12, 10), "right"),
        "er_n45_p20_unw": ("er_n45_unw", (-12, -13), "right"),
        "er_n55_p14_w": ("er_n55_w", (6, -15), "left"),
        "er_n35_p22_w": ("er_n35_w", (6, -14), "left"),
        "er_n35_p22_unw": ("er_n35_unw", (-14, 10), "right"),
        "reg4_n30_w": ("reg4_n30_w", (-4, -17), "center"),
        "reg5_n30_unw": ("reg5_n30_unw", (-14, 7), "right"),
    }

    plotted_families: Set[str] = set()
    for r in results:
        if r["n_k_orig"] == 0:
            continue
        x_val = r["n_k_orig"] / r["n_orig"]
        y_val = r["actual_emb_ratio"]
        fam = r["family"]
        st = family_style[fam]
        lbl = st["label"] if fam not in plotted_families else None
        plotted_families.add(fam)

        ax.scatter(
            [x_val],
            [y_val],
            s=st["size"],
            facecolor=st["color"],
            edgecolor="white",
            linewidth=0.8,
            marker=st["marker"],
            label=lbl,
            zorder=4,
        )

        short_name, offset, ha = label_specs[r["instance"]]
        ax.annotate(
            short_name,
            xy=(x_val, y_val),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=7.3,
            color=C_SLATE_DARK,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=0, shrinkB=3),
            zorder=5,
        )

    # Explanatory callout boxes
    ax.text(
        0.405,
        0.96,
        "Core-Periphery ($y > x$):\nDense 30v core dominates\ncrossing grid width",
        ha="left",
        va="top",
        fontsize=7.7,
        color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.8),
        zorder=5,
    )
    ax.text(
        0.65,
        0.31,
        "Struction edge-densification &\ndense-core bottlenecks keep\nretention above $y = x^2$\n(5 BA graphs collapse to (0, 0))",
        ha="center",
        va="center",
        fontsize=7.8,
        color=C_SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=C_SLATE_LIGHT, lw=0.85),
        zorder=5,
    )

    ax.set_xlim(0.38, 1.05)
    ax.set_ylim(0.16, 1.055)
    ax.set_xlabel(r"Kernel Vertex Retention $N_K / N_{\mathrm{orig}}$")
    ax.set_ylabel(r"Actual Atom Retention $N_{\mathrm{emb}}(\mathrm{Route\ 2}) / N_{\mathrm{emb}}(\mathrm{Direct})$")
    ax.grid(True, linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=7.6, ncol=1)
    ax.set_title("(d) Atom Retention vs. Kernel Vertex Retention (10 Non-Empty Kernels)", pad=8)


def make_fig4(out_dir: Path) -> List[Path]:
    """Build Figure 4 (2x2 GridSpec) and save PNG (220 dpi) and PDF."""
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    results = summary["results"]
    rows_by_id = {r["instance"]: r for r in results}

    emb_r0 = load_gadget_embedding(CORE36_DIR / "route0_direct", "g_emb_direct")
    emb_r2 = load_gadget_embedding(CORE36_DIR / "route2", "g_emb_k")

    fig = plt.figure(figsize=(16.0, 9.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.72, 1.18], hspace=0.28, wspace=0.22)

    # Shared physical coordinate limits so grid shrinkage (265 -> 125) is immediate
    shared_xlim = (-5.0, 272.0)
    shared_ylim = (-4.0, 72.0)

    # --- Panel (a): Route 0 Direct King's-Grid Gadget ---
    ax_a = fig.add_subplot(gs[0, 0])
    plot_gadget_panel(
        ax_a,
        emb_r0,
        title="(a) core30_periph36_w: Route 0 Direct King's-Grid Gadget\n(66 orig vertices -> 2,960 atoms on 53x265 grid, 5,043 edges)",
        xlim=shared_xlim,
        ylim=shared_ylim,
        show_ylabel=True,
    )
    # Bounding frame showing Route 0 physical grid footprint (265 x 53)
    rect_r0 = Rectangle((0, 0), 265, 53, fill=False, edgecolor=C_SLATE_MID, linestyle="--", linewidth=0.9, alpha=0.75, zorder=1)
    ax_a.add_patch(rect_r0)

    # --- Panel (b): Route 2 Reduce-First King's-Grid Gadget (same physical scale!) ---
    ax_b = fig.add_subplot(gs[0, 1])
    plot_gadget_panel(
        ax_b,
        emb_r2,
        title="(b) core30_periph36_w: Route 2 Reduce-First King's-Grid Gadget\n(66 -> 31 kernel -> 2,135 atoms on 69x125 grid, same physical scale)",
        xlim=shared_xlim,
        ylim=shared_ylim,
        show_ylabel=False,
    )
    # Ghost outline of Route 0 grid (265 x 53) vs Route 2 grid (125 x 69)
    rect_ghost = Rectangle((0, 0), 265, 53, fill=False, edgecolor=C_SLATE_LIGHT, linestyle="--", linewidth=1.0, zorder=1)
    rect_r2 = Rectangle((0, 0), 125, 69, fill=False, edgecolor=C_TEAL, linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)
    ax_b.add_patch(rect_ghost)
    ax_b.add_patch(rect_r2)

    # Width shrinkage arrow from y=265 down to y=125 in the empty right half
    ax_b.annotate(
        "",
        xy=(128, 59),
        xytext=(265, 59),
        arrowprops=dict(arrowstyle="<->", color=C_CORAL, lw=1.5),
        zorder=5,
    )
    ax_b.text(
        196.5,
        62.5,
        "Width: 265 -> 125 (-52.8%)",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color=C_CORAL,
    )
    ax_b.text(
        196.5,
        29.0,
        "-825 atoms (-27.9%)\nExact lift: 255 / 255\nKernel: 66 -> 31 (xi = 53.0%)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=C_SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#F0FDFA", edgecolor=C_TEAL, lw=1.05),
        zorder=6,
    )

    # Shared legend for Panels (a) & (b)
    top_legend = [
        Line2D([0], [0], marker="o", color="w", label="Center Atom (66 in Route 0; 31 in Route 2)",
               markerfacecolor=C_GOLD, markeredgecolor=C_GOLD_DARK, markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="Ancilla Atom (2,894 in Route 0; 2,104 in Route 2)",
               markerfacecolor=C_BLUE_SOFT, markeredgecolor="none", markersize=6.0),
        Patch(facecolor="none", edgecolor=C_SLATE_MID, linestyle="--", linewidth=1.0, label="Route 0 Grid (53x265)"),
        Patch(facecolor="none", edgecolor=C_TEAL, linestyle="--", linewidth=1.1, label="Route 2 Grid (69x125)"),
    ]
    fig.legend(
        handles=top_legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.946),
        ncol=4,
        frameon=True,
        edgecolor=C_SLATE_LIGHT,
        fontsize=8.2,
    )

    # --- Panel (c): Route 0 vs Route 1 vs Route 2 grouped bar chart ---
    plot_panel_c_bars(fig, gs[1, 0], rows_by_id)

    # --- Panel (d): Actual Atom Retention vs Kernel Vertex Retention ---
    ax_d = fig.add_subplot(gs[1, 1])
    plot_panel_d_scaling(ax_d, results)

    fig.suptitle(
        "Route 2 (Unrestricted Reduce-First -> King's-Grid Gadget): Physical Footprint Shrinkage & Scaling Across 15 Graphs",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.885, bottom=0.085, left=0.062, right=0.98)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig4_route2_reduce_then_gadget.{ext}"
        fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def main() -> None:
    configure_matplotlib()
    outputs = make_fig4(FIGURES_DIR)
    for p in outputs:
        print(f"Created {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

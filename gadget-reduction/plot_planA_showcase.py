#!/usr/bin/env python3
"""
plot_planA_showcase.py

Generate the publication-quality 2x3 flagship showcase figure for Plan A
(Pure Local Reduction -> 31-atom Weighted K_{2,3} King's-Grid Gadget ->
Exact 1,096,580-dim Rydberg Adiabatic Evolution -> 4,096 Shots -> Double-Lift):
  - figures/fig5_planA_quantum_e2e_showcase.png (220 dpi)
  - figures/fig5_planA_quantum_e2e_showcase.pdf

All data are loaded directly from `planA_showcase/`.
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
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MultipleLocator
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "planA_showcase"
FIGURES_DIR = BASE_DIR / "figures"

# Consistent colorblind-friendly palette
C_SLATE_DARK = "#0F172A"
C_SLATE_TEXT = "#1E293B"
C_SLATE_MID = "#64748B"
C_SLATE_LIGHT = "#CBD5E1"
C_SLATE_FAINT = "#E2E8F0"
C_BG_SOFT = "#F8FAFC"

C_BLUE = "#2563EB"
C_BLUE_LIGHT = "#DBEAFE"
C_TEAL = "#0D9488"
C_EMERALD = "#059669"
C_EMERALD_BRIGHT = "#10B981"
C_EMERALD_SOFT = "#D1FAE5"
C_GOLD = "#F59E0B"
C_GOLD_DARK = "#B45309"
C_GOLD_SOFT = "#FEF3C7"
C_CORAL = "#E11D48"
C_CORAL_SOFT = "#FFE4E6"
C_PURPLE = "#7C3AED"


def configure_matplotlib() -> None:
    """Apply clean publication-grade matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.4,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_metis_edges(path: Path) -> Tuple[int, List[Tuple[int, int]]]:
    """Parse METIS graph file (1-based) and return (n_vertices, 0-based sorted edges)."""
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("%")
    ]
    header = lines[0].split()
    n = int(header[0])
    has_vw = len(header) >= 3 and header[2] in {"10", "11"}
    edges: Set[Tuple[int, int]] = set()
    for u in range(n):
        toks = [int(tok) for tok in lines[u + 1].split()]
        nbrs = toks[1:] if has_vw else toks
        for v1 in nbrs:
            v = v1 - 1
            if u < v:
                edges.add((u, v))
            elif v < u:
                edges.add((v, u))
    return n, sorted(edges)


def load_emb_coords(path: Path) -> List[Dict]:
    """Load embedded King's-grid atom coordinates from emb_coords.csv."""
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "idx": int(row["idx"]),
                    "grid_x": float(row["grid_x"]),
                    "grid_y": float(row["grid_y"]),
                    "pos_x_um": float(row["pos_x_um"]),
                    "pos_y_um": float(row["pos_y_um"]),
                    "emb_weight": int(row["emb_weight"]),
                    "w_tilde": float(row["w_tilde"]),
                    "is_center": row["is_center"].strip().lower() == "true",
                }
            )
    rows.sort(key=lambda r: r["idx"])
    return rows


def load_site_densities(path: Path) -> List[Dict]:
    """Load per-atom final Rydberg densities from site_densities.csv."""
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "atom_idx": int(row["atom_idx"]),
                    "grid_x": float(row["grid_x"]),
                    "grid_y": float(row["grid_y"]),
                    "emb_weight": int(row["emb_weight"]),
                    "is_center": row["is_center"].strip().lower() == "true",
                    "rydberg_density": float(row["rydberg_density"]),
                }
            )
    rows.sort(key=lambda r: r["atom_idx"])
    return rows


def load_sweep_results(path: Path) -> List[Dict]:
    """Load exact adiabatic Rydberg sweep metrics from sweep_results.csv."""
    rows: List[Dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "T_max_us": float(row["T_max_us"]),
                    "t_ramp_us": float(row["t_ramp_us"]),
                    "wall_sec": float(row["wall_sec"]),
                    "norm_err": float(row["norm_err"]),
                    "P_emb_opt": float(row["P_emb_opt"]),
                    "P_emb_near_opt": float(row["P_emb_near_opt"]),
                    "mean_emb_weight": float(row["mean_emb_weight"]),
                }
            )
    rows.sort(key=lambda r: r["T_max_us"])
    return rows


def draw_edges(
    ax: plt.Axes,
    pos: Dict[int, Tuple[float, float]] | Sequence[Tuple[float, float]],
    edges: Sequence[Tuple[int, int]],
    color: str,
    lw: float,
    linestyle: str = "-",
    alpha: float = 1.0,
    zorder: int = 1,
) -> None:
    """Draw graph edges using a single LineCollection."""
    if not edges:
        return
    segments = [(pos[u], pos[v]) for u, v in edges]
    lc = LineCollection(
        segments,
        colors=color,
        linewidths=lw,
        linestyles=linestyle,
        alpha=alpha,
        zorder=zorder,
        capstyle="round",
    )
    ax.add_collection(lc)


def plot_panel_a(ax: plt.Axes, orig: Dict, summary: Dict) -> None:
    """Panel (a): Original 16-vertex True Non-UDG graph G with K_{2,3} core & K_{1,6} witness."""
    n = orig["n"]
    edges = [tuple(e) for e in orig["edges"]]
    weights = orig["weights"]
    opt_set = set(orig["opt_vertices"])
    core_set = set(orig["core_vertices"])
    k16_center = orig["k16_witness"]["center"]
    k16_leaves = set(orig["k16_witness"]["leaves"])

    # Clean deterministic planar-like layout separating core K_{2,3} and 3 reducible motifs
    pos: Dict[int, Tuple[float, float]] = {
        0: (-0.30, 0.85),
        1: (-0.30, -0.85),
        2: (0.98, 1.05),
        3: (0.98, 0.00),
        4: (0.98, -1.05),
        # Motif 1: K_{1,6} witness star centered at 5 (neighbors: 0, 6..10)
        5: (-1.62, 0.85),
        6: (-1.35, 1.90),
        7: (-2.22, 1.85),
        8: (-2.72, 1.15),
        9: (-2.68, 0.35),
        10: (-1.95, -0.22),
        # Motif 2: Simplicial clique {11, 12, 13} attached to 1
        11: (-1.22, -1.36),
        12: (-2.25, -1.52),
        13: (-1.56, -2.20),
        # Motif 3: Pendant path {14, 15} attached to 2
        14: (2.08, 1.25),
        15: (3.02, 1.25),
    }

    core_edges = [(u, v) for u, v in edges if u in core_set and v in core_set]
    k16_edges = [
        (u, v)
        for u, v in edges
        if (u == k16_center and v in k16_leaves) or (v == k16_center and u in k16_leaves)
    ]
    other_periph_edges = [
        (u, v)
        for u, v in edges
        if (u, v) not in core_edges and (u, v) not in k16_edges
    ]

    # Subtle shaded motif enclosures
    k16_box = FancyBboxPatch(
        (-3.26, -0.52),
        2.16,
        2.78,
        boxstyle="round,pad=0.06,rounding_size=0.22",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        linestyle="--",
        linewidth=0.95,
        zorder=0,
    )
    ax.add_patch(k16_box)
    ax.text(
        -2.18,
        2.36,
        r"$K_{1,6}$ witness (Non-UDG)",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_SLATE_MID,
    )

    core_box = FancyBboxPatch(
        (-0.68, -1.42),
        2.04,
        2.84,
        boxstyle="round,pad=0.05,rounding_size=0.20",
        facecolor="#FFFBEB",
        edgecolor="#FCD34D",
        linestyle="-",
        linewidth=0.9,
        alpha=0.55,
        zorder=0,
    )
    ax.add_patch(core_box)
    ax.text(
        0.34,
        1.52,
        r"$K_{2,3}$ Core",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
        color=C_GOLD_DARK,
    )

    # Edges
    draw_edges(ax, pos, other_periph_edges, color="#94A3B8", lw=1.45, linestyle="--", alpha=0.85, zorder=1)
    draw_edges(ax, pos, k16_edges, color="#64748B", lw=1.55, linestyle="--", alpha=0.85, zorder=1)
    draw_edges(ax, pos, core_edges, color=C_SLATE_TEXT, lw=2.0, linestyle="-", alpha=0.88, zorder=2)

    # Optimal MWIS green outer rings
    opt_xy = [pos[i] for i in sorted(opt_set)]
    ax.scatter(
        [p[0] for p in opt_xy],
        [p[1] for p in opt_xy],
        s=360,
        facecolor="none",
        edgecolor=C_EMERALD,
        linewidths=2.6,
        zorder=3,
    )

    # Nodes by group
    left_core = [0, 1]
    right_core = [2, 3, 4]
    periph = [i for i in range(n) if i not in core_set]

    ax.scatter(
        [pos[i][0] for i in periph],
        [pos[i][1] for i in periph],
        s=195,
        facecolor="#E2E8F0",
        edgecolor="#64748B",
        linewidths=1.2,
        zorder=4,
    )
    ax.scatter(
        [pos[i][0] for i in left_core],
        [pos[i][1] for i in left_core],
        s=225,
        facecolor=C_GOLD,
        edgecolor=C_GOLD_DARK,
        linewidths=1.3,
        zorder=4,
    )
    ax.scatter(
        [pos[i][0] for i in right_core],
        [pos[i][1] for i in right_core],
        s=225,
        facecolor=C_BLUE,
        edgecolor="#1E40AF",
        linewidths=1.3,
        zorder=4,
    )

    # Vertex IDs inside nodes
    for i in range(n):
        x, y = pos[i]
        txt_color = "white" if i in right_core else C_SLATE_DARK
        ax.text(x, y, f"{i}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=txt_color, zorder=5)

    # Weight annotations placed cleanly outside nodes without touching edges or boxes
    w_offsets = {
        0: (0.0, 0.32),
        1: (0.0, -0.34),
        2: (0.0, 0.33),
        3: (0.35, 0.0),
        4: (0.0, -0.34),
        5: (0.25, -0.26),
        6: (-0.34, 0.16),
        7: (0.0, 0.30),
        8: (-0.28, 0.25),
        9: (-0.28, -0.25),
        10: (0.34, -0.08),
        11: (0.34, 0.0),
        12: (-0.05, 0.30),
        13: (0.35, -0.04),
        14: (0.0, 0.32),
        15: (0.0, 0.32),
    }
    for i in range(n):
        dx, dy = w_offsets[i]
        x, y = pos[i]
        ax.text(
            x + dx,
            y + dy,
            f"w={weights[i]}",
            ha="center",
            va="center",
            fontsize=6.6,
            color=C_SLATE_TEXT if i in core_set else C_SLATE_MID,
            fontweight="bold" if i in core_set else "normal",
            zorder=5,
        )

    # Subtle motif labels
    ax.text(-2.45, -2.26, "Simplicial\nclique", ha="center", va="center", fontsize=7.2, color=C_SLATE_MID)
    ax.text(2.55, 0.65, "Pendant\npath", ha="center", va="center", fontsize=7.2, color=C_SLATE_MID)

    # Direct gadget callout box in empty lower-right corner
    r0 = summary["udg_embedding_comparison"]["route0_direct"]
    callout = (
        f"Direct Gadget: {r0['n_emb']} atoms ({r0['grid_rows']}x{r0['grid_cols']})\n"
        f"Exact MWIS = {orig['opt_weight']} (unique, green rings)"
    )
    ax.text(
        3.36,
        -2.25,
        callout,
        ha="right",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=C_SLATE_TEXT,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=C_EMERALD_SOFT, edgecolor=C_EMERALD, linewidth=0.95),
        zorder=6,
    )

    # Compact legend at bottom-right above callout
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_GOLD, markeredgecolor=C_GOLD_DARK, markersize=7, label=r"$K_{2,3}$ left $\{0,1\}$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BLUE, markeredgecolor="#1E40AF", markersize=7, label=r"$K_{2,3}$ right $\{2,3,4\}$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#E2E8F0", markeredgecolor="#64748B", markersize=6.5, label="Reducible periphery"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_EMERALD, markeredgewidth=2.0, markersize=7.5, label="Exact MWIS (=32)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.16),
        frameon=True,
        facecolor="white",
        edgecolor=C_SLATE_LIGHT,
        fontsize=7.1,
        handletextpad=0.4,
        borderpad=0.35,
        labelspacing=0.28,
    )

    ax.set_aspect("equal")
    ax.set_xlim(-3.40, 3.50)
    ax.set_ylim(-2.52, 2.58)
    ax.axis("off")
    ax.set_title(
        f"(a) Original 16-Vertex True Non-UDG $G$ ($n={n},\\, m={orig['m']}$)",
        pad=8,
    )


def plot_panel_b(ax: plt.Axes, kernel: Dict, summary: Dict) -> None:
    """Panel (b): Irreducible weighted K_{2,3} core after pure local reduction."""
    n = kernel["n"]
    edges = [tuple(e) for e in kernel["edges"]]
    weights = kernel["weights"]
    opt_set = set(kernel["opt_vertices"])
    offset = kernel["offset"]
    red_pct = summary["local_reduction"]["reduction_ratio_pct"]

    pos: Dict[int, Tuple[float, float]] = {
        0: (-1.05, 0.65),
        1: (-1.05, -0.65),
        2: (0.95, 0.95),
        3: (0.95, 0.00),
        4: (0.95, -0.95),
    }

    draw_edges(ax, pos, edges, color=C_SLATE_TEXT, lw=2.3, linestyle="-", alpha=0.88, zorder=1)

    # Green MWIS rings on {2, 3, 4}
    opt_xy = [pos[i] for i in sorted(opt_set)]
    ax.scatter(
        [p[0] for p in opt_xy],
        [p[1] for p in opt_xy],
        s=760,
        facecolor="none",
        edgecolor=C_EMERALD,
        linewidths=3.2,
        zorder=2,
    )

    # Nodes
    left_nodes = [0, 1]
    right_nodes = [2, 3, 4]
    ax.scatter(
        [pos[i][0] for i in left_nodes],
        [pos[i][1] for i in left_nodes],
        s=460,
        facecolor=C_GOLD,
        edgecolor=C_GOLD_DARK,
        linewidths=1.6,
        zorder=3,
    )
    ax.scatter(
        [pos[i][0] for i in right_nodes],
        [pos[i][1] for i in right_nodes],
        s=460,
        facecolor=C_BLUE,
        edgecolor="#1E40AF",
        linewidths=1.6,
        zorder=3,
    )

    for i in range(n):
        x, y = pos[i]
        txt_col = "white" if i in right_nodes else C_SLATE_DARK
        ax.text(x, y, f"v{i}", ha="center", va="center", fontsize=9.8, fontweight="bold", color=txt_col, zorder=4)

    # Side weight labels
    for i in left_nodes:
        x, y = pos[i]
        ax.text(
            x - 0.34,
            y,
            f"w = {weights[i]}",
            ha="right",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color=C_GOLD_DARK,
        )
    for i in right_nodes:
        x, y = pos[i]
        ax.text(
            x + 0.34,
            y,
            f"w = {weights[i]}",
            ha="left",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#1E40AF",
        )

    # Top reduction banner
    rc = kernel["rule_counts"]
    banner = (
        f"Pure Local Reduction: 16 $\\rightarrow$ 5 vertices ($\\xi = {red_pct:.2f}\\%$)\n"
        f"NO tiny_solver / NO struction  ({rc['isolated']} isolated, {rc['pendant_dom']} pendant_dom, {rc['simplicial_fold']} simp_fold)"
    )
    ax.text(
        0.0,
        1.68,
        banner,
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_SLATE_TEXT,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=C_BG_SOFT, edgecolor=C_SLATE_MID, linewidth=0.9),
    )

    # Bottom exactness summary box
    bottom_note = (
        f"Weights = {weights},  Constant Offset = +{offset}\n"
        f"Unique Core MWIS {{2,3,4}} = 9  (9 + {offset} = 32);  Alt {{0,1}} = 8  (8 + {offset} = 31)"
    )
    ax.text(
        0.0,
        -1.66,
        bottom_note,
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=C_SLATE_TEXT,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=C_EMERALD_SOFT, edgecolor=C_EMERALD, linewidth=0.95),
    )

    ax.set_aspect("equal")
    ax.set_xlim(-2.25, 2.25)
    ax.set_ylim(-2.05, 2.08)
    ax.axis("off")
    ax.set_title(
        r"(b) Irreducible Weighted $K_{2,3}$ Core (Pure Local Reduction)",
        pad=8,
    )


def plot_panel_c(
    fig: plt.Figure,
    ax: plt.Axes,
    coords: List[Dict],
    densities: List[Dict],
    edges: List[Tuple[int, int]],
    summary: Dict,
) -> None:
    """
    Panel (c): 31-atom King's-grid weighted gadget colored by exact final Rydberg density
    at T_max = 4.0 us, with gold rings and labels for the 5 center atoms (0..4).
    """
    n_emb = len(coords)
    assert len(densities) == n_emb
    for c, d in zip(coords, densities):
        assert c["idx"] == d["atom_idx"]

    # Rotate (grid_x, grid_y) -> (grid_y, grid_x) so the longer axis lies horizontally
    rot_pos = [(c["grid_y"], c["grid_x"]) for c in coords]
    rho = np.array([d["rydberg_density"] for d in densities], dtype=float)

    center_atoms: List[int] = summary["quantum_simulation"]["center_atoms"]
    center_densities: List[float] = summary["quantum_simulation"]["center_densities"]
    r2 = summary["udg_embedding_comparison"]["route2_kernel"]
    saving_pct = summary["udg_embedding_comparison"]["atom_saving_pct"]
    dim_d = summary["quantum_simulation"]["D"]

    # Draw subtle background integer lattice points inside bounding frame
    gx_vals = np.arange(10, 21)
    gy_vals = np.arange(3, 10)
    gx_mesh, gy_mesh = np.meshgrid(gx_vals, gy_vals)
    ax.scatter(gx_mesh.ravel(), gy_mesh.ravel(), s=10, color=C_SLATE_FAINT, zorder=0)

    # 43 King's-grid edges
    draw_edges(ax, rot_pos, edges, color="#94A3B8", lw=1.45, linestyle="-", alpha=0.78, zorder=1)

    # All 31 atoms colored by <n_i>
    xs = [rot_pos[i][0] for i in range(n_emb)]
    ys = [rot_pos[i][1] for i in range(n_emb)]
    sc = ax.scatter(
        xs,
        ys,
        c=rho,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=195,
        edgecolors=C_SLATE_DARK,
        linewidths=0.9,
        zorder=3,
    )

    # Gold outer rings around the 5 center atoms
    cx = [rot_pos[a][0] for a in center_atoms]
    cy = [rot_pos[a][1] for a in center_atoms]
    ax.scatter(
        cx,
        cy,
        s=360,
        facecolor="none",
        edgecolor=C_GOLD,
        linewidths=2.8,
        zorder=4,
    )
    ax.scatter(
        cx,
        cy,
        s=420,
        facecolor="none",
        edgecolor=C_GOLD_DARK,
        linewidths=0.7,
        zorder=4,
    )

    # Label kernel vertex id inside center dots + exact <n_i> next to each center atom
    label_offsets = {
        0: (-0.82, 0.0),   # atom 1 at (10, 8)
        1: (-0.82, 0.0),   # atom 0 at (10, 4)
        2: (0.0, 0.62),    # atom 29 at (19, 9)
        3: (0.0, 0.62),    # atom 19 at (15, 9)
        4: (0.0, 0.62),    # atom 7 at (11, 9)
    }
    for k_idx, (atom_idx, dens_val) in enumerate(zip(center_atoms, center_densities)):
        px, py = rot_pos[atom_idx]
        inner_col = "white" if dens_val < 0.60 else C_SLATE_DARK
        ax.text(
            px,
            py,
            f"{k_idx}",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=inner_col,
            zorder=5,
        )
        ox, oy = label_offsets[k_idx]
        ha_align = "right" if ox < 0 else "center"
        va_align = "center" if oy == 0 else "bottom"
        is_lit = dens_val >= 0.45
        box_fc = C_GOLD_SOFT if is_lit else "#F1F5F9"
        box_ec = C_GOLD_DARK if is_lit else C_SLATE_MID
        ax.text(
            px + ox,
            py + oy,
            f"v{k_idx}: {dens_val:.2f}",
            ha=ha_align,
            va=va_align,
            fontsize=7.6,
            fontweight="bold",
            color=C_SLATE_DARK,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=box_fc, edgecolor=box_ec, linewidth=0.8),
            zorder=6,
        )

    # Compact info badge cleanly below x=3 atoms
    info_txt = (
        f"{r2['grid_rows']}x{r2['grid_cols']} grid, {r2['m_emb']} King's edges\n"
        f"{saving_pct:.1f}% atom saving vs. 131  |  D = {dim_d:,}"
    )
    ax.text(
        20.4,
        1.60,
        info_txt,
        ha="right",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        color=C_SLATE_TEXT,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=C_SLATE_LIGHT, alpha=0.96, linewidth=0.85),
        zorder=6,
    )

    cbar = fig.colorbar(sc, ax=ax, fraction=0.044, pad=0.025, shrink=0.90)
    cbar.set_label(r"Rydberg Density $\langle n_i \rangle$", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8.0)

    ax.set_aspect("equal")
    ax.set_xlim(7.4, 20.8)
    ax.set_ylim(1.42, 10.65)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel("King's-Grid Column $y$ ($a = 5.2\\,\\mu\\mathrm{m}$)")
    ax.set_ylabel("King's-Grid Row $x$")
    ax.grid(True, linestyle=":", linewidth=0.55, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        r"(c) 31-Atom King's-Grid Gadget $\langle n_i \rangle$ ($T_{\max}=4.0\,\mu\mathrm{s}$)",
        pad=8,
    )


def plot_panel_d(ax: plt.Axes, sweep: List[Dict], summary: Dict) -> None:
    """Panel (d): Exact adiabatic Rydberg sweep (D = 1,096,580) vs T_max."""
    t_vals = np.array([r["T_max_us"] for r in sweep], dtype=float)
    p_opt = np.array([r["P_emb_opt"] * 100.0 for r in sweep], dtype=float)
    p_near = np.array([r["P_emb_near_opt"] * 100.0 for r in sweep], dtype=float)
    w_mean = np.array([r["mean_emb_weight"] for r in sweep], dtype=float)

    dim_d = summary["quantum_simulation"]["D"]
    opt_emb_w = summary["quantum_simulation"]["physics"]["opt_emb_weight"]

    l1, = ax.plot(
        t_vals,
        p_opt,
        marker="o",
        markersize=7.2,
        linewidth=2.4,
        color=C_BLUE,
        label=r"$P_{\mathrm{emb,opt}}$ (exact GS, $W=201$)",
        zorder=4,
    )
    l2, = ax.plot(
        t_vals,
        p_near,
        marker="s",
        markersize=5.6,
        linewidth=1.6,
        linestyle="--",
        color=C_TEAL,
        label=r"$P_{\mathrm{near\text{-}opt}}$",
        zorder=3,
    )

    # Label P_emb_opt points cleanly below-right (away from P_near_opt above it),
    # and T=4.0 above-left cleanly above the marker
    opt_offsets = [
        (0.11, -1.8, "left", "top"),
        (0.12, -1.8, "left", "top"),
        (0.12, -2.0, "left", "top"),
        (-0.10, 2.2, "right", "bottom"),
    ]
    for t, p, (dx, dy, ha_val, va_val) in zip(t_vals, p_opt, opt_offsets):
        ax.text(
            t + dx,
            p + dy,
            f"{p:.2f}%",
            ha=ha_val,
            va=va_val,
            fontsize=8.1,
            fontweight="bold",
            color=C_BLUE,
            zorder=5,
        )

    ax.set_xlim(0.75, 4.30)
    ax.set_ylim(-5.5, 49.0)
    ax.set_xticks(t_vals)
    ax.set_xticklabels([f"{t:.1f}" for t in t_vals])
    ax.set_xlabel(r"Total Evolution Time $T_{\max}$ ($\mu\mathrm{s}$)")
    ax.set_ylabel("Ground-State Probability (%)", color=C_BLUE)
    ax.tick_params(axis="y", colors=C_BLUE)
    ax.grid(True, linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)

    # Twin axis for <W_emb> rising toward W_opt = 201
    # Scaled so W_opt=201 sits cleanly below the upper-left legend and 197.3 sits below 39.07%
    ax2 = ax.twinx()
    l3, = ax2.plot(
        t_vals,
        w_mean,
        marker="^",
        markersize=6.4,
        linewidth=1.9,
        linestyle="-.",
        color=C_CORAL,
        label=r"$\langle W_{\mathrm{emb}} \rangle$ (right axis)",
        zorder=2,
    )
    l4 = ax2.axhline(
        opt_emb_w,
        color=C_GOLD_DARK,
        linestyle=":",
        linewidth=1.5,
        label=f"Exact GS $W_{{\\mathrm{{opt}}}} = {opt_emb_w}$",
        zorder=1,
    )

    w_offsets = [
        (0.08, -2.2, "left", "top"),
        (0.0, 2.0, "center", "bottom"),
        (0.0, 2.0, "center", "bottom"),
        (-0.08, -2.5, "right", "top"),
    ]
    for t, wv, (dx, dy, ha_val, va_val) in zip(t_vals, w_mean, w_offsets):
        ax2.text(
            t + dx,
            wv + dy,
            f"{wv:.1f}",
            ha=ha_val,
            va=va_val,
            fontsize=7.7,
            fontweight="bold",
            color=C_CORAL,
        )

    ax2.set_ylim(158.0, 218.0)
    ax2.set_ylabel(r"Mean Embedded Weight $\langle W_{\mathrm{emb}} \rangle$", color=C_CORAL)
    ax2.tick_params(axis="y", colors=C_CORAL)
    ax2.spines["top"].set_visible(False)

    # Combined legend in clean upper-left region
    lines = [l1, l2, l3, l4]
    labels = [ln.get_label() for ln in lines]
    ax.legend(
        lines,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor=C_SLATE_LIGHT,
        fontsize=7.4,
    )

    ax.set_title(
        f"(d) Exact Adiabatic Rydberg Sweep ($D = {dim_d:,}$)",
        pad=8,
    )


def plot_panel_e(ax: plt.Axes, shots_sum: Dict) -> None:
    """Panel (e): 4,096 quantum shots breakdown through the double-lift pipeline."""
    n_shots = shots_sum["n_shots"]
    emb_opt_cnt = shots_sum["shot_emb_opt_count"]
    orig_opt_cnt = shots_sum["shot_orig_exact_opt_count"]
    legal_cnt = shots_sum["shot_decoded_legal_count"]
    subopt_cnt = legal_cnt - orig_opt_cnt
    defect_cnt = n_shots - legal_cnt
    bonus_cnt = orig_opt_cnt - emb_opt_cnt

    emb_opt_pct = emb_opt_cnt / n_shots * 100.0
    orig_opt_pct = orig_opt_cnt / n_shots * 100.0
    subopt_pct = subopt_cnt / n_shots * 100.0
    defect_pct = defect_cnt / n_shots * 100.0
    legal_pct = legal_cnt / n_shots * 100.0
    bonus_pct = orig_opt_pct - emb_opt_pct
    bonus_disp = round(orig_opt_pct, 2) - round(emb_opt_pct, 2)

    # Reverse order so top bar is index 3
    labels = [
        "Conflict /\nDefect",
        "Legal Subopt.\n(16v $G$)",
        "Exact 16v MWIS\n(Double-Lift)",
        "Exact 31-Atom\nGS ($W=201$)",
    ]
    y_pos = np.arange(len(labels), dtype=float)
    bar_h = 0.56

    # Bar 3 (top): Exact 31-atom GS
    ax.barh(y_pos[3], emb_opt_pct, height=bar_h, color=C_BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    # Bar 2: Exact 16v MWIS = base (40.11%) + harmless-ancilla bonus (+3.79%)
    ax.barh(y_pos[2], emb_opt_pct, height=bar_h, color=C_EMERALD, edgecolor="white", linewidth=0.8, zorder=3)
    ax.barh(
        y_pos[2],
        bonus_pct,
        left=emb_opt_pct,
        height=bar_h,
        color=C_GOLD,
        edgecolor=C_GOLD_DARK,
        linewidth=0.8,
        hatch="///",
        zorder=3,
    )
    # Bar 1: Legal suboptimal
    ax.barh(y_pos[1], subopt_pct, height=bar_h, color=C_TEAL, alpha=0.82, edgecolor="white", linewidth=0.8, zorder=3)
    # Bar 0 (bottom): Conflict / gadget defect
    ax.barh(y_pos[0], defect_pct, height=bar_h, color=C_CORAL, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)

    # Value labels to the right of each bar
    ax.text(
        emb_opt_pct + 1.1,
        y_pos[3],
        f"{emb_opt_pct:.2f}%  ({emb_opt_cnt:,} shots)",
        va="center",
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color=C_BLUE,
    )
    ax.text(
        orig_opt_pct + 1.1,
        y_pos[2],
        f"{orig_opt_pct:.2f}%  ({orig_opt_cnt:,} shots)\n+{bonus_disp:.2f}% (+{bonus_cnt} ancilla-safe)",
        va="center",
        ha="left",
        fontsize=7.7,
        fontweight="bold",
        color=C_EMERALD,
        linespacing=1.15,
    )
    ax.text(
        subopt_pct + 1.1,
        y_pos[1],
        f"{subopt_pct:.2f}%  ({subopt_cnt:,} shots)",
        va="center",
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color=C_TEAL,
    )
    ax.text(
        defect_pct + 1.1,
        y_pos[0],
        f"{defect_pct:.2f}%  ({defect_cnt:,} shots)",
        va="center",
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color=C_CORAL,
    )

    # Callout badge summarizing total legal rate = 90.94%
    ax.text(
        0.98,
        0.05,
        f"Total Legal on 16v $G$: {legal_pct:.2f}% ({legal_cnt:,} / {n_shots:,})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color=C_SLATE_TEXT,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=C_EMERALD_SOFT, edgecolor=C_EMERALD, linewidth=0.95),
        zorder=5,
    )

    legend_patches = [
        Patch(facecolor=C_GOLD, edgecolor=C_GOLD_DARK, hatch="///", label=f"Harmless ancilla bonus (+{bonus_disp:.2f}%)"),
    ]
    ax.legend(
        handles=legend_patches,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.20),
        frameon=True,
        facecolor="white",
        edgecolor=C_SLATE_LIGHT,
        fontsize=7.4,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.1, fontweight="bold")
    ax.set_xlim(0, 77.0)
    ax.set_ylim(-0.62, 3.55)
    ax.set_xlabel("Share of 4,096 Quantum Shots (%)")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"(e) {n_shots:,} Quantum Shots Breakdown (Double-Lift Pipeline)",
        pad=8,
    )


def plot_panel_f(ax: plt.Axes, shots_sum: Dict) -> None:
    """Panel (f): Decoded & double-lifted original-graph weight distribution across 3,725 legal shots."""
    raw_hist: Dict[str, int] = shots_sum["lifted_weight_histogram"]
    w_counts = {int(k): int(v) for k, v in raw_hist.items()}
    legal_cnt = shots_sum["shot_decoded_legal_count"]
    opt_w = shots_sum["best_lifted_solution"]["exact_opt_weight"]

    weights_all = list(range(23, 33))
    counts_all = [w_counts.get(w, 0) for w in weights_all]
    colors = [
        C_EMERALD if w == opt_w else (C_GOLD if w == 31 else (C_BLUE if c > 0 else C_SLATE_FAINT))
        for w, c in zip(weights_all, counts_all)
    ]

    bars = ax.bar(
        weights_all,
        counts_all,
        width=0.72,
        color=colors,
        edgecolor=C_SLATE_DARK,
        linewidth=0.75,
        zorder=3,
    )

    # Annotate nonzero bars
    for w, cnt, bar in zip(weights_all, counts_all, bars):
        if cnt <= 0:
            continue
        pct = cnt / shots_sum["n_shots"] * 100.0
        if w == opt_w:
            lbl = f"{cnt:,}\n({pct:.1f}%)"
            col = C_EMERALD
        elif w == 31:
            lbl = f"{cnt}\n({{0,1}})"
            col = C_GOLD_DARK
        else:
            lbl = f"{cnt:,}"
            col = C_SLATE_TEXT
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 35,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold" if w in (31, opt_w, 29) else "normal",
            color=col,
            linespacing=1.05,
        )

    # Highlight exact MWIS optimum arrow/callout
    ax.annotate(
        "Exact MWIS = 32\n({2,3,4} + 23)",
        xy=(32, w_counts[32]),
        xytext=(27.3, 1795),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color=C_EMERALD,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=C_EMERALD_SOFT, edgecolor=C_EMERALD, linewidth=0.95),
        arrowprops=dict(arrowstyle="->", color=C_EMERALD, lw=1.4, connectionstyle="arc3,rad=-0.12"),
        zorder=5,
    )

    # Note verifying exact weight identity across all 3,725 legal shots
    ax.text(
        0.03,
        0.96,
        f"{legal_cnt:,} legal shots (100% $W_{{\\mathrm{{orig}}}} = W_K + 23$)\n"
        f"Peaks: $W=32$ (exact), $31$ ($\\{{0,1\\}}$), $29$ ($w_K=6$), $23$ (empty $K$)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color=C_SLATE_TEXT,
        bbox=dict(boxstyle="round,pad=0.30", facecolor=C_BG_SOFT, edgecolor=C_SLATE_LIGHT, linewidth=0.85),
        zorder=5,
    )

    ax.set_xticks(weights_all)
    ax.set_xticklabels([str(w) for w in weights_all])
    ax.set_xlim(22.25, 32.85)
    ax.set_ylim(0, 2240)
    ax.set_xlabel("Double-Lifted Weight $W_{\\mathrm{orig}}$ on 16-Vertex Non-UDG $G$")
    ax.set_ylabel("Number of Quantum Shots")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "(f) Lifted Original-Graph Weight Distribution (3,725 Legal Shots)",
        pad=8,
    )


def main() -> None:
    configure_matplotlib()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary = json.loads((DATA_DIR / "planA_summary.json").read_text(encoding="utf-8"))
    orig = json.loads((DATA_DIR / "orig_graph.json").read_text(encoding="utf-8"))
    kernel = json.loads((DATA_DIR / "kernel_graph.json").read_text(encoding="utf-8"))
    shots_sum = json.loads((DATA_DIR / "shots_decoded_summary.json").read_text(encoding="utf-8"))
    coords = load_emb_coords(DATA_DIR / "emb_coords.csv")
    densities = load_site_densities(DATA_DIR / "site_densities.csv")
    sweep = load_sweep_results(DATA_DIR / "sweep_results.csv")
    n_emb, emb_edges = load_metis_edges(DATA_DIR / "kernel_emb.metis")
    assert n_emb == len(coords)

    fig = plt.figure(figsize=(19.6, 11.2), dpi=220)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.042,
        right=0.970,
        top=0.888,
        bottom=0.072,
        wspace=0.39,
        hspace=0.33,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    plot_panel_a(ax_a, orig, summary)
    plot_panel_b(ax_b, kernel, summary)
    plot_panel_c(fig, ax_c, coords, densities, emb_edges, summary)
    plot_panel_d(ax_d, sweep, summary)
    plot_panel_e(ax_e, shots_sum)
    plot_panel_f(ax_f, shots_sum)

    fig.suptitle(
        "Plan A End-to-End Quantum MWIS Showcase: Pure Local Reduction + 31-Atom King's-Grid Gadget + Exact Rydberg Evolution",
        fontsize=13.5,
        fontweight="bold",
        color=C_SLATE_DARK,
        y=0.962,
    )
    fig.text(
        0.5,
        0.927,
        r"16v True Non-UDG ($K_{1,6}$ witness) $\rightarrow$ 5v $K_{2,3}$ Core ($\xi=68.75\%$) $\rightarrow$ 31-Atom Gadget ($76.3\%$ saving vs. 131) $\rightarrow$ $D=1,096,580$ Exact Evolution $\rightarrow$ 4,096 Shots Double-Lift ($43.90\%$ Exact MWIS)",
        ha="center",
        va="center",
        fontsize=9.6,
        color=C_SLATE_MID,
    )

    png_path = FIGURES_DIR / "fig5_planA_quantum_e2e_showcase.png"
    pdf_path = FIGURES_DIR / "fig5_planA_quantum_e2e_showcase.pdf"
    fig.savefig(png_path, dpi=220, facecolor="white")
    fig.savefig(pdf_path, facecolor="white")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()

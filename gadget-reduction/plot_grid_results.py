#!/usr/bin/env python3
"""
plot_grid_results.py

Generate publication-quality figures (PNG at 220 dpi and PDF) summarizing
native-UDG vs King's-grid gadget reductions in udg_reduction_pipeline/figures/:
  1. fig1_grid_udg_vs_gadget.{png,pdf}
  2. fig2_nonudg_grid_gadgets.{png,pdf}
  3. fig3_benchmark_overview.{png,pdf}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
INSTANCES_DIR = BASE_DIR / "instances"
BRIDGE_DIR = BASE_DIR / "bridge_runs"
FIGURES_DIR = BASE_DIR / "figures"

# Consistent colorblind-friendly palette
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
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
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
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("%")]
    header = lines[0].split()
    n = int(header[0])
    edges: Set[Tuple[int, int]] = set()
    for u in range(n):
        parts = [int(tok) for tok in lines[u + 1].split()]
        # Header fmt=10 means vertex weight comes first on each line
        neighbors = parts[1:] if len(header) >= 3 and header[2] in {"10", "11"} else parts
        for v1 in neighbors:
            v = v1 - 1
            if u < v:
                edges.add((u, v))
            elif v < u:
                edges.add((v, u))
    return n, sorted(edges)


def load_mapping_kept(path: Path) -> Set[int]:
    """Return 0-based original vertex indices surviving in kernel.mapping.csv."""
    kept: Set[int] = set()
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            kept.add(int(row["original_vertex"]) - 1)
    return kept


def load_lifted(path: Path) -> List[int]:
    """Return 0/1 lifted solution vector."""
    return [int(ln.strip()) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_instance_bundle(inst_id: str, run_suffix: str = "__exact") -> Dict:
    """Load all instance and bridge run data for plotting."""
    inst_dir = INSTANCES_DIR / inst_id
    run_dir = BRIDGE_DIR / f"{inst_id}{run_suffix}"

    meta = json.loads((inst_dir / f"{inst_id}.json").read_text(encoding="utf-8"))
    coords = load_coords(inst_dir / f"{inst_id}.coords.tsv")
    n_emb, emb_edges = load_metis_edges(inst_dir / f"{inst_id}.metis")
    kept = load_mapping_kept(run_dir / "kernel.mapping.csv")
    _, kernel_edges_local = load_metis_edges(run_dir / "kernel.kernel_graph")
    lifted = load_lifted(run_dir / "lifted.sol")

    decoded_path = run_dir / "decoded.json"
    decoded = json.loads(decoded_path.read_text(encoding="utf-8")) if decoded_path.exists() else None

    return {
        "id": inst_id,
        "meta": meta,
        "coords": coords,
        "n_emb": n_emb,
        "emb_edges": emb_edges,
        "kept": kept,
        "deleted": sorted(set(range(n_emb)) - kept),
        "kernel_m": len(kernel_edges_local),
        "lifted": lifted,
        "decoded": decoded,
    }


def draw_edges(
    ax: plt.Axes,
    pos: Sequence[Tuple[float, float]],
    edges: Sequence[Tuple[int, int]],
    color: str,
    lw: float,
    alpha: float,
    linestyle: str = "-",
    zorder: int = 1,
) -> None:
    """Draw a collection of graph edges cleanly."""
    for u, v in edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, alpha=alpha, ls=linestyle, zorder=zorder, solid_capstyle="round")


def add_badge(ax: plt.Axes, text: str, loc: str = "upper center") -> None:
    """Add a clean translucent info badge inside an axis."""
    if loc == "upper center":
        xy, va, ha = (0.5, 0.96), "top", "center"
    elif loc == "lower center":
        xy, va, ha = (0.5, 0.04), "bottom", "center"
    else:
        xy, va, ha = (0.03, 0.96), "top", "left"
    ax.text(
        xy[0],
        xy[1],
        text,
        transform=ax.transAxes,
        va=va,
        ha=ha,
        fontsize=8.0,
        color=C_SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.92, lw=0.8),
        zorder=10,
    )


def style_grid_axes(ax: plt.Axes, xlim: Tuple[float, float], ylim: Tuple[float, float], xticks, yticks, xlabel: str, ylabel: str) -> None:
    """Configure equal-aspect grid axes with clean ticks."""
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_fig1(out_dir: Path) -> List[Path]:
    """Figure 1: Native Grid UDG vs King's-Grid Gadget + Reduction on grid_udg_4x4_r75_rb2."""
    nat = load_instance_bundle("grid_udg_4x4_r75_rb2__native")
    gad = load_instance_bundle("grid_udg_4x4_r75_rb2__unweighted")

    nat_pos = [(x, y) for x, y, _ in nat["coords"]]
    gad_pos = [(x, y) for x, y, _ in gad["coords"]]

    fig = plt.figure(figsize=(14.8, 10.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.75], hspace=0.30, wspace=0.22)

    # --- Top Row: Native Grid UDG (4x4 lattice, Rb=2.1, 12 atoms, 30 edges) ---
    exact_bits = nat["meta"]["exact_orig_best_bits"]
    kept_nat = nat["kept"]
    del_nat = set(nat["deleted"])

    # Faint 4x4 lattice sites so the 75%-occupied 4x4 grid is visually clear
    all_4x4 = [(float(ix), float(iy)) for ix in range(1, 5) for iy in range(1, 5)]

    # (a) Original Grid UDG
    ax = fig.add_subplot(gs[0, 0])
    ax.scatter([p[0] for p in all_4x4], [p[1] for p in all_4x4], s=18, color="#CBD5E1", marker="+", zorder=0)
    draw_edges(ax, nat_pos, nat["emb_edges"], color="#94A3B8", lw=1.15, alpha=0.80, zorder=1)
    for i, (x, y) in enumerate(nat_pos):
        is_mis = exact_bits[i] == 1
        fc = C_EMERALD if is_mis else C_SLATE_FAINT
        ec = "#064E3B" if is_mis else C_SLATE_DARK
        tc = "white" if is_mis else C_SLATE_DARK
        ax.scatter([x], [y], s=270, facecolor=fc, edgecolor=ec, linewidths=1.6 if is_mis else 1.1, zorder=3)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.0, fontweight="bold", color=tc, zorder=4)
    style_grid_axes(ax, (0.4, 4.6), (0.4, 4.6), [1, 2, 3, 4], [1, 2, 3, 4], "Grid x", "Grid y")
    ax.set_title("(a) Original Native Grid UDG\n(N = 12 atoms, M = 30 edges, $R_b$ = 2.1)")

    # (b) After UDG-Preserving Reduction on SAME 4x4 grid
    ax = fig.add_subplot(gs[0, 1])
    ax.scatter([p[0] for p in all_4x4], [p[1] for p in all_4x4], s=18, color="#CBD5E1", marker="+", zorder=0)
    surv_edges = [(u, v) for u, v in nat["emb_edges"] if u in kept_nat and v in kept_nat]
    del_edges = [(u, v) for u, v in nat["emb_edges"] if u in del_nat or v in del_nat]
    draw_edges(ax, nat_pos, del_edges, color="#CBD5E1", lw=0.9, alpha=0.55, linestyle=":", zorder=1)
    draw_edges(ax, nat_pos, surv_edges, color=C_SLATE_DARK, lw=1.35, alpha=0.85, zorder=2)
    for i, (x, y) in enumerate(nat_pos):
        if i in kept_nat:
            ax.scatter([x], [y], s=270, facecolor=C_BLUE, edgecolor=C_GOLD, linewidths=1.8, zorder=3)
            ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=4)
        else:
            ax.scatter([x], [y], s=270, facecolor="none", edgecolor="#94A3B8", linewidths=1.5, linestyle="--", zorder=3)
            ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.0, color="#64748B", zorder=4)
    style_grid_axes(ax, (0.4, 4.6), (0.4, 4.6), [1, 2, 3, 4], [1, 2, 3, 4], "Grid x", "Grid y")
    ax.set_title(r"(b) Native UDG Kernel (--preserve_udg)" + "\n" + r"($K$ = 8 atoms, $M_K$ = 9, $\xi$ = 33.3%, 0 re-embedding)")

    # (c) Lifted Exact Solution on 4x4 grid
    ax = fig.add_subplot(gs[0, 2])
    ax.scatter([p[0] for p in all_4x4], [p[1] for p in all_4x4], s=18, color="#CBD5E1", marker="+", zorder=0)
    draw_edges(ax, nat_pos, nat["emb_edges"], color="#CBD5E1", lw=0.95, alpha=0.7, zorder=1)
    lifted_nat = nat["lifted"]
    for i, (x, y) in enumerate(nat_pos):
        sel = lifted_nat[i] == 1
        if sel:
            ax.scatter([x], [y], s=280, facecolor=C_EMERALD, edgecolor="#064E3B", linewidths=1.8, zorder=4)
            ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=5)
        elif i in del_nat:
            ax.scatter([x], [y], s=250, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidths=1.2, linestyle="--", zorder=3)
            ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.0, color="#64748B", zorder=4)
        else:
            ax.scatter([x], [y], s=250, facecolor=C_SLATE_FAINT, edgecolor=C_SLATE_MID, linewidths=1.1, zorder=3)
            ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.0, color=C_SLATE_DARK, zorder=4)
    style_grid_axes(ax, (0.4, 4.6), (0.4, 4.6), [1, 2, 3, 4], [1, 2, 3, 4], "Grid x", "Grid y")
    ax.set_title("(c) Lifted Exact MIS on Same 4x4 Grid\n(Weight = 4, Verified Independent & Exact)")

    # Top-row legend
    top_handles = [
        Line2D([0], [0], marker="o", color="w", label="MIS Selected (Exact)", markerfacecolor=C_EMERALD, markeredgecolor="#064E3B", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Kernel Atom (Kept)", markerfacecolor=C_BLUE, markeredgecolor=C_GOLD, markeredgewidth=1.5, markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Reduced / Deleted", markerfacecolor="none", markeredgecolor="#94A3B8", markeredgewidth=1.4, markersize=8),
    ]
    fig.legend(handles=top_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=True, edgecolor="#CBD5E1")

    # --- Bottom Row: UnitDiskMapping King's-Grid Gadget (232 atoms, 334 edges) ---
    centers_gad = set(gad["meta"]["center_atoms"])
    ancillas_gad = [i for i in range(gad["n_emb"]) if i not in centers_gad]
    center_list_gad = gad["meta"]["center_atoms"]
    decoded_bits_gad = gad["decoded"]["decoded_bits"]
    active_decoded_centers = {center_list_gad[k] for k, b in enumerate(decoded_bits_gad) if b == 1}

    # (d) King's-grid gadget layout
    ax = fig.add_subplot(gs[1, 0])
    draw_edges(ax, gad_pos, gad["emb_edges"], color="#94A3B8", lw=0.75, alpha=0.75, zorder=1)
    ax.scatter([gad_pos[i][0] for i in ancillas_gad], [gad_pos[i][1] for i in ancillas_gad],
               s=20, facecolor=C_BLUE_SOFT, edgecolor="#1E40AF", linewidths=0.45, zorder=3)
    ax.scatter([gad_pos[i][0] for i in centers_gad], [gad_pos[i][1] for i in centers_gad],
               s=55, facecolor=C_GOLD, edgecolor=C_GOLD_DARK, linewidths=1.1, zorder=4)
    style_grid_axes(ax, (1.0, 23.0), (-2.0, 50.5), [5, 10, 15, 20], [10, 20, 30, 40, 50], "King's Grid x", "King's Grid y")
    ax.set_title("(d) King's-Grid Gadget (Unweighted)\n(N = 232: 12 centers + 220 ancillas, M = 334)")

    # (e) After --preserve_udg (232 -> 232, 0.0% reduced)
    ax = fig.add_subplot(gs[1, 1])
    draw_edges(ax, gad_pos, gad["emb_edges"], color="#64748B", lw=0.75, alpha=0.75, zorder=1)
    ax.scatter([gad_pos[i][0] for i in ancillas_gad], [gad_pos[i][1] for i in ancillas_gad],
               s=20, facecolor=C_BLUE, edgecolor="#1E3A8A", linewidths=0.45, zorder=3)
    ax.scatter([gad_pos[i][0] for i in centers_gad], [gad_pos[i][1] for i in centers_gad],
               s=55, facecolor=C_GOLD, edgecolor=C_GOLD_DARK, linewidths=1.1, zorder=4)
    add_badge(ax, "0 atoms deleted (K = 232)\nCopy-line cycles block reduction", loc="lower center")
    style_grid_axes(ax, (1.0, 23.0), (-2.0, 50.5), [5, 10, 15, 20], [10, 20, 30, 40, 50], "King's Grid x", "King's Grid y")
    ax.set_title(r"(e) Gadget After --preserve_udg" + "\n" + r"($K$ = 232, $M_K$ = 334, $\xi$ = 0.0% reduced)")

    # (f) Double-lifted & decoded solution
    ax = fig.add_subplot(gs[1, 2])
    draw_edges(ax, gad_pos, gad["emb_edges"], color="#CBD5E1", lw=0.65, alpha=0.70, zorder=1)
    lifted_gad = gad["lifted"]
    ground_idx = [i for i in range(gad["n_emb"]) if lifted_gad[i] == 0]
    excited_idx = [i for i in range(gad["n_emb"]) if lifted_gad[i] == 1]
    ax.scatter([gad_pos[i][0] for i in ground_idx], [gad_pos[i][1] for i in ground_idx],
               s=14, facecolor=C_SLATE_FAINT, edgecolor="#94A3B8", linewidths=0.4, zorder=2)
    ax.scatter([gad_pos[i][0] for i in excited_idx], [gad_pos[i][1] for i in excited_idx],
               s=26, facecolor=C_CORAL, edgecolor="#881337", linewidths=0.55, zorder=3)
    inactive_centers = [i for i in centers_gad if i not in active_decoded_centers]
    ax.scatter([gad_pos[i][0] for i in inactive_centers], [gad_pos[i][1] for i in inactive_centers],
               s=56, facecolor="none", edgecolor=C_GOLD_DARK, linewidths=1.1, zorder=4)
    ax.scatter([gad_pos[i][0] for i in active_decoded_centers], [gad_pos[i][1] for i in active_decoded_centers],
               s=85, facecolor="none", edgecolor=C_GOLD, linewidths=2.2, zorder=5)
    add_badge(ax, "Lifted Emb MIS = 106 (opt)\nDecoded Orig MIS = 4 (exact)", loc="lower center")
    style_grid_axes(ax, (1.0, 23.0), (-2.0, 50.5), [5, 10, 15, 20], [10, 20, 30, 40, 50], "King's Grid x", "King's Grid y")
    ax.set_title("(f) Double-Lifted & Decoded Solution\n(106 Excited Atoms -> Decoded MIS = 4)")

    bot_handles = [
        Line2D([0], [0], marker="o", color="w", label="Center Atom (12)", markerfacecolor=C_GOLD, markeredgecolor=C_GOLD_DARK, markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="Ancilla Atom (220)", markerfacecolor=C_BLUE_SOFT, markeredgecolor="#1E40AF", markersize=6.5),
        Line2D([0], [0], marker="o", color="w", label="Excited Atom (106)", markerfacecolor=C_CORAL, markeredgecolor="#881337", markersize=6.5),
        Line2D([0], [0], marker="o", color="w", label="Decoded MIS Center (4)", markerfacecolor="none", markeredgecolor=C_GOLD, markeredgewidth=2.0, markersize=8.5),
    ]
    fig.legend(handles=bot_handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=4, frameon=True, edgecolor="#CBD5E1")

    fig.suptitle(
        "Native Grid UDG vs. King's-Grid Gadget Embedding & Reduction (grid_udg_4x4_r75_rb2)",
        fontsize=12.5,
        fontweight="bold",
        y=0.955,
    )
    fig.subplots_adjust(top=0.875, bottom=0.085, left=0.055, right=0.98)

    saved = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig1_grid_udg_vs_gadget.{ext}"
        fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def make_fig2(out_dir: Path) -> List[Path]:
    """Figure 2: Two True Non-UDGs (K_{1,6} and K_{3,3}) Embedded on King's Grid."""
    k16 = load_instance_bundle("nonudg_k16__unweighted")
    k33 = load_instance_bundle("nonudg_k33__unweighted")

    fig = plt.figure(figsize=(15.0, 9.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.85, 1.25], hspace=0.36, wspace=0.24)

    # =========================================================================
    # Top Row: K_{1,6} (7v -> 27 King's-grid atoms -> 0 kernel atoms, xi=100%)
    # =========================================================================
    # (a) Original K_{1,6} star graph
    ax = fig.add_subplot(gs[0, 0])
    angles = np.deg2rad([90, 30, -30, -90, -150, 150])
    k16_orig_pos = [(0.0, 0.0)] + [(float(np.cos(a)), float(np.sin(a))) for a in angles]
    draw_edges(ax, k16_orig_pos, [(0, i) for i in range(1, 7)], color=C_SLATE_MID, lw=1.4, alpha=0.85, zorder=1)
    k16_exact = k16["meta"]["exact_orig_best_bits"]
    for i, (x, y) in enumerate(k16_orig_pos):
        is_mis = k16_exact[i] == 1
        fc = C_EMERALD if is_mis else C_SLATE_FAINT
        ec = "#064E3B" if is_mis else C_SLATE_DARK
        tc = "white" if is_mis else C_SLATE_DARK
        ax.scatter([x], [y], s=290, facecolor=fc, edgecolor=ec, linewidths=1.6 if is_mis else 1.2, zorder=3)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")
    ax.set_title("(a) Original Non-UDG $K_{1,6}$ Star\n(N = 7, M = 6, Exact MIS = 6 leaves)")

    # Note: K_{1,6} King's grid spans x=[3..5], y=[6..27]. Rotate 90 deg (y, x) to lay horizontally!
    k16_rot_pos = [(y, x) for x, y, _ in k16["coords"]]
    k16_centers = set(k16["meta"]["center_atoms"])
    k16_ancillas = [i for i in range(k16["n_emb"]) if i not in k16_centers]
    k16_center_list = k16["meta"]["center_atoms"]
    k16_active_centers = {k16_center_list[idx] for idx, b in enumerate(k16["decoded"]["decoded_bits"]) if b == 1}

    # (b) King's-grid gadget (27 atoms, 31 edges)
    ax = fig.add_subplot(gs[0, 1])
    draw_edges(ax, k16_rot_pos, k16["emb_edges"], color=C_SLATE_MID, lw=1.25, alpha=0.85, zorder=1)
    ax.scatter([k16_rot_pos[i][0] for i in k16_ancillas], [k16_rot_pos[i][1] for i in k16_ancillas],
               s=65, facecolor=C_BLUE_SOFT, edgecolor="#1E40AF", linewidths=0.9, zorder=3)
    ax.scatter([k16_rot_pos[i][0] for i in k16_centers], [k16_rot_pos[i][1] for i in k16_centers],
               s=115, facecolor=C_GOLD, edgecolor=C_GOLD_DARK, linewidths=1.3, zorder=4)
    style_grid_axes(ax, (4.8, 28.2), (1.8, 9.2), [6, 10, 14, 18, 22, 26], [3, 4, 5],
                    "King's Grid y (rotated 90°)", "Grid x")
    ax.set_title("(b) King's-Grid Gadget for $K_{1,6}$\n(N = 27: 7 centers + 20 ancillas, M = 31)")

    # (c) After --preserve_udg: K=0 (all 27 deleted) & double-lifted solution (16 -> 6)
    ax = fig.add_subplot(gs[0, 2])
    draw_edges(ax, k16_rot_pos, k16["emb_edges"], color="#CBD5E1", lw=0.95, alpha=0.7, linestyle=":", zorder=1)
    lifted_k16 = k16["lifted"]
    for i, (px, py) in enumerate(k16_rot_pos):
        # All 27 atoms are reduced (K=0), so draw dashed hollow ring on every position
        ax.scatter([px], [py], s=95, facecolor="none", edgecolor="#94A3B8", linewidths=1.1, linestyle="--", zorder=2)
        if lifted_k16[i] == 1:
            ax.scatter([px], [py], s=50, facecolor=C_EMERALD, edgecolor="#064E3B", linewidths=0.9, zorder=3)
        if i in k16_active_centers:
            ax.scatter([px], [py], s=145, facecolor="none", edgecolor=C_GOLD, linewidths=2.0, zorder=4)
    add_badge(ax, "Kernel K = 0 (100% reduced)\nLifted MIS = 16 -> Decoded = 6", loc="upper center")
    style_grid_axes(ax, (4.8, 28.2), (1.8, 9.2), [6, 10, 14, 18, 22, 26], [3, 4, 5],
                    "King's Grid y (rotated 90°)", "Grid x")
    ax.set_title(r"(c) Reduced $K$ = 0 ($\xi$ = 100%) & Double-Lifted MIS" + "\n(Tree Gadget Fully Eliminated, Exact MIS = 6)")

    # =========================================================================
    # Bottom Row: K_{3,3} (6v -> 50 King's-grid atoms -> 47 kernel atoms, xi=6%)
    # =========================================================================
    # (d) Original K_{3,3} bipartite graph
    ax = fig.add_subplot(gs[1, 0])
    k33_orig_pos = [(-0.85, 0.9), (-0.85, 0.0), (-0.85, -0.9), (0.85, 0.9), (0.85, 0.0), (0.85, -0.9)]
    draw_edges(ax, k33_orig_pos, k33["meta"]["orig_edges"], color=C_SLATE_MID, lw=1.35, alpha=0.82, zorder=1)
    k33_exact = k33["meta"]["exact_orig_best_bits"]
    for i, (x, y) in enumerate(k33_orig_pos):
        is_mis = k33_exact[i] == 1
        fc = C_EMERALD if is_mis else C_SLATE_FAINT
        ec = "#064E3B" if is_mis else C_SLATE_DARK
        tc = "white" if is_mis else C_SLATE_DARK
        ax.scatter([x], [y], s=300, facecolor=fc, edgecolor=ec, linewidths=1.6 if is_mis else 1.2, zorder=3)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc, zorder=4)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")
    ax.set_title("(d) Original Non-Planar Non-UDG $K_{3,3}$\n(N = 6, M = 9, Exact MIS = 3)")

    k33_pos = [(x, y) for x, y, _ in k33["coords"]]
    k33_centers = set(k33["meta"]["center_atoms"])
    k33_kept = k33["kept"]
    k33_del = set(k33["deleted"])
    k33_center_list = k33["meta"]["center_atoms"]
    k33_active_centers = {k33_center_list[idx] for idx, b in enumerate(k33["decoded"]["decoded_bits"]) if b == 1}

    # (e) King's-grid gadget after --preserve_udg (50 -> 47 atoms, 3 deleted)
    ax = fig.add_subplot(gs[1, 1])
    k33_surv_edges = [(u, v) for u, v in k33["emb_edges"] if u in k33_kept and v in k33_kept]
    k33_del_edges = [(u, v) for u, v in k33["emb_edges"] if u in k33_del or v in k33_del]
    draw_edges(ax, k33_pos, k33_del_edges, color="#CBD5E1", lw=0.9, alpha=0.65, linestyle=":", zorder=1)
    draw_edges(ax, k33_pos, k33_surv_edges, color=C_SLATE_MID, lw=1.15, alpha=0.85, zorder=2)
    surv_anc = [i for i in k33_kept if i not in k33_centers]
    surv_ctr = [i for i in k33_kept if i in k33_centers]
    ax.scatter([k33_pos[i][0] for i in k33_del], [k33_pos[i][1] for i in k33_del],
               s=85, facecolor="none", edgecolor="#94A3B8", linewidths=1.5, linestyle="--", zorder=3)
    ax.scatter([k33_pos[i][0] for i in surv_anc], [k33_pos[i][1] for i in surv_anc],
               s=65, facecolor=C_BLUE_SOFT, edgecolor="#1E40AF", linewidths=0.8, zorder=3)
    ax.scatter([k33_pos[i][0] for i in surv_ctr], [k33_pos[i][1] for i in surv_ctr],
               s=105, facecolor=C_BLUE_SOFT, edgecolor=C_GOLD, linewidths=2.2, zorder=4)
    style_grid_axes(ax, (2.2, 13.8), (11.6, 24.8), [4, 6, 8, 10, 12], [14, 16, 18, 20, 22, 24],
                    "King's Grid x", "King's Grid y")
    ax.set_title(r"(e) $K_{3,3}$ Gadget After --preserve_udg" + "\n" + r"(50 -> 47 atoms, 3 deleted, $\xi$ = 6.0%)")

    # (f) Double-lifted solution on King's grid (23 excited -> decoded MIS = 3)
    ax = fig.add_subplot(gs[1, 2])
    draw_edges(ax, k33_pos, k33["emb_edges"], color="#CBD5E1", lw=0.95, alpha=0.75, zorder=1)
    lifted_k33 = k33["lifted"]
    for i, (px, py) in enumerate(k33_pos):
        sel = lifted_k33[i] == 1
        if sel:
            ax.scatter([px], [py], s=72, facecolor=C_EMERALD, edgecolor="#064E3B", linewidths=1.0, zorder=3)
        elif i in k33_del:
            ax.scatter([px], [py], s=65, facecolor="#F8FAFC", edgecolor="#94A3B8", linewidths=1.0, linestyle="--", zorder=2)
        else:
            ax.scatter([px], [py], s=55, facecolor=C_SLATE_FAINT, edgecolor="#94A3B8", linewidths=0.7, zorder=2)
        if i in k33_active_centers:
            ax.scatter([px], [py], s=140, facecolor="none", edgecolor=C_GOLD, linewidths=2.2, zorder=4)
        elif i in k33_centers:
            ax.scatter([px], [py], s=110, facecolor="none", edgecolor=C_GOLD_DARK, linewidths=1.1, zorder=4)
    add_badge(ax, "Lifted Emb MIS = 23 (opt) | Decoded MIS = 3 (exact)", loc="lower center")
    style_grid_axes(ax, (2.2, 13.8), (11.6, 24.8), [4, 6, 8, 10, 12], [14, 16, 18, 20, 22, 24],
                    "King's Grid x", "King's Grid y")
    ax.set_title("(f) Double-Lifted Solution on King's Grid\n(23 Excited Atoms -> Decoded Exact MIS = 3)")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Center Atom (Gold Fill/Ring)", markerfacecolor=C_GOLD, markeredgecolor=C_GOLD_DARK, markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Ancilla / Kernel Atom", markerfacecolor=C_BLUE_SOFT, markeredgecolor="#1E40AF", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="Deleted / Reduced Atom", markerfacecolor="none", markeredgecolor="#94A3B8", markeredgewidth=1.4, markersize=8),
        Line2D([0], [0], marker="o", color="w", label="MIS / Excited Atom", markerfacecolor=C_EMERALD, markeredgecolor="#064E3B", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="Decoded Active Center", markerfacecolor="none", markeredgecolor=C_GOLD, markeredgewidth=2.1, markersize=9),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=5, frameon=True, edgecolor="#CBD5E1")

    fig.suptitle(
        "Non-UDG Graphs Embedded on King's Grid: Tree ($K_{1,6}$) vs. Non-Planar Cyclic ($K_{3,3}$) Gadgets",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(top=0.89, bottom=0.10, left=0.04, right=0.98)

    saved = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig2_nonudg_grid_gadgets.{ext}"
        fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def make_fig3(out_dir: Path) -> List[Path]:
    """Figure 3: Benchmark Overview from benchmark_summary.json."""
    rows = json.loads((BASE_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    by_key = {(r["name"], r["mode"]): r for r in rows}

    instances = [
        ("diamond", "diamond", True),
        ("grid_udg_3x3_rb142", "grid_3x3", True),
        ("grid_udg_4x4_r75_rb2", "grid_4x4_rb2", True),
        ("grid_udg_5x5_r80_rb2", "grid_5x5_rb2", True),
        ("nonudg_k16", "$K_{1,6}$", False),
        ("nonudg_k33", "$K_{3,3}$", False),
        ("nonudg_petersen", "Petersen", False),
        ("nonudg_er_n12", "ER-12", False),
        ("nonudg_er_n18", "ER-18", False),
        ("nonudg_er_n25", "ER-25", False),
    ]

    x = np.arange(len(instances))
    labels = [lbl for _, lbl, _ in instances]

    n_orig = np.array([by_key[(nm, "unweighted")]["n_orig"] for nm, _, _ in instances], dtype=float)
    n_emb_unw = np.array([by_key[(nm, "unweighted")]["n_emb"] for nm, _, _ in instances], dtype=float)
    k_gad_unw = np.array([by_key[(nm, "unweighted")]["kernel_n"] for nm, _, _ in instances], dtype=float)
    k_native = np.array(
        [by_key[(nm, "native")]["kernel_n"] if is_udg else np.nan for nm, _, is_udg in instances],
        dtype=float,
    )

    xi_native = np.array(
        [by_key[(nm, "native")]["reduction_xi_pct"] if is_udg else np.nan for nm, _, is_udg in instances],
        dtype=float,
    )
    xi_unw = np.array([by_key[(nm, "unweighted")]["reduction_xi_pct"] for nm, _, _ in instances], dtype=float)
    xi_w = np.array([by_key[(nm, "weighted")]["reduction_xi_pct"] for nm, _, _ in instances], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # --- Left Panel: Atom counts (log y-axis) ---
    w = 0.20
    # Use 4 bar slots for UDG instances, 3 bar slots centered for Non-UDG instances
    offsets_4 = (-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w)

    # Plot Original N
    x_orig = np.array([xi + (offsets_4[0] if is_udg else -w) for xi, (_, _, is_udg) in zip(x, instances)])
    ax1.bar(x_orig, n_orig, width=w, color=C_SLATE_DARK, edgecolor="white", linewidth=0.5, label="Original $N$", zorder=3)

    # Plot Native UDG Kernel N_K (where applicable)
    udg_mask = np.array([is_udg for _, _, is_udg in instances])
    x_nat = x[udg_mask] + offsets_4[1]
    k_nat_vals = k_native[udg_mask]
    pos_nat = k_nat_vals > 0
    if np.any(pos_nat):
        ax1.bar(x_nat[pos_nat], k_nat_vals[pos_nat], width=w, color=C_TEAL, edgecolor="white", linewidth=0.5, label="Native UDG Kernel $N_K$", zorder=3)
    else:
        ax1.bar([], [], width=w, color=C_TEAL, label="Native UDG Kernel $N_K$")
    for xv, val in zip(x_nat, k_nat_vals):
        if val == 0:
            ax1.bar([xv], [0.82], width=w, facecolor="none", edgecolor=C_TEAL, linewidth=1.1, linestyle="--", zorder=3)
            ax1.text(xv, 0.90, "0", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)
        else:
            ax1.text(xv, val * 1.12, f"{int(val)}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)

    # Plot Gadget N_emb (unweighted)
    x_emb = np.array([xi + (offsets_4[2] if is_udg else 0.0) for xi, (_, _, is_udg) in zip(x, instances)])
    ax1.bar(x_emb, n_emb_unw, width=w, color=C_BLUE_SOFT, edgecolor="white", linewidth=0.5, label="Gadget $N_{\\mathrm{emb}}$ (Unweighted)", zorder=3)

    # Plot Gadget Kernel N_K (unweighted)
    x_kgad = np.array([xi + (offsets_4[3] if is_udg else w) for xi, (_, _, is_udg) in zip(x, instances)])
    pos_kgad = k_gad_unw > 0
    ax1.bar(x_kgad[pos_kgad], k_gad_unw[pos_kgad], width=w, color=C_GOLD, edgecolor="white", linewidth=0.5, label="Gadget Kernel $N_K$ (--preserve_udg)", zorder=3)
    for xv, val in zip(x_kgad, k_gad_unw):
        if val == 0:
            ax1.bar([xv], [0.82], width=w, facecolor="none", edgecolor=C_GOLD_DARK, linewidth=1.1, linestyle="--", zorder=3)
            ax1.text(xv, 0.90, "0", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GOLD_DARK)

    # Annotate Original N and N_emb (plus K_gad where it differs meaningfully)
    for xv, val in zip(x_orig, n_orig):
        ax1.text(xv, val * 1.12, f"{int(val)}", ha="center", va="bottom", fontsize=7.2, color=C_SLATE_DARK)
    for i, (xv_e, val_e, xv_k, val_k) in enumerate(zip(x_emb, n_emb_unw, x_kgad, k_gad_unw)):
        if val_k > 0 and abs(val_e - val_k) / val_e > 0.05:
            ax1.text(xv_e - 0.03, val_e * 1.13, f"{int(val_e)}", ha="center", va="bottom", fontsize=6.8, color="#1D4ED8")
            ax1.text(xv_k + 0.06, val_k * 1.07, f"{int(val_k)}", ha="center", va="bottom", fontsize=6.8, color=C_GOLD_DARK)
        elif val_k > 0:
            # Nearly identical heights: place single clean centered label over the pair
            xm = 0.5 * (xv_e + xv_k)
            ym = max(val_e, val_k) * 1.12
            lbl = f"{int(val_e)}" if val_e == val_k else f"{int(val_e)}/{int(val_k)}"
            ax1.text(xm, ym, lbl, ha="center", va="bottom", fontsize=7.0, color="#1E3A8A")
        else:
            ax1.text(xv_e, val_e * 1.12, f"{int(val_e)}", ha="center", va="bottom", fontsize=7.0, color="#1D4ED8")

    ax1.set_yscale("log")
    ax1.set_ylim(0.55, 4200)
    ax1.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax1.text(1.5, 2900, "Native UDG Instances", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_TEAL)
    ax1.text(6.5, 2900, "Non-UDG Instances", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_SLATE_MID)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right")
    ax1.set_ylabel("Atom / Vertex Count (log scale)")
    ax1.set_title("(a) Atom Count Blowup vs. UDG-Preserving Kernel Size")
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.65, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=True, edgecolor="#CBD5E1", fontsize=8.0)

    # --- Right Panel: Reduction Rate xi (%) ---
    w2 = 0.25
    x_r_nat = x[udg_mask] - w2
    x_r_unw = np.array([xi + (0.0 if is_udg else -0.5 * w2) for xi, (_, _, is_udg) in zip(x, instances)])
    x_r_w = np.array([xi + (w2 if is_udg else 0.5 * w2) for xi, (_, _, is_udg) in zip(x, instances)])

    ax2.bar(x_r_nat, xi_native[udg_mask], width=w2, color=C_TEAL, edgecolor="white", linewidth=0.5, label="Native UDG", zorder=3)
    ax2.bar(x_r_unw, xi_unw, width=w2, color=C_BLUE_SOFT, edgecolor="white", linewidth=0.5, label="Gadget (Unweighted)", zorder=3)
    ax2.bar(x_r_w, xi_w, width=w2, color=C_CORAL, edgecolor="white", linewidth=0.5, label="Gadget (Weighted)", zorder=3)

    for xv, val in zip(x_r_nat, xi_native[udg_mask]):
        ax2.text(xv, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL)
    for i, (xv_u, vu, xv_w, vw) in enumerate(zip(x_r_unw, xi_unw, x_r_w, xi_w)):
        if vu == 100.0 and vw == 100.0:
            ax2.text(0.5 * (xv_u + xv_w), 101.8, "100.0%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E3A8A")
            continue
        if vu == 0 and vw == 0:
            ax2.text(0.5 * (xv_u + xv_w), 1.5, "0%", ha="center", va="bottom", fontsize=6.8, color=C_SLATE_MID)
            continue
        if vu > 1.5:
            ax2.text(xv_u, vu + 1.8, f"{vu:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1D4ED8")
        elif vu > 0:
            ax2.text(xv_u, vu + 1.8, f"{vu:.1f}", ha="center", va="bottom", fontsize=6.6, color="#1D4ED8")
        else:
            ax2.text(xv_u, 1.5, "0", ha="center", va="bottom", fontsize=6.6, color=C_SLATE_MID)
        if vw > 1.5:
            ax2.text(xv_w, vw + 1.8, f"{vw:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#9F1239")
        elif vw > 0:
            ax2.text(xv_w, vw + 1.8, f"{vw:.1f}", ha="center", va="bottom", fontsize=6.6, color="#9F1239")
        else:
            ax2.text(xv_w, 1.5, "0", ha="center", va="bottom", fontsize=6.6, color=C_SLATE_MID)

    ax2.set_ylim(0, 114)
    ax2.axvline(3.5, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax2.text(1.5, 110, "Native UDG Instances", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_TEAL)
    ax2.text(6.5, 110, "Non-UDG Instances", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_SLATE_MID)
    ax2.text(
        7.35,
        62,
        "Cyclic King's-grid gadgets:\n0% - 13.2% reduced\n(vs. 33.3% - 100% on native UDG & tree $K_{1,6}$)",
        ha="center",
        va="center",
        fontsize=8.0,
        color=C_SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
        zorder=5,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=24, ha="right")
    ax2.set_ylabel(r"Kernelization Reduction Rate $\xi$ (%)")
    ax2.set_title(r"(b) Reduction Rate $\xi$ (%): Native UDG vs. King's-Grid Gadgets")
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.65, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), frameon=True, edgecolor="#CBD5E1", fontsize=8.0)

    fig.suptitle(
        "UDG-Preserving Kernelization Benchmark: Atom Blowup & Reduction Rate Across 10 Representative Graphs",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])

    saved = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig3_benchmark_overview.{ext}"
        fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def main() -> None:
    configure_matplotlib()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    outputs: List[Path] = []
    outputs.extend(make_fig1(FIGURES_DIR))
    outputs.extend(make_fig2(FIGURES_DIR))
    outputs.extend(make_fig3(FIGURES_DIR))

    for p in outputs:
        size_bytes = p.stat().st_size
        print(f"Created {p} ({size_bytes} bytes)")


if __name__ == "__main__":
    main()

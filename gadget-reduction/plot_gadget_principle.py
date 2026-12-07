#!/usr/bin/env python3
"""
plot_gadget_principle.py

Generate publication schematic fig_gadget_principle.{png,pdf} illustrating:
  (a) Non-planar logical crossing in arbitrary weighted graphs
  (b) 2D King's-grid mapping primitives (copy-line chain, crossing/turn ancillas, logical centers)
  (c) Weight-scaled detuning ramp hierarchy explaining copy-line early freeze-out
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"

C_CEN = "#1f4e79"    # Navy: logical center atoms
C_CH = "#d95f02"     # Orange: copy-line chain ancillas
C_END = "#1b9e77"    # Teal: endpoint / turn compensation ancillas
C_GRID = "#636363"   # Slate: blockade / grid links
C_LIGHT = "#CBD5E1"
C_TEXT = "#0F172A"
C_SUB = "#475569"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _draw_node(ax: plt.Axes, x: float, y: float, r: float, color: str, label: str = "",
               text_color: str = "white", fontsize: float = 7.4, zorder: int = 5) -> None:
    circ = Circle((x, y), r, facecolor=color, edgecolor="white", linewidth=1.0, zorder=zorder)
    ax.add_patch(circ)
    if label:
        ax.text(x, y, label, ha="center", va="center", color=text_color,
                fontsize=fontsize, fontweight="bold", zorder=zorder + 1)


def main() -> None:
    configure_matplotlib()
    fig = plt.figure(figsize=(10.6, 3.65), dpi=220, facecolor="white")
    ax0 = fig.add_axes([0.02, 0.17, 0.24, 0.71])
    ax1 = fig.add_axes([0.31, 0.17, 0.31, 0.71])
    ax2 = fig.add_axes([0.74, 0.15, 0.24, 0.73])
    axes = [ax0, ax1, ax2]

    # ------------------------------------------------------------------
    # (a) Non-Planar Logical Crossing
    # ------------------------------------------------------------------
    ax0 = axes[0]
    ax0.set_xlim(-0.25, 3.25)
    ax0.set_ylim(-0.35, 3.25)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title("(a) Non-Planar Logical Graph", pad=7, color=C_TEXT)

    pos_a = {
        "u": (0.45, 2.55),
        "v": (2.55, 0.55),
        "x": (0.45, 0.55),
        "y": (2.55, 2.55),
    }
    # Logical non-planar crossing edges (u,v) and (x,y), plus perimeter edges
    ax0.plot([pos_a["u"][0], pos_a["v"][0]], [pos_a["u"][1], pos_a["v"][1]],
             color="#DC2626", lw=2.1, zorder=2)
    ax0.plot([pos_a["x"][0], pos_a["y"][0]], [pos_a["x"][1], pos_a["y"][1]],
             color="#DC2626", lw=2.1, zorder=2)
    ax0.plot([pos_a["u"][0], pos_a["y"][0]], [pos_a["u"][1], pos_a["y"][1]],
             color=C_GRID, lw=1.2, ls="--", zorder=1)
    ax0.plot([pos_a["u"][0], pos_a["x"][0]], [pos_a["u"][1], pos_a["x"][1]],
             color=C_GRID, lw=1.2, ls="--", zorder=1)
    ax0.plot([pos_a["x"][0], pos_a["v"][0]], [pos_a["x"][1], pos_a["v"][1]],
             color=C_GRID, lw=1.2, ls="--", zorder=1)

    # Crossing marker
    cx, cy = 1.50, 1.55
    ax0.scatter([cx], [cy], s=110, facecolors="#FEF2F2", edgecolors="#DC2626",
                linewidths=1.4, zorder=4)
    ax0.text(cx, cy + 0.34, "Non-UDG edge\ncrossing", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold", color="#B91C1C",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F5", edgecolor="#FCA5A5", lw=0.7))

    for name, (px, py) in pos_a.items():
        _draw_node(ax0, px, py, 0.25, C_CEN, name, fontsize=8.8, zorder=6)
    ax0.text(0.45, 2.95, r"$w_u$", ha="center", va="bottom", fontsize=7.8, color=C_CEN, fontweight="bold")
    ax0.text(2.55, 2.95, r"$w_y$", ha="center", va="bottom", fontsize=7.8, color=C_CEN, fontweight="bold")
    ax0.text(0.45, 0.14, r"$w_x$", ha="center", va="top", fontsize=7.8, color=C_CEN, fontweight="bold")
    ax0.text(2.55, 0.14, r"$w_v$", ha="center", va="top", fontsize=7.8, color=C_CEN, fontweight="bold")

    ax0.text(1.50, -0.25, "Direct 2D blockade cannot\nembed crossing links",
             ha="center", va="top", fontsize=7.5, color=C_SUB, style="italic")

    # ------------------------------------------------------------------
    # (b) King's-Grid Copy-Line & Crossing Gadgets
    # ------------------------------------------------------------------
    ax1 = axes[1]
    ax1.set_xlim(-0.55, 6.55)
    ax1.set_ylim(-0.65, 4.75)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("(b) King's-Grid Mapping Primitives", pad=7, color=C_TEXT)

    # Background King's-grid subtle lattice dots
    gx, gy = np.meshgrid(np.arange(0, 7), np.arange(0, 5))
    ax1.scatter(gx.ravel(), gy.ravel(), s=12, color="#E2E8F0", zorder=0)

    # Shaded Crossing-with-edge gadget core box around (2..4, 1..3)
    cross_box = FancyBboxPatch(
        (2.35, 1.35), 1.30, 1.30,
        boxstyle="round,pad=0.12",
        facecolor="#FFF7ED", edgecolor=C_CH, linestyle="--", linewidth=1.2, zorder=1
    )
    ax1.add_patch(cross_box)
    ax1.annotate(
        "Crossing-with-edge\ngadget tile",
        xy=(2.35, 2.65), xytext=(1.22, 3.85),
        ha="center", va="center", fontsize=7.2, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_CH, lw=0.95),
        zorder=7,
    )

    # Blockade radius circle illustrative around node (1,2)
    rb_circ = Circle((1.0, 2.0), 1.48, facecolor="#EFF6FF", edgecolor="#60A5FA",
                     linestyle=":", linewidth=1.1, alpha=0.42, zorder=0)
    ax1.add_patch(rb_circ)
    ax1.annotate(
        r"$R_b$", xy=(1.0 + 1.48 * np.cos(np.pi * 0.72), 2.0 + 1.48 * np.sin(np.pi * 0.72)),
        xytext=(-0.20, 3.45), ha="center", va="center", fontsize=7.6, color="#1D4ED8", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#3B82F6", lw=0.85),
    )

    # Horizontal copy line (u): logical center at (0,2), chain ancillas at (1,2),(2,2),(3,2),(4,2), endpoint at (5,2)
    horiz_nodes = [
        (0.0, 2.0, "center", "c"),
        (1.0, 2.0, "chain", "a"),
        (2.0, 2.0, "chain", "a"),
        (3.0, 2.0, "chain", "a"),
        (4.0, 2.0, "chain", "a"),
        (5.0, 2.0, "end", "e"),
    ]
    # Vertical / turn copy line (x): logical center at (3,0), chain at (3,1),(3,2 shared/bypass offset),(3,3), turn/end at (4,4)
    vert_nodes = [
        (3.0, 0.0, "center", "c"),
        (3.0, 1.0, "chain", "a"),
        (3.0, 3.0, "chain", "a"),
        (3.0, 4.0, "chain", "a"),
        (4.0, 4.0, "end", "e"),
    ]

    # Orthogonal blockade edges along copy lines
    for i in range(len(horiz_nodes) - 1):
        x0, y0, _, _ = horiz_nodes[i]
        x1, y1, _, _ = horiz_nodes[i + 1]
        ax1.plot([x0, x1], [y0, y1], color=C_GRID, lw=1.6, zorder=2)
    v_chain_coords = [(3.0, 0.0), (3.0, 1.0), (3.0, 2.0), (3.0, 3.0), (3.0, 4.0), (4.0, 4.0)]
    for i in range(len(v_chain_coords) - 1):
        x0, y0 = v_chain_coords[i]
        x1, y1 = v_chain_coords[i + 1]
        ax1.plot([x0, x1], [y0, y1], color=C_GRID, lw=1.6, zorder=2)

    # Diagonal King's-grid blockade inside crossing tile
    diag_edges = [
        ((2.0, 2.0), (3.0, 3.0)),
        ((2.0, 2.0), (3.0, 1.0)),
        ((4.0, 2.0), (3.0, 3.0)),
        ((4.0, 2.0), (3.0, 1.0)),
    ]
    for (x0, y0), (x1, y1) in diag_edges:
        ax1.plot([x0, x1], [y0, y1], color="#DC2626", lw=1.25, ls=":", zorder=2)

    role_colors = {"center": C_CEN, "chain": C_CH, "end": C_END}
    for x, y, role, sym in horiz_nodes + vert_nodes:
        _draw_node(ax1, x, y, 0.23, role_colors[role], sym, fontsize=7.6, zorder=5)

    ax1.text(0.0, 1.48, "Center\n($w_c$)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_CEN)
    ax1.text(5.12, 1.48, "Endpoint\n($w_{\\mathrm{end}}$)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_END)
    ax1.text(4.65, 3.98, "Turn\ncomp.", ha="left", va="center", fontsize=7.1, fontweight="bold", color=C_END)
    ax1.text(1.50, 0.28, "Copy-line chain\n($w_{\\mathrm{chain}} > w_c$)", ha="center", va="top",
             fontsize=7.3, fontweight="bold", color=C_CH)

    leg_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CEN, markersize=6.5, label=r"Logical center ($w_c$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CH, markersize=6.5, label=r"Copy-line chain ($w_{\mathrm{chain}}$)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_END, markersize=6.5, label=r"Endpoint/turn ($w_{\mathrm{end}}=w_{\mathrm{chain}}/2$)"),
    ]
    ax1.legend(handles=leg_b, loc="lower left", bbox_to_anchor=(-0.06, -0.22),
               ncol=1, frameon=True, edgecolor=C_LIGHT, fontsize=6.9, handletextpad=0.3, borderpad=0.3)

    # ------------------------------------------------------------------
    # (c) Weight Hierarchy & Copy-Line Early Freeze-Out
    # ------------------------------------------------------------------
    ax2 = axes[2]
    ax2.set_title("(c) Weight Hierarchy & Early Freeze-Out", pad=7, color=C_TEXT)
    t_norm = np.linspace(0.0, 1.0, 200)
    delta_base = -4.0 + 20.0 * t_norm  # -4 -> +16 MHz

    d_chain = 1.00 * delta_base
    d_center = 0.70 * delta_base
    d_end = 0.50 * delta_base

    ax2.axvspan(0.32, 0.70, color="#FEF3C7", alpha=0.55, zorder=0)
    ax2.axhline(0.0, color="#94A3B8", ls=":", lw=1.0, zorder=1)
    ax2.plot(t_norm, d_chain, color=C_CH, lw=2.1, label=r"Chain ($\tilde{w}_{\mathrm{chain}}=1.00$)", zorder=4)
    ax2.plot(t_norm, d_center, color=C_CEN, lw=2.1, label=r"Center ($\tilde{w}_c=0.70$)", zorder=3)
    ax2.plot(t_norm, d_end, color=C_END, lw=1.8, ls="--", label=r"Endpoint ($\tilde{w}_{\mathrm{end}}=0.50$)", zorder=2)

    # Highlight mid-quench gap triggering early freeze-out
    t_mark = 0.55
    y_ch_m = 1.00 * (-4.0 + 20.0 * t_mark)
    y_ce_m = 0.70 * (-4.0 + 20.0 * t_mark)
    ax2.annotate(
        "", xy=(t_mark, y_ch_m), xytext=(t_mark, y_ce_m),
        arrowprops=dict(arrowstyle="<->", color="#B91C1C", lw=1.15),
        zorder=5,
    )
    ax2.annotate(
        "Chain freezes\nahead of center",
        xy=(t_mark, 0.5 * (y_ch_m + y_ce_m)), xytext=(0.24, 9.8),
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#FDBA74", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_CH, lw=0.9),
        zorder=6,
    )

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-5.2, 17.5)
    ax2.set_xlabel(r"Normalized Time $t / T_{\max}$")
    ax2.set_ylabel(r"Linear Ramp $\tilde{w}_i \Delta_{\mathrm{base}}(t)/2\pi$ (MHz)")
    ax2.grid(True, linestyle=":", linewidth=0.6, color=C_LIGHT, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, edgecolor=C_LIGHT, fontsize=7.1, borderpad=0.3)

    # Inter-panel flow arrows in figure coordinates using actual rendered bboxes
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()

    b0 = ax0.get_position()
    b1 = ax1.get_position()
    ylab_disp = ax2.yaxis.label.get_window_extent(renderer=renderer)
    ylab_fig = inv_fig.transform_bbox(ylab_disp)

    # Panel (a) -> Panel (b)
    fig.add_artist(FancyArrowPatch(
        (b0.x1 + 0.008, 0.54), (b1.x0 - 0.010, 0.54),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=13,
        color="#334155", linewidth=1.35, zorder=10,
    ))
    # Panel (b) -> Panel (c), terminating cleanly just left of panel (c)'s y-axis label
    x_start_12 = b1.x1 + 0.010
    x_end_12 = ylab_fig.x0 - 0.012
    assert x_end_12 > x_start_12 + 0.015, f"Insufficient gap for arrow: {x_start_12:.3f} -> {x_end_12:.3f}"
    fig.add_artist(FancyArrowPatch(
        (x_start_12, 0.54), (x_end_12, 0.54),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=13,
        color="#334155", linewidth=1.35, zorder=10,
    ))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = FIGURES_DIR / f"fig_gadget_principle.{ext}"
        fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
        print(f"Created {out_path} ({out_path.stat().st_size} bytes)")
    plt.close(fig)


if __name__ == "__main__":
    main()

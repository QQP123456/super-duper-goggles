#!/usr/bin/env python3
"""
plot_planB_results.py

Generate publication-quality Figure 6 (PNG at 220 dpi and PDF) summarizing
Plan B (Macro-Scale Hardware Noise Survival & Monte Carlo Defect-Injection
Decoding Robustness):
  - figures/fig6_planB_noise_and_defects.png
  - figures/fig6_planB_noise_and_defects.pdf
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = BASE_DIR / "planB_summary.json"
FIGURES_DIR = BASE_DIR / "figures"

# Consistent colorblind-friendly palette
C_R0 = "#1E293B"        # Dark slate: Route 0 Direct
C_R2_UNR = "#F59E0B"    # Amber/Gold: Route 2 w/ struction
C_R2_UNR_DARK = "#B45309"
C_R2_PL = "#0D9488"     # Teal: Route 2 Pure-Local (no struction)
C_BLUE = "#2563EB"
C_CORAL = "#E11D48"
C_SLATE_MID = "#64748B"
C_SLATE_LIGHT = "#CBD5E1"
C_SLATE_FAINT = "#E2E8F0"


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.8,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.4,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.0,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_panel_a(ax: plt.Axes, data: dict[str, Any]) -> None:
    """Panel (a): Analytical no-defect survival S(eps) = (1 - eps)^N_emb vs eps."""
    eps_vals = np.array(data["constants"]["eps_grid"], dtype=float)
    eps_dense = np.logspace(np.log10(1e-4), np.log10(5e-3), 120)

    surv_by_name = {r["instance"]: r for r in data["analytical_survival_15_instances"]}
    abl = data["struction_vs_pure_local_ablation"]

    # 1. ba_n30_m2_w: R0 (765) vs R2 (0 -> S=1.0)
    n_ba_r0 = surv_by_name["ba_n30_m2_w"]["n_emb_direct"]
    ax.plot(eps_dense, (1.0 - eps_dense) ** n_ba_r0, color=C_R0, linestyle="--", lw=1.7, alpha=0.85, zorder=3)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_ba_r0, color=C_R0, marker="s", s=26, zorder=4)
    ax.axhline(1.0, color=C_R2_PL, linestyle="-", lw=2.2, zorder=4)
    ax.scatter(eps_vals, np.ones_like(eps_vals), color=C_R2_PL, marker="o", s=24, zorder=5)

    # 2. core30_periph36_w: R0 (2960) vs R2 struction (2135) vs R2 Pure-Local (1595)
    n_c36_r0 = abl["core30_periph36_w"]["route0"]["n_emb"]
    n_c36_r2u = abl["core30_periph36_w"]["route2_unrestricted"]["n_emb"]
    n_c36_r2p = abl["core30_periph36_w"]["route2_pure_local"]["n_emb"]

    ax.plot(eps_dense, (1.0 - eps_dense) ** n_c36_r0, color=C_R0, linestyle="-", lw=1.8, zorder=3)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_c36_r0, color=C_R0, marker="o", s=26, zorder=4)

    ax.plot(eps_dense, (1.0 - eps_dense) ** n_c36_r2u, color=C_R2_UNR_DARK, linestyle="-", lw=1.8, zorder=3)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_c36_r2u, color=C_R2_UNR, edgecolor=C_R2_UNR_DARK, marker="^", s=34, zorder=4)

    ax.plot(eps_dense, (1.0 - eps_dense) ** n_c36_r2p, color=C_R2_PL, linestyle="-", lw=2.1, zorder=4)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_c36_r2p, color=C_R2_PL, marker="D", s=26, zorder=5)

    # 3. er_n55_p14_w: R0 (7296) vs R2 struction (5898)
    n_er55_r0 = surv_by_name["er_n55_p14_w"]["n_emb_direct"]
    n_er55_r2 = surv_by_name["er_n55_p14_w"]["n_emb_route2"]
    ax.plot(eps_dense, (1.0 - eps_dense) ** n_er55_r0, color=C_R0, linestyle=":", lw=1.6, zorder=2)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_er55_r0, color=C_R0, marker="v", s=26, zorder=3)

    ax.plot(eps_dense, (1.0 - eps_dense) ** n_er55_r2, color=C_R2_UNR_DARK, linestyle=":", lw=1.8, zorder=3)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_er55_r2, color=C_R2_UNR, edgecolor=C_R2_UNR_DARK, marker="v", s=28, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(9e-5, 6.2e-3)
    ax.set_ylim(3e-17, 180.0)
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1.0])
    ax.grid(True, which="major", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel(r"Single-atom error rate $\epsilon$")
    ax.set_ylabel(r"No-defect survival $S(\epsilon) = (1 - \epsilon)^{N_{\mathrm{emb}}}$")
    ax.set_title("(a) Macro-Scale Hardware Survival & BBR Coherence Gain", pad=8)

    # Direct survival-gain annotations (placed in clean whitespace regions)
    # 1) ba_n30_m2_w: 0.0216 -> 1.0 (46.3x; BBR 7.24e8x)
    ax.annotate(
        "",
        xy=(4.85e-3, 0.90),
        xytext=(4.85e-3, (1.0 - 5e-3) ** n_ba_r0 * 1.25),
        arrowprops=dict(arrowstyle="<->", color=C_R2_PL, lw=1.25),
    )
    ax.annotate(
        "ba_n30_m2_w: 46.3x (BBR: 7.2e8x)",
        xy=(4.85e-3, 1.2),
        xytext=(2.1e-3, 22.0),
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=C_R2_PL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=C_R2_PL, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_R2_PL, lw=1.0),
    )

    # 2) core30_periph36_w: R0 3.60e-7 -> R2_PL 3.37e-4 (936x)
    y_c36_r0 = (1.0 - 5e-3) ** n_c36_r0
    y_c36_r2p = (1.0 - 5e-3) ** n_c36_r2p
    ax.annotate(
        "",
        xy=(4.85e-3, y_c36_r2p * 0.85),
        xytext=(4.85e-3, y_c36_r0 * 1.25),
        arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=1.25),
    )
    ax.annotate(
        "core30_periph36_w\nR2(PL) vs R0: 936x\n(BBR: 6.4e15x)",
        xy=(4.75e-3, 1.5e-5),
        xytext=(2.65e-3, 1.2e-7),
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )

    # 3) er_n55_p14_w: 1.31e-16 -> 1.45e-13 (1,105x; BBR 1.55e16x)
    y_er55_r0 = (1.0 - 5e-3) ** n_er55_r0
    y_er55_r2 = (1.0 - 5e-3) ** n_er55_r2
    ax.annotate(
        "",
        xy=(4.85e-3, y_er55_r2 * 0.8),
        xytext=(4.85e-3, y_er55_r0 * 1.5),
        arrowprops=dict(arrowstyle="<->", color=C_CORAL, lw=1.25),
    )
    ax.text(
        4.35e-3,
        6.0e-15,
        "er_n55_p14_w\n1,105x (BBR: 1.6e16x)",
        ha="right",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=C_CORAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF1F2", edgecolor=C_CORAL, lw=0.7),
    )

    legend_handles = [
        Line2D([0], [0], color=C_R2_PL, lw=2.0, marker="o", markersize=4.5, label="ba_n30_m2_w R2 (N=0, S=1.0)"),
        Line2D([0], [0], color=C_R0, lw=1.6, ls="--", marker="s", markersize=4.5, label="ba_n30_m2_w R0 (N=765)"),
        Line2D([0], [0], color=C_R2_PL, lw=2.0, marker="D", markersize=4.5, label="core30_p36 R2 Pure-Local (1,595)"),
        Line2D([0], [0], color=C_R2_UNR_DARK, lw=1.7, marker="^", mfc=C_R2_UNR, markersize=5.0, label="core30_p36 R2 struction (2,135)"),
        Line2D([0], [0], color=C_R0, lw=1.7, marker="o", markersize=4.5, label="core30_p36 R0 Direct (2,960)"),
        Line2D([0], [0], color=C_R2_UNR_DARK, lw=1.6, ls=":", marker="v", mfc=C_R2_UNR, markersize=5.0, label="er_n55_p14_w R2 / R0 (5,898 vs 7,296)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor=C_SLATE_LIGHT,
        fontsize=7.2,
        ncol=1,
    )


def plot_panel_b(fig: plt.Figure, slot: matplotlib.gridspec.SubplotSpec, data: dict[str, Any]) -> None:
    """Panel (b): Ablation of Pure-Local (no struction) vs Unrestricted (struction on) vs Route 0."""
    abl = data["struction_vs_pure_local_ablation"]
    specs = [
        ("ba_n30_m2_w", "ba_n30_w"),
        ("core30_periph24_w", "core30_p24"),
        ("core30_periph36_w", "core30_p36"),
        ("er_n35_p22_w", "er_n35_w"),
        ("er_n45_p18_w", "er_n45_w"),
    ]
    labels = [lbl for _, lbl in specs]
    x = np.arange(len(specs), dtype=float)
    w = 0.255

    r0_n = np.array([abl[k]["route0"]["n_emb"] for k, _ in specs], dtype=float)
    r2u_n = np.array([abl[k]["route2_unrestricted"]["n_emb"] for k, _ in specs], dtype=float)
    r2p_n = np.array([abl[k]["route2_pure_local"]["n_emb"] for k, _ in specs], dtype=float)

    r0_res = np.array([abl[k]["route0"]["detuning_res"] for k, _ in specs], dtype=float)
    r2u_res = np.array([abl[k]["route2_unrestricted"]["detuning_res"] for k, _ in specs], dtype=float)
    r2p_res = np.array([abl[k]["route2_pure_local"]["detuning_res"] for k, _ in specs], dtype=float)

    sub_gs = slot.subgridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.14)
    ax_top = fig.add_subplot(sub_gs[0])
    ax_bot = fig.add_subplot(sub_gs[1], sharex=ax_top)

    # Top subplot: Atom counts n_emb
    ax_top.bar(x - w, r0_n, width=w, color=C_R0, edgecolor="white", lw=0.5, label="Route 0: Direct Gadget", zorder=3)
    ax_top.bar(x, r2u_n, width=w, color=C_R2_UNR, edgecolor=C_R2_UNR_DARK, lw=0.6, label="Route 2: struction ON", zorder=3)
    ax_top.bar(x + w, r2p_n, width=w, color=C_R2_PL, edgecolor="white", lw=0.5, label="Route 2: Pure-Local (no struction)", zorder=3)

    for xi, v0, v2u, v2p in zip(x, r0_n, r2u_n, r2p_n):
        ax_top.text(xi - w, v0 + 90, f"{int(v0)}", ha="center", va="bottom", fontsize=6.2, color=C_R0, fontweight="bold")
        if v2u == 0:
            ax_top.text(xi + 0.5 * w, 100, "0 (exact)", ha="center", va="bottom", fontsize=6.8, color=C_R2_PL, fontweight="bold")
        else:
            ax_top.text(xi, v2u + 90, f"{int(v2u)}", ha="center", va="bottom", fontsize=6.2, color=C_R2_UNR_DARK, fontweight="bold")
            ax_top.text(xi + w + 0.04, v2p + 90, f"{int(v2p)}", ha="center", va="bottom", fontsize=6.2, color=C_R2_PL, fontweight="bold")

    ax_top.set_ylim(0, 5200)
    ax_top.yaxis.set_major_locator(FixedLocator([0, 1500, 3000, 4500]))
    ax_top.yaxis.set_major_formatter(FixedFormatter(["0", "1.5k", "3.0k", "4.5k"]))
    ax_top.grid(True, axis="y", linestyle=":", linewidth=0.6, color=C_SLATE_LIGHT, zorder=0)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.set_ylabel(r"King's-grid $N_{\mathrm{emb}}$")
    ax_top.set_title("(b) Pure-Local vs struction Ablation: Atom Count & Detuning Resolution", pad=8)
    ax_top.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_SLATE_LIGHT, fontsize=7.3)

    # Bottom subplot: Logical detuning resolution 1/(2*max_w)
    # For ba_n30_m2_w (empty kernel), show R0 bar and mark R2 as N/A (n_k=0)
    ax_bot.bar(x - w, r0_res, width=w, color=C_R0, edgecolor="white", lw=0.5, zorder=3)
    mask_ne = np.array([abl[k]["route2_unrestricted"]["n_k"] > 0 for k, _ in specs])
    ax_bot.bar(x[mask_ne], r2u_res[mask_ne], width=w, color=C_R2_UNR, edgecolor=C_R2_UNR_DARK, lw=0.6, zorder=3)
    ax_bot.bar(x[mask_ne] + w, r2p_res[mask_ne], width=w, color=C_R2_PL, edgecolor="white", lw=0.5, zorder=3)

    for xi, ne, v0, v2u, v2p in zip(x, mask_ne, r0_res, r2u_res, r2p_res):
        if not ne:
            ax_bot.text(xi - w, v0 + 0.0022, ".050", ha="center", va="bottom", fontsize=6.5, color=C_R0)
            ax_bot.text(xi + 0.55 * w, 0.015, "N/A\n($n_K$=0)", ha="center", va="bottom", fontsize=6.8, color=C_R2_PL, fontweight="bold")
        elif abs(v0 - v2u) < 1e-6 and abs(v0 - v2p) < 1e-6:
            ax_bot.text(xi, v0 + 0.0028, "0.050 (all 3)", ha="center", va="bottom", fontsize=6.8, color=C_R0, fontweight="bold")
        else:
            ax_bot.text(xi - w, v0 + 0.0022, f"{v0:.3f}"[1:], ha="center", va="bottom", fontsize=6.5, color=C_R0)
            ax_bot.text(xi, v2u + 0.0022, f"{v2u:.3f}"[1:], ha="center", va="bottom", fontsize=6.5, color=C_R2_UNR_DARK, fontweight="bold")
            ax_bot.text(xi + w, v2p + 0.0022, f"{v2p:.3f}"[1:], ha="center", va="bottom", fontsize=6.5, color=C_R2_PL, fontweight="bold")

    # Highlight 2x detuning degradation on er_n35_w and er_n45_w
    for idx_er in (3, 4):
        ax_bot.annotate(
            "2x finer res.",
            xy=(x[idx_er] + w, r2p_res[idx_er] + 0.012),
            xytext=(x[idx_er] + 0.04, r2p_res[idx_er] + 0.028),
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=C_CORAL,
            arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.9),
        )

    ax_bot.set_ylim(0, 0.115)
    ax_bot.yaxis.set_major_locator(FixedLocator([0.0, 0.025, 0.050, 0.075, 0.100]))
    ax_bot.grid(True, axis="y", linestyle=":", linewidth=0.6, color=C_SLATE_LIGHT, zorder=0)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(labels)
    ax_bot.set_ylabel(r"Detuning res. $1/(2w_{\max})$")


def _extract_mc_series(rows: list[dict], inst: str, route: str, noise_model: str = "bitflip") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sub = sorted(
        [r for r in rows if r["instance"] == inst and r["route"] == route and r["noise_model"] == noise_model],
        key=lambda r: r["p_err"],
    )
    p = np.array([r["p_err"] * 100.0 for r in sub], dtype=float)  # percentage
    leg = np.array([r["legality_rate"] * 100.0 for r in sub], dtype=float)
    cond = np.array([r["cond_approx_ratio_mean"] for r in sub], dtype=float)
    uncond = np.array([r["uncond_expected_ratio"] for r in sub], dtype=float)
    return p, leg, cond, uncond


def plot_panel_c(ax: plt.Axes, data: dict[str, Any]) -> None:
    """Panel (c): Monte Carlo defect-injection original-graph legality rate vs p_err."""
    mc = data["monte_carlo_bitflip"]

    # core30_periph36_w
    p, leg_r0, _, _ = _extract_mc_series(mc, "core30_periph36_w", "route0_direct")
    _, leg_r2u, _, _ = _extract_mc_series(mc, "core30_periph36_w", "route2_unrestricted")
    _, leg_r2p, _, _ = _extract_mc_series(mc, "core30_periph36_w", "route2_pure_local")

    # ba_n30_m2_w
    _, leg_ba_r0, _, _ = _extract_mc_series(mc, "ba_n30_m2_w", "route0_direct")
    _, leg_ba_r2, _, _ = _extract_mc_series(mc, "ba_n30_m2_w", "route2_pure_local")

    ax.plot(p, leg_ba_r2, color=C_R2_PL, ls="--", lw=2.0, marker="o", ms=4.5, label="ba_n30_m2_w: R2 (n_emb=0, 100%)", zorder=4)
    ax.plot(p, leg_ba_r0, color=C_R0, ls="--", lw=1.7, marker="s", ms=4.5, label="ba_n30_m2_w: R0 Direct (765)", zorder=3)

    ax.plot(p, leg_r2p, color=C_R2_PL, ls="-", lw=2.2, marker="D", ms=5.0, label="core30_p36: R2 Pure-Local (1,595)", zorder=5)
    ax.plot(p, leg_r2u, color=C_R2_UNR_DARK, ls="-", lw=1.9, marker="^", mfc=C_R2_UNR, ms=5.5, label="core30_p36: R2 struction (2,135)", zorder=4)
    ax.plot(p, leg_r0, color=C_R0, ls="-", lw=2.0, marker="o", ms=5.0, label="core30_p36: R0 Direct (2,960)", zorder=3)

    # Annotate key gap at p=1.0% and p=2.0% cleanly below the R0 curve
    ax.annotate(
        "+12.5 pp at 1%\n(82.0% vs 69.5%)",
        xy=(1.0, 82.0),
        xytext=(1.15, 53.0),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=C_R2_PL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=C_R2_PL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_R2_PL, lw=1.1),
    )
    ax.annotate(
        "+22.0 pp at 2%\n(70.5% vs 48.5%)",
        xy=(2.0, 70.5),
        xytext=(1.68, 41.5),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=C_R2_UNR_DARK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor=C_R2_UNR_DARK, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_R2_UNR_DARK, lw=1.1),
    )

    ax.set_xlim(-0.06, 2.08)
    ax.set_ylim(35, 104.0)
    ax.set_xticks([0.0, 0.2, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0%", "0.2%", "0.5%", "1.0%", "1.5%", "2.0%"])
    ax.grid(True, linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(r"Injected single-atom bit-flip rate $p_{\mathrm{err}}$")
    ax.set_ylabel("Original-graph decoded legality (%)")
    ax.set_title("(c) Monte Carlo Defect Decoding: Original-Graph Legality", pad=8)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=C_SLATE_LIGHT, fontsize=7.3)


def plot_panel_d(ax: plt.Axes, data: dict[str, Any]) -> None:
    """Panel (d): Decoded approximation ratio w(S_G)/w* vs p_err (unconditional & conditional)."""
    mc = data["monte_carlo_bitflip"]

    p, _, cond_r0, uncond_r0 = _extract_mc_series(mc, "core30_periph36_w", "route0_direct")
    _, _, cond_r2u, uncond_r2u = _extract_mc_series(mc, "core30_periph36_w", "route2_unrestricted")
    _, _, cond_r2p, uncond_r2p = _extract_mc_series(mc, "core30_periph36_w", "route2_pure_local")

    _, _, _, uncond_ba_r0 = _extract_mc_series(mc, "ba_n30_m2_w", "route0_direct")
    _, _, _, uncond_ba_r2 = _extract_mc_series(mc, "ba_n30_m2_w", "route2_pure_local")

    # Conditional legal-trial ratio (top thin dotted curves near 0.98-1.00)
    ax.plot(p, cond_r2p, color=C_R2_PL, ls=":", lw=1.3, marker="D", ms=3.4, alpha=0.8, zorder=2)
    ax.plot(p, cond_r0, color=C_R0, ls=":", lw=1.3, marker="o", ms=3.4, alpha=0.7, zorder=2)

    # Unconditional legal-only expected ratio (solid / dashed)
    ax.plot(p, uncond_ba_r2, color=C_R2_PL, ls="--", lw=2.0, marker="o", ms=4.5, zorder=4)
    ax.plot(p, uncond_ba_r0, color=C_R0, ls="--", lw=1.7, marker="s", ms=4.5, zorder=3)

    ax.plot(p, uncond_r2p, color=C_R2_PL, ls="-", lw=2.2, marker="D", ms=5.0, zorder=5)
    ax.plot(p, uncond_r2u, color=C_R2_UNR_DARK, ls="-", lw=1.9, marker="^", mfc=C_R2_UNR, ms=5.5, zorder=4)
    ax.plot(p, uncond_r0, color=C_R0, ls="-", lw=2.0, marker="o", ms=5.0, zorder=3)

    ax.text(
        1.15,
        0.968,
        r"Conditional $w(S_G)/w^*$ (legal trials) $\geq 0.980$",
        ha="center",
        va="top",
        fontsize=7.5,
        color=C_SLATE_MID,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor=C_SLATE_LIGHT, lw=0.7),
    )

    ax.annotate(
        "Uncond. 0.818 vs 0.689\n(+0.129 at p=1%)",
        xy=(1.0, 0.818),
        xytext=(1.36, 0.455),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=C_R2_PL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDFA", edgecolor=C_R2_PL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_R2_PL, lw=1.1),
    )

    ax.set_xlim(-0.06, 2.08)
    ax.set_ylim(0.35, 1.04)
    ax.set_xticks([0.0, 0.2, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0%", "0.2%", "0.5%", "1.0%", "1.5%", "2.0%"])
    ax.grid(True, linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(r"Injected single-atom bit-flip rate $p_{\mathrm{err}}$")
    ax.set_ylabel(r"Decoded approximation ratio $w(S_G)/w^*$")
    ax.set_title(r"(d) Monte Carlo Approximation Ratio (200 trials/rate)", pad=8)

    handles = [
        Line2D([0], [0], color=C_R2_PL, lw=2.0, ls="--", marker="o", ms=4.5, label="ba_n30_m2_w: R2 Uncond. (1.000)"),
        Line2D([0], [0], color=C_R0, lw=1.7, ls="--", marker="s", ms=4.5, label="ba_n30_m2_w: R0 Uncond."),
        Line2D([0], [0], color=C_R2_PL, lw=2.2, ls="-", marker="D", ms=4.8, label="core30_p36: R2 Pure-Local Uncond."),
        Line2D([0], [0], color=C_R2_UNR_DARK, lw=1.9, ls="-", marker="^", mfc=C_R2_UNR, ms=5.2, label="core30_p36: R2 struction Uncond."),
        Line2D([0], [0], color=C_R0, lw=2.0, ls="-", marker="o", ms=4.8, label="core30_p36: R0 Direct Uncond."),
        Line2D([0], [0], color=C_SLATE_MID, lw=1.3, ls=":", marker="D", ms=3.4, label="core30_p36: Cond. ratio (legal only)"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, facecolor="white", edgecolor=C_SLATE_LIGHT, fontsize=7.2)


def make_fig6(out_dir: Path) -> list[Path]:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(13.8, 10.0), dpi=220, facecolor="white")
    gs = fig.add_gridspec(2, 2, wspace=0.23, hspace=0.31)

    ax_a = fig.add_subplot(gs[0, 0])
    plot_panel_a(ax_a, data)

    plot_panel_b(fig, gs[0, 1], data)

    ax_c = fig.add_subplot(gs[1, 0])
    plot_panel_c(ax_c, data)

    ax_d = fig.add_subplot(gs[1, 1])
    plot_panel_d(ax_d, data)

    fig.suptitle(
        "Plan B: Macro-Scale Hardware Survival, Pure-Local (No-Struction) Ablation & Monte Carlo Defect Decoding (15/15 Exact Verified)",
        fontsize=12.0,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(top=0.915, bottom=0.075, left=0.065, right=0.98)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"fig6_planB_noise_and_defects.{ext}"
        fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def main() -> None:
    configure_matplotlib()
    outputs = make_fig6(FIGURES_DIR)
    for p in outputs:
        print(f"Created {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

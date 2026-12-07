#!/usr/bin/env python3
"""
plot_planB_results.py

Generate 4 de-cluttered, standalone single-panel publication figures from planB_summary.json:
  1. figures/fig_ablation_atom_count.{png,pdf}   (Embedded physical atom count ↓)
  2. figures/fig_ablation_detuning_res.{png,pdf} (Normalized logical detuning resolution ↑)
  3. figures/fig_macro_survival.{png,pdf}        (Analytical no-defect survival S(eps) ↑)
  4. figures/fig_macro_mc_bitflip.{png,pdf}      (Monte Carlo bit-flip legality on Core30-P36 ↑)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = BASE_DIR / "planB_summary.json"
FIGURES_DIR = BASE_DIR / "figures"

C_DIR = "#1E293B"        # Dark slate: Direct Embedding
C_STAR = "#F59E0B"       # Amber: Star-Expansion (Ablation)
C_STAR_DARK = "#B45309"
C_PL = "#0D9488"         # Teal: Pure-Local (Ours)
C_BLUE = "#2563EB"
C_SLATE_LIGHT = "#CBD5E1"


def configure_matplotlib() -> None:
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


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in ("png", "pdf"):
        out_path = out_dir / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
        saved.append(out_path)
    plt.close(fig)
    return saved


def make_ablation_atom_count_fig(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Standalone Fig: Physical Array Footprint Under Kernelization (↓ lower is better)."""
    abl = data["struction_vs_pure_local_ablation"]
    specs = [
        ("ba_n30_m2_w", "BA-30"),
        ("core30_periph24_w", "Core30-P24"),
        ("core30_periph36_w", "Core30-P36"),
        ("er_n35_p22_w", "ER-35"),
        ("er_n45_p18_w", "ER-45"),
    ]
    labels = [lbl for _, lbl in specs]
    x = np.arange(len(specs), dtype=float)
    w = 0.25

    d_n = np.array([abl[k]["route0"]["n_emb"] for k, _ in specs], dtype=float)
    s_n = np.array([abl[k]["route2_unrestricted"]["n_emb"] for k, _ in specs], dtype=float)
    p_n = np.array([abl[k]["route2_pure_local"]["n_emb"] for k, _ in specs], dtype=float)

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    ax.bar(x - w, d_n, width=w, color=C_DIR, edgecolor="white", lw=0.6, label="Direct Embedding", zorder=3)
    ax.bar(x, s_n, width=w, color=C_STAR, edgecolor=C_STAR_DARK, lw=0.6, label="Struction Ablation", zorder=3)
    ax.bar(x + w, p_n, width=w, color=C_PL, edgecolor="white", lw=0.6, label="Pure-Local (Ours)", zorder=3)

    for xi, v0, vs, vp in zip(x, d_n, s_n, p_n):
        ax.text(xi - w, v0 + 110, f"{int(v0)}", ha="center", va="bottom",
                rotation=90, fontsize=7.6, color=C_DIR, fontweight="bold")
        if vs == 0:
            ax.text(xi + 1.05 * w, 140, "0\n(exact)", ha="center", va="bottom",
                    fontsize=7.5, color=C_PL, fontweight="bold", linespacing=0.95)
        else:
            ax.text(xi, vs + 110, f"{int(vs)}", ha="center", va="bottom",
                    rotation=90, fontsize=7.6, color=C_STAR_DARK, fontweight="bold")
            ax.text(xi + w, vp + 110, f"{int(vp)}", ha="center", va="bottom",
                    rotation=90, fontsize=7.6, color=C_PL, fontweight="bold")

    ax.annotate(
        "-46.1% vs Direct\n(1,595 vs 2,960)",
        xy=(2 + w, p_n[2] + 780),
        xytext=(1.75, 4250),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_PL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor=C_PL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_PL, lw=1.1),
        zorder=5,
    )

    ax.set_ylim(0, 5600)
    ax.yaxis.set_major_locator(FixedLocator([0, 1500, 3000, 4500]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0", "1.5k", "3.0k", "4.5k"]))
    ax.set_xticks(x, labels)
    ax.set_ylabel(r"Embedded Atom Count $N_{\mathrm{emb}}$")
    ax.set_title("Physical Array Footprint Under Kernelization", pad=8)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=8.1)
    return _save_both(fig, out_dir, "fig_ablation_atom_count")


def make_ablation_detuning_res_fig(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Standalone Fig: Normalized Logical Detuning Resolution 1/(2 w_max) (↑ higher is better)."""
    abl = data["struction_vs_pure_local_ablation"]
    specs = [
        ("ba_n30_m2_w", "BA-30"),
        ("core30_periph24_w", "Core30-P24"),
        ("core30_periph36_w", "Core30-P36"),
        ("er_n35_p22_w", "ER-35"),
        ("er_n45_p18_w", "ER-45"),
    ]
    labels = [lbl for _, lbl in specs]
    x = np.arange(len(specs), dtype=float) * 1.12
    w = 0.27

    d_res = np.array([abl[k]["route0"]["detuning_res"] for k, _ in specs], dtype=float)
    s_res = np.array([abl[k]["route2_unrestricted"]["detuning_res"] for k, _ in specs], dtype=float)
    p_res = np.array([abl[k]["route2_pure_local"]["detuning_res"] for k, _ in specs], dtype=float)
    mask_ne = np.array([abl[k]["route2_unrestricted"]["n_k"] > 0 for k, _ in specs])

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    ax.bar(x - w, d_res, width=w, color=C_DIR, edgecolor="white", lw=0.6, label="Direct Embedding", zorder=3)
    ax.bar(x[mask_ne], s_res[mask_ne], width=w, color=C_STAR, edgecolor=C_STAR_DARK, lw=0.6, label="Struction Ablation", zorder=3)
    ax.bar(x[mask_ne] + w, p_res[mask_ne], width=w, color=C_PL, edgecolor="white", lw=0.6, label="Pure-Local (Ours)", zorder=3)

    for xi, ne, v0, vs, vp in zip(x, mask_ne, d_res, s_res, p_res):
        if not ne:
            ax.text(xi - w, v0 + 0.0022, "0.050", ha="center", va="bottom", fontsize=7.6, color=C_DIR)
            ax.text(xi + 0.55 * w, 0.008, "Exact\n($n_K$=0)", ha="center", va="bottom", fontsize=7.6, color=C_PL, fontweight="bold")
        elif abs(v0 - vs) < 1e-6 and abs(v0 - vp) < 1e-6:
            ax.text(xi, v0 + 0.0028, "0.050 (equal)", ha="center", va="bottom", fontsize=8.0, color=C_DIR, fontweight="bold")
        else:
            ax.text(xi - w, v0 + 0.0022, f"{v0:.3f}", ha="center", va="bottom", rotation=90, fontsize=7.8, color=C_DIR, fontweight="bold")
            ax.text(xi, vs + 0.0022, f"{vs:.3f}", ha="center", va="bottom", rotation=90, fontsize=7.8, color=C_STAR_DARK, fontweight="bold")
            ax.text(xi + w, vp + 0.0022, f"{vp:.3f}", ha="center", va="bottom", rotation=90, fontsize=7.8, color=C_PL, fontweight="bold")

    for idx_er in (3, 4):
        ax.annotate(
            "2.0x finer",
            xy=(x[idx_er] + w, p_res[idx_er] + 0.022),
            xytext=(x[idx_er] + 0.06, p_res[idx_er] + 0.039),
            ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#E11D48",
            arrowprops=dict(arrowstyle="->", color="#E11D48", lw=1.05),
        )

    ax.set_ylim(0, 0.124)
    ax.yaxis.set_major_locator(FixedLocator([0.0, 0.025, 0.050, 0.075, 0.100]))
    ax.set_xticks(x, labels)
    ax.set_ylabel(r"Detuning Resolution $1/(2w_{\max})$")
    ax.set_title("Dynamic Range & Logical Detuning Resolution", pad=8)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=8.1)
    return _save_both(fig, out_dir, "fig_ablation_detuning_res")


def _extract_mc_series(rows: list[dict], inst: str, route: str, noise_model: str = "bitflip") -> tuple[np.ndarray, np.ndarray]:
    sub = sorted(
        [r for r in rows if r["instance"] == inst and r["route"] == route and r["noise_model"] == noise_model],
        key=lambda r: r["p_err"],
    )
    p = np.array([r["p_err"] * 100.0 for r in sub], dtype=float)
    leg = np.array([r["legality_rate"] * 100.0 for r in sub], dtype=float)
    return p, leg


def make_survival_fig(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Standalone Fig: Analytical No-Defect Survival S(eps) on BA-30 & Core30-P36 (↑)."""
    eps_vals = np.array(data["constants"]["eps_grid"], dtype=float)
    eps_dense = np.logspace(np.log10(1e-4), np.log10(5e-3), 120)
    surv_by_name = {r["instance"]: r for r in data["analytical_survival_15_instances"]}
    abl = data["struction_vs_pure_local_ablation"]

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    n_ba_dir = surv_by_name["ba_n30_m2_w"]["n_emb_direct"]
    ax.axhline(1.0, color=C_PL, ls="--", lw=2.2, zorder=4)
    ax.scatter(eps_vals, np.ones_like(eps_vals), color=C_PL, marker="o", s=28, zorder=5)
    ax.plot(eps_dense, (1.0 - eps_dense) ** n_ba_dir, color=C_DIR, ls="--", lw=1.9, zorder=3)
    ax.scatter(eps_vals, (1.0 - eps_dense[:1])[0] * 0 + (1.0 - eps_vals) ** n_ba_dir, color=C_DIR, marker="s", s=26, zorder=4)

    n_c36_dir = abl["core30_periph36_w"]["route0"]["n_emb"]
    n_c36_pl = abl["core30_periph36_w"]["route2_pure_local"]["n_emb"]
    ax.plot(eps_dense, (1.0 - eps_dense) ** n_c36_pl, color=C_PL, ls="-", lw=2.4, zorder=4)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_c36_pl, color=C_PL, marker="D", s=28, zorder=5)
    ax.plot(eps_dense, (1.0 - eps_dense) ** n_c36_dir, color=C_DIR, ls="-", lw=2.1, zorder=3)
    ax.scatter(eps_vals, (1.0 - eps_vals) ** n_c36_dir, color=C_DIR, marker="o", s=26, zorder=4)

    y_ba_dir = (1.0 - 5e-3) ** n_ba_dir
    ax.annotate("", xy=(4.9e-3, 0.92), xytext=(4.9e-3, y_ba_dir * 1.18),
                arrowprops=dict(arrowstyle="<->", color=C_PL, lw=1.2))
    ax.annotate(
        "BA-30: 46.3x (1.00 vs 0.022)",
        xy=(4.85e-3, 1.05), xytext=(1.45e-3, 5.2),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_PL,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F0FDFA", edgecolor=C_PL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_PL, lw=1.0),
    )

    y_c36_dir = (1.0 - 5e-3) ** n_c36_dir
    y_c36_pl = (1.0 - 5e-3) ** n_c36_pl
    ax.annotate("", xy=(4.9e-3, y_c36_pl * 0.85), xytext=(4.9e-3, y_c36_dir * 1.25),
                arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=1.25))
    ax.annotate(
        "Core30-P36: 936x gain\nat eps = 0.5%",
        xy=(4.8e-3, 1.4e-5), xytext=(2.25e-3, 1.5e-6),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor=C_BLUE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(9e-5, 6.2e-3)
    ax.set_ylim(8e-8, 22.0)
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1.0])
    ax.set_xlabel(r"Single-atom error rate $\epsilon$")
    ax.set_ylabel(r"No-Defect Survival $S(\epsilon)=(1-\epsilon)^{N_{\mathrm{emb}}}$")
    ax.set_title("Exponential Hardware No-Defect Survival Gain", pad=8)
    ax.grid(True, which="major", linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    leg = [
        Line2D([0], [0], color=C_PL, lw=2.2, ls="--", marker="o", ms=5, label="BA-30: Pure-Local (N=0, S=1.0)"),
        Line2D([0], [0], color=C_DIR, lw=1.9, ls="--", marker="s", ms=5, label="BA-30: Direct (N=765)"),
        Line2D([0], [0], color=C_PL, lw=2.4, ls="-", marker="D", ms=5, label="Core30-P36: Pure-Local (N=1,595)"),
        Line2D([0], [0], color=C_DIR, lw=2.1, ls="-", marker="o", ms=5, label="Core30-P36: Direct (N=2,960)"),
    ]
    ax.legend(handles=leg, loc="lower left", frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=7.8)
    return _save_both(fig, out_dir, "fig_macro_survival")


def make_mc_bitflip_fig(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """Standalone Fig: Core30-P36 Monte Carlo Bit-Flip Decoding Legality (↑)."""
    mc = data["monte_carlo_bitflip"]
    p, leg_dir = _extract_mc_series(mc, "core30_periph36_w", "route0_direct")
    _, leg_star = _extract_mc_series(mc, "core30_periph36_w", "route2_unrestricted")
    _, leg_pl = _extract_mc_series(mc, "core30_periph36_w", "route2_pure_local")

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    ax.plot(p, leg_pl, color=C_PL, ls="-", lw=2.4, marker="D", ms=5.5,
            label="Pure-Local (N=1,595, -46.1%)", zorder=5)
    ax.plot(p, leg_star, color=C_STAR_DARK, ls="--", lw=2.0, marker="^", mfc=C_STAR, ms=6.0,
            label="Struction Ablation (N=2,135)", zorder=4)
    ax.plot(p, leg_dir, color=C_DIR, ls="-", lw=2.1, marker="o", ms=5.2,
            label="Direct Embedding (N=2,960)", zorder=3)

    ax.annotate(
        "+12.5 pp at p=1.0%\n(82.0% vs 69.5%)",
        xy=(1.0, 82.0), xytext=(0.68, 56.0),
        ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_PL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor=C_PL, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_PL, lw=1.1),
    )

    ax.set_xlim(-0.06, 2.08)
    ax.set_ylim(42, 104)
    ax.set_xticks([0.0, 0.2, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0%", "0.2%", "0.5%", "1.0%", "1.5%", "2.0%"])
    ax.set_xlabel(r"Injected single-atom bit-flip rate $p_{\mathrm{err}}$")
    ax.set_ylabel("Decoded Original-Graph Legality (%)")
    ax.set_title("Core30-P36 Monte Carlo Bit-Flip Decoding Legality", pad=8)
    ax.grid(True, linestyle=":", linewidth=0.65, color=C_SLATE_LIGHT, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, edgecolor=C_SLATE_LIGHT, fontsize=8.0)
    return _save_both(fig, out_dir, "fig_macro_mc_bitflip")


def main() -> None:
    configure_matplotlib()
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    outputs = (
        make_ablation_atom_count_fig(data, FIGURES_DIR)
        + make_ablation_detuning_res_fig(data, FIGURES_DIR)
        + make_survival_fig(data, FIGURES_DIR)
        + make_mc_bitflip_fig(data, FIGURES_DIR)
    )
    for p in outputs:
        print(f"Created {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

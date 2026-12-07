"""Render the refactored K_{2,3} publication figures (G_{20} -> 31-Atom Weighted K_{2,3} Gadget):
  Uniform single-column figures in gadget-reduction/figures/:
    1. fig_k23_convergence.{png,pdf}
    2. fig_k23_success_rates.{png,pdf}
    3. fig_k23_trap_suppression.{png,pdf}
    4. fig_k23_mechanism_waveform.{png,pdf}
    5. fig_k23_detuning_envelope.{png,pdf}
    6. fig_k23_top6_shots.{png,pdf}
    7. fig_k23_lift_stage1.{png,pdf}       (1x2: Physical 31-Atom Gadget -> 5-Vertex K_{2,3} Kernel)
    8. fig_k23_lift_stage2.{png,pdf}       (1x2: Double-Lifted G20 -> Exact 2^20 Reference)
    9. fig_k23_rydberg_density.{png,pdf}   (landscape N=31 site density; mirrored as N31_RYDBERG_DENSITY.png)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import shortest_path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "full-pipeline" / "src" / "classical"))
import bridge  # noqa: E402

DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "green_yellow_orange", ["#146642", "#f4db45", "#e87924"]
)


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.2,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{stem}.png"
    out_pdf = out_dir / f"{stem}.pdf"
    fig.savefig(out_png, dpi=220, facecolor="white", bbox_inches="tight")
    fig.savefig(out_pdf, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out_png, out_pdf


def compute_g20_layout(orig_json: dict) -> dict[int, tuple[float, float]]:
    n = orig_json["n"]
    adj = np.zeros((n, n), dtype=float)
    for u, v in orig_json["edges"]:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    dist_mat = shortest_path(adj, directed=False, unweighted=True)
    d2 = dist_mat ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ d2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1][:2]
    vals = np.maximum(eigvals[idx], 1e-6)
    x0 = eigvecs[:, idx] * np.sqrt(vals)

    tri_i, tri_j = np.triu_indices(n, k=1)
    d_ij = dist_mat[tri_i, tri_j]
    k_ij = 1.0 / (d_ij ** 2)

    def kk_energy(flat: np.ndarray) -> float:
        pts = flat.reshape(n, 2)
        diff = pts[tri_i] - pts[tri_j]
        euclid = np.sqrt((diff ** 2).sum(axis=1) + 1e-12)
        return float(np.sum(k_ij * (euclid - d_ij) ** 2))

    res = minimize(kk_energy, x0.ravel(), method="BFGS")
    coords = res.x.reshape(n, 2)
    coords -= coords.mean(axis=0)
    coords /= max(np.abs(coords).max(), 1e-6)
    for _ in range(80):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dvec = coords[i] - coords[j]
                dist = np.linalg.norm(dvec)
                if dist < 0.30:
                    push = (0.30 - dist) * 0.35 * (dvec / max(dist, 1e-4))
                    coords[i] += push
                    coords[j] -= push
                    moved = True
        if not moved:
            break
    coords -= coords.mean(axis=0)
    coords /= max(np.abs(coords).max(), 1e-6)
    return {i: (float(coords[i, 0]), float(coords[i, 1])) for i in range(n)}


def kernel_internal_label(internal_id: int) -> str:
    return f"z{internal_id} (2-fold)" if internal_id >= 20 else f"v{internal_id}"


def render_k23_convergence(summary: dict, grape_data_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Answer-blind <W_emb> convergence (legend sorted top-to-bottom by final value)."""
    base = summary["baseline_reference"]
    runs = summary["runs"]
    opt_emb_w = int(next(iter(runs.values()))["quantum_summary"]["opt_emb_weight"])
    hist_cache = {}
    for rname in ("per_ancilla_T4", "per_ancilla_T2", "grouped_T4", "grouped_T2"):
        hrows = read_csv_rows(grape_data_dir / rname / "optimization_history.csv")
        hist_cache[rname] = (
            [int(r["fg_eval"]) for r in hrows],
            [float(r["mean_emb_w"]) for r in hrows],
        )

    fig, ax = plt.subplots(figsize=(6.5, 4.1), dpi=220, facecolor="white", layout="constrained")
    # Plot in strict top-to-bottom visual order of final <W_emb>
    ax.axhline(float(opt_emb_w), color="#111827", ls=":", lw=1.6,
               label=rf"Exact gadget opt ($W_{{\mathrm{{emb}}}}^*={opt_emb_w}$)", zorder=5)

    for rname, col, ls, mk, lbl in (
        ("per_ancilla_T4", "#7C3AED", "-", "D", r"Site-Ancilla 26ch ($T=4.0\,\mu$s)"),
        ("per_ancilla_T2", "#0D9488", "-", "s", r"Site-Ancilla 26ch ($T=2.0\,\mu$s)"),
        ("grouped_T4", "#2563EB", "--", "^", r"Grouped 2ch ($T=4.0\,\mu$s)"),
    ):
        fgs, ws = hist_cache[rname]
        ax.plot(fgs, ws, color=col, ls=ls, marker=mk, markersize=4.4, lw=2.0, label=lbl, zorder=4)

    ax.axhline(base["T4_mean_emb_w"], color="#64748B", ls="-.", lw=1.25,
               label=f"Linear Base T=4.0 ({base['T4_mean_emb_w']:.2f})", zorder=2)

    fgs_g2, ws_g2 = hist_cache["grouped_T2"]
    ax.plot(fgs_g2, ws_g2, color="#0EA5E9", ls="--", marker="o", markersize=4.4, lw=2.0,
            label=r"Grouped 2ch ($T=2.0\,\mu$s)", zorder=3)

    ax.axhline(base["T2_mean_emb_w"], color="#94A3B8", ls="-.", lw=1.25,
               label=f"Linear Base T=2.0 ({base['T2_mean_emb_w']:.2f})", zorder=1)

    ax.set(
        xlabel="Gradient-Evaluation Step",
        ylabel=r"Expected Embedded Weight $\langle W_{\mathrm{emb}}\rangle$",
        title=r"Answer-Blind Energy Convergence on 31-Atom $K_{2,3}$",
    )
    all_ws = [base["T2_mean_emb_w"], base["T4_mean_emb_w"]]
    for _, ws in hist_cache.values():
        all_ws.extend(ws)
    ymin = min(all_ws) - 1.2
    ax.set_ylim(min(ymin, 237.5), 252.3)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.9, loc="lower right", frameon=True)
    return _save_both(fig, fig_dir, "fig_k23_convergence")


def render_k23_success_rates(summary: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Positive success metrics ONLY."""
    runs = summary["runs"]
    base = summary["baseline_reference"]
    t2_shots = base["T2_shots_decoded_summary"]
    t4_shots = base["T4_shots_decoded_summary"]
    opt_orig_w = int(next(iter(runs.values()))["shots_decoded_summary"]["best_lifted_solution"]["exact_opt_weight"])
    n_atoms = int(next(iter(runs.values()))["quantum_summary"]["n_emb"])
    n_orig = len(next(iter(runs.values()))["shots_decoded_summary"]["best_lifted_solution"]["bits"])
    regimes = [
        ("Linear Base\nT=2.0", 100 * base["T2_P_emb_opt"], 100 * t2_shots["shot_orig_exact_opt_rate"]),
        ("Grouped 2ch\nT=2.0", 100 * runs["grouped_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["grouped_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("Site-Anc\n26ch T=2.0", 100 * runs["per_ancilla_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["per_ancilla_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("Linear Base\nT=4.0", 100 * base["T4_P_emb_opt"], 100 * t4_shots["shot_orig_exact_opt_rate"]),
        ("Grouped 2ch\nT=4.0", 100 * runs["grouped_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["grouped_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("Site-Anc\n26ch T=4.0", 100 * runs["per_ancilla_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["per_ancilla_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
    ]
    x = np.array([0.0, 1.08, 2.16, 3.45, 4.53, 5.61])
    w = 0.35
    p_emb = [r[1] for r in regimes]
    p_orig = [r[2] for r in regimes]

    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=220, facecolor="white", layout="constrained")
    b1 = ax.bar(x - w / 2, p_emb, width=w, color="#2563EB", label=rf"Fine-Grid {n_atoms}-Atom GS $P_{{\mathrm{{emb,opt}}}}$")
    b2 = ax.bar(x + w / 2, p_orig, width=w, color="#10B981", label=rf"Lifted {n_orig}v MWIS $W^*={opt_orig_w}$ (4,096 shots)")
    for bar, val in zip(b1, p_emb):
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.045, val + 1.5, f"{val:.1f}", ha="center", va="bottom",
                fontsize=7.5, color="#1E3A8A", fontweight="bold")
    for bar, val in zip(b2, p_orig):
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.045, val + 1.5, f"{val:.1f}", ha="center", va="bottom",
                fontsize=7.5, color="#065F46", fontweight="bold")
    ax.axvline(2.805, color="#94A3B8", ls="--", lw=1.1)
    ax.set_xticks(x, [r[0] for r in regimes], fontsize=8.4)
    ax.set_ylim(0, 126)
    ax.set(
        ylabel="Success Rate (%)",
        title=r"Ground-State Fidelity & Lifted $G_{20}$ MWIS Recovery",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)
    return _save_both(fig, fig_dir, "fig_k23_success_rates")


def render_k23_perf_and_traps(summary: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Merged stacked 2-panel Fig: (a) Forward success rates & (b) Copy-line trap/defect suppression."""
    rows_by_name = {r["name"]: r for r in summary["comparison_table"]}
    runs = summary["runs"]
    opt_orig_w = int(next(iter(runs.values()))["shots_decoded_summary"]["best_lifted_solution"]["exact_opt_weight"])
    n_atoms = int(next(iter(runs.values()))["quantum_summary"]["n_emb"])
    n_orig = len(next(iter(runs.values()))["shots_decoded_summary"]["best_lifted_solution"]["bits"])

    order = [
        ("baseline_T2", "Linear Base\nT=2.0"),
        ("grouped_T2", "Grouped 2ch\nT=2.0"),
        ("per_ancilla_T2", "Site-Anc\n26ch T=2.0"),
        ("baseline_T4", "Linear Base\nT=4.0"),
        ("grouped_T4", "Grouped 2ch\nT=4.0"),
        ("per_ancilla_T4", "Site-Anc\n26ch T=4.0"),
    ]
    regimes = [
        (
            lbl,
            100.0 * rows_by_name[k]["fine_P_emb_opt"],
            100.0 * rows_by_name[k]["shot_orig_exact_opt_rate"],
            100.0 * rows_by_name[k]["trap_k4_fine_prob"],
            100.0 * rows_by_name[k]["decoded_illegal_rate"],
        )
        for k, lbl in order
    ]
    x = np.array([0.0, 1.08, 2.16, 3.45, 4.53, 5.61])
    w = 0.35
    p_emb = [r[1] for r in regimes]
    p_orig = [r[2] for r in regimes]
    k4_vals = [r[3] for r in regimes]
    def_vals = [r[4] for r in regimes]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(6.9, 6.2), dpi=220, facecolor="white", sharex=True,
        gridspec_kw={"hspace": 0.28}, layout="constrained",
    )

    # Top panel (a): Positive fidelity & lifted MWIS
    b1 = ax_top.bar(x - w / 2, p_emb, width=w, color="#2563EB", label=rf"Fine-Grid {n_atoms}-Atom GS $P_{{\mathrm{{emb,opt}}}}$")
    b2 = ax_top.bar(x + w / 2, p_orig, width=w, color="#10B981", label=rf"Lifted {n_orig}v MWIS $W^*={opt_orig_w}$ (4,096 shots)")
    for bar, val in zip(b1, p_emb):
        ax_top.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom",
                    rotation=90, fontsize=7.4, color="#1E3A8A", fontweight="bold")
    for bar, val in zip(b2, p_orig):
        ax_top.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom",
                    rotation=90, fontsize=7.4, color="#065F46", fontweight="bold")
    ax_top.axvline(2.805, color="#94A3B8", ls="--", lw=1.1)
    ax_top.text(1.08, 124.0, r"Fast ($T = 2.0\,\mu$s)", ha="center", fontsize=8.4, fontweight="bold", color="#334155")
    ax_top.text(4.53, 124.0, r"Moderate ($T = 4.0\,\mu$s)", ha="center", fontsize=8.4, fontweight="bold", color="#334155")
    ax_top.set_ylim(0, 136)
    ax_top.set_ylabel("Success Rate (%)")
    ax_top.set_title(r"(a) Ground-State Fidelity & Lifted $G_{20}$ MWIS Recovery", loc="left", pad=24)
    ax_top.grid(axis="y", alpha=0.25)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(fontsize=7.9, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=True)

    # Bottom panel (b): Traps & copy-line defects
    bd1 = ax_bot.bar(x - w / 2, k4_vals, width=w, color="#E11D48", label=r"Fine-Grid Dominant Trap ($k_4$)")
    bd2 = ax_bot.bar(x + w / 2, def_vals, width=w, color="#F97316", label="Decoded Illegal / Defect Rate (4,096 shots)")
    for bar, v in zip(bd1, k4_vals):
        ax_bot.text(bar.get_x() + bar.get_width() / 2 - 0.045, v + 0.5, f"{v:.2f}%", ha="center", va="bottom",
                    fontsize=7.1, color="#9F1239", fontweight="bold")
    for bar, v in zip(bd2, def_vals):
        ax_bot.text(bar.get_x() + bar.get_width() / 2 + 0.045, v + 0.5, f"{v:.2f}%", ha="center", va="bottom",
                    fontsize=7.1, color="#9A3412", fontweight="bold")
    ax_bot.axvline(2.805, color="#94A3B8", ls="--", lw=1.1)
    ax_bot.annotate(
        f"k4 trap: {k4_vals[3]:.2f}% -> {k4_vals[-1]:.2f}%\nIllegal: {def_vals[3]:.2f}% -> {def_vals[-1]:.2f}%",
        xy=(x[-1], 2.0), xytext=(x[-1] - 0.72, 22.5),
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#E11D48", lw=1.0),
    )
    ax_bot.set_xticks(x, [r[0] for r in regimes], fontsize=8.3)
    ax_bot.set_ylim(0, 32)
    ax_bot.set_ylabel("Failure / Defect Rate (%)")
    ax_bot.set_title("(b) Copy-Line Freeze-Out Trap & Defect Suppression", loc="left", pad=6)
    ax_bot.grid(axis="y", alpha=0.25)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(fontsize=7.9, loc="upper left", frameon=True)
    return _save_both(fig, fig_dir, "fig_k23_perf_and_traps")


def render_k23_trap_suppression(summary: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Negative failure metrics ONLY (fine-grid k4 Trap & Decoded Illegal Rate)."""
    rows_by_name = {r["name"]: r for r in summary["comparison_table"]}
    order = [
        ("baseline_T2", "Linear Base\nT=2.0"),
        ("grouped_T2", "Grouped 2ch\nT=2.0"),
        ("per_ancilla_T2", "Site-Anc\n26ch T=2.0"),
        ("baseline_T4", "Linear Base\nT=4.0"),
        ("grouped_T4", "Grouped 2ch\nT=4.0"),
        ("per_ancilla_T4", "Site-Anc\n26ch T=4.0"),
    ]
    regimes = [lbl for _, lbl in order]
    k4_vals = [100.0 * rows_by_name[k]["trap_k4_fine_prob"] for k, _ in order]
    def_vals = [100.0 * rows_by_name[k]["decoded_illegal_rate"] for k, _ in order]

    x = np.array([0.0, 1.08, 2.16, 3.45, 4.53, 5.61])
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=220, facecolor="white", layout="constrained")
    bd1 = ax.bar(x - w / 2, k4_vals, width=w, color="#E11D48", label=r"Fine-Grid Dominant Trap ($k_4$)")
    bd2 = ax.bar(x + w / 2, def_vals, width=w, color="#F97316", label="Decoded Illegal / Defect Rate (4,096 shots)")
    for bar, v in zip(bd1, k4_vals):
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.045, v + 0.5, f"{v:.2f}", ha="center", va="bottom",
                fontsize=7.4, color="#9F1239", fontweight="bold")
    for bar, v in zip(bd2, def_vals):
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.045, v + 0.5, f"{v:.2f}", ha="center", va="bottom",
                fontsize=7.4, color="#9A3412", fontweight="bold")
    ax.axvline(2.805, color="#94A3B8", ls="--", lw=1.1)
    ax.annotate(
        f"k4 trap: {k4_vals[3]:.2f}% -> {k4_vals[-1]:.2f}%\nIllegal: {def_vals[3]:.2f}% -> {def_vals[-1]:.2f}%",
        xy=(x[-1], 2.0), xytext=(x[-1] - 0.65, 22.5),
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#9F1239",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF1F2", edgecolor="#FDA4AF", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#E11D48", lw=1.0),
    )
    ax.set_xticks(x, regimes, fontsize=8.4)
    ax.set_ylim(0, 32)
    ax.set(
        ylabel="Failure / Defect Rate (%)",
        title="Copy-Line Freeze-Out Trap & Defect Suppression",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)
    return _save_both(fig, fig_dir, "fig_k23_trap_suppression")


def render_k23_mechanism_waveform(grape_data_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Single-duration T=4.0 us mechanism (copy-line suppression & boundary zero)."""
    prows = read_csv_rows(grape_data_dir / "grouped_T4" / "best_pulse.csv")
    t_m = np.array([float(r["t_mid_us"]) for r in prows])
    t_f = np.concatenate(([0.0], t_m / 4.0, [1.0]))
    d_ch = np.concatenate(([0.0], [float(r["anc_chain_w20_delta_MHz"]) for r in prows], [0.0]))
    d_en = np.concatenate(([0.0], [float(r["anc_end_w10_delta_MHz"]) for r in prows], [0.0]))

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    ax.axvspan(0.32, 0.72, color="#EFF6FF", alpha=0.9, zorder=0)
    ax.plot(t_f, d_ch, color="#2563EB", lw=2.3, label=r"Chain ancillas ($\tilde{w}=1.0$, $T=4.0\,\mu$s)")
    ax.plot(t_f, d_en, color="#DC2626", lw=2.1, ls="--", label=r"Endpoint ancillas ($\tilde{w}=0.5$, $T=4.0\,\mu$s)")
    ax.axhline(0.0, color="#111827", lw=1.4, ls=":", label=r"Locked 5 centers ($\delta_c\equiv 0$)")
    idx_min_ch = int(np.argmin(d_ch))
    ax.annotate(
        "Mid-quench negative pulse suppresses\nhigh-weight copy-line freeze-out",
        xy=(t_f[idx_min_ch], float(d_ch[idx_min_ch])), xytext=(0.48, -1.16),
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#93C5FD", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.0),
    )
    ax.set_ylim(-1.42, 1.25)
    ax.set(
        xlabel=r"Normalized Evolution Time $t / T_{\max}$",
        ylabel=r"Learned Ancilla Detuning Offset $\delta_a(t)/2\pi$ (MHz)",
        title=r"Physical Freeze-Out Breaking Mechanism ($T=4.0\,\mu$s, $\delta_a(0)=\delta_a(T)=0$)",
    )
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)
    return _save_both(fig, fig_dir, "fig_k23_mechanism_waveform")


def render_k23_detuning_envelope(run_dir: Path, run_info: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Pure ancilla detuning offsets delta_a(t)/2pi (raw unsmoothed, MHz) vs. 5 locked centers."""
    qs = run_info["quantum_summary"]
    t_max = float(qs["T_max_us"])
    pulse_rows = read_csv_rows(run_dir / "best_pulse.csv")
    atom_det_rows = read_csv_rows(run_dir / "best_atom_detuning_MHz.csv")

    t_mid = np.array([float(r["t_mid_us"]) for r in pulse_rows])
    t_full = np.concatenate(([0.0], t_mid, [t_max]))

    pcols = list(pulse_rows[0].keys())
    cen_cols = [c for c in atom_det_rows[0].keys() if "center_locked" in c]
    anc_cols_w20 = [c for c in pcols if c.startswith("anc_") and "_w20_delta_MHz" in c]
    anc_cols_w10 = [c for c in pcols if c.startswith("anc_") and "_w10_delta_MHz" in c]
    assert len(cen_cols) == 5 and len(anc_cols_w20) == 21 and len(anc_cols_w10) == 5, (
        f"Unexpected K23 counts: centers={len(cen_cols)}, w20={len(anc_cols_w20)}, w10={len(anc_cols_w10)}"
    )

    mat_w20 = np.array([[float(r[c]) for c in anc_cols_w20] for r in pulse_rows])
    mat_w10 = np.array([[float(r[c]) for c in anc_cols_w10] for r in pulse_rows])
    pad_zero_w20 = np.zeros((1, mat_w20.shape[1]))
    pad_zero_w10 = np.zeros((1, mat_w10.shape[1]))
    full_w20 = np.vstack([pad_zero_w20, mat_w20, pad_zero_w20])
    full_w10 = np.vstack([pad_zero_w10, mat_w10, pad_zero_w10])

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=220, facecolor="white", layout="constrained")
    ax.axhspan(-0.42, 0.42, color="#F8FAFC", alpha=0.6, zorder=0)

    w20_min, w20_max, w20_mean = full_w20.min(axis=1), full_w20.max(axis=1), full_w20.mean(axis=1)
    w10_min, w10_max, w10_mean = full_w10.min(axis=1), full_w10.max(axis=1), full_w10.mean(axis=1)

    ax.fill_between(t_full, w20_min, w20_max, color="#0EA5E9", alpha=0.22,
                    label=rf"Chain ancillas ({len(anc_cols_w20)} sites, $w=20$, min–max)", zorder=1)
    ax.plot(t_full, w20_min, color="#0284C7", lw=0.85, alpha=0.65, zorder=2)
    ax.plot(t_full, w20_max, color="#0284C7", lw=0.85, alpha=0.65, zorder=2)
    ax.plot(t_full, w20_mean, color="#0369A1", lw=2.0, label="Chain ancillas (raw group mean)", zorder=4)

    ax.fill_between(t_full, w10_min, w10_max, color="#F59E0B", alpha=0.20,
                    label=rf"Endpoint ancillas ({len(anc_cols_w10)} sites, $w=10$, min–max)", zorder=1)
    ax.plot(t_full, w10_min, color="#D97706", lw=0.85, alpha=0.65, ls=":", zorder=2)
    ax.plot(t_full, w10_max, color="#D97706", lw=0.85, alpha=0.65, ls=":", zorder=2)
    ax.plot(t_full, w10_mean, color="#B45309", lw=2.0, ls="-.", label="Endpoint ancillas (raw group mean)", zorder=4)

    ax.axhline(0.0, color="#111827", ls="--", lw=1.5,
               label=rf"5 locked centers ($\delta_c\equiv 0$ atop $\tilde{{w}}_c\Delta_{{\mathrm{{base}}}}$)", zorder=5)

    max_abs = max(float(np.max(np.abs(full_w20))), float(np.max(np.abs(full_w10))))
    ax.text(0.985, 0.04,
            rf"Raw unsmoothed optimizer output | $\max|\delta_a|/2\pi = {max_abs:.3f}\,\mathrm{{MHz}}$" + "\n" +
            r"Total detuning: $\Delta_i(t)=\tilde{w}_i\Delta_{\mathrm{base}}(t)+\delta_i(t)$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color="#334155",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E1", lw=0.75))

    ax.set_xlim(0.0, t_max)
    ax.set_ylim(-0.44, 0.44)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.4, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, labelspacing=0.26, frameon=True)
    ax.set(
        xlabel=r"Evolution Time $t$ ($\mu$s)",
        ylabel=r"Pure Ancilla Offset $\delta_a(t) / 2\pi$ (MHz)",
    )
    ax.set_title(rf"$K_{{2,3}}$ Site-Ancilla (26ch) Pure Detuning Offsets ($T={t_max:.1f}\,\mu$s, Raw)", pad=44)
    return _save_both(fig, fig_dir, "fig_k23_detuning_envelope")


def render_k23_top6_shots(run_info: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Top-6 raw observed decoded K_{2,3} kernel outcomes from 4,096 shots (↑)."""
    qs = run_info["quantum_summary"]
    dl = run_info["shots_decoded_summary"]
    t_max = float(qs["T_max_us"])

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    pat = re.compile(r"^([01]+)\(legal=([01]),w=(\d+)\)$")
    labels, pcts, cols = [], [], []
    for item in dl["top_kernel_outcomes"][:6]:
        m = pat.match(item["state"])
        assert m
        bs, leg, w = m.group(1), int(m.group(2)), int(m.group(3))
        labels.append(f"{bs}  (W_K={w})" + ("" if leg == 1 else " [defect]"))
        pcts.append(100.0 * float(item["rate"]))
        cols.append("#10B981" if leg == 1 else "#F97316")
    bars = ax.barh(labels[::-1], pcts[::-1], color=cols[::-1], height=0.60)
    ax.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=9.0, fontweight="bold")
    ax.set_xlim(0, max(pcts) * 1.23)
    ax.tick_params(axis="y", labelsize=9.2)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set(
        xlabel="Observed Frequency Across 4,096 Unrepaired Shots (%)",
        title=rf"Decoded $K_{{2,3}}$ Outcomes (Top-6 of 4,096 Shots, 26ch $T={t_max:.1f}\,\mu$s)",
    )
    return _save_both(fig, fig_dir, "fig_k23_top6_shots")


def render_k23_lift_stage1(
    run_info: dict,
    orig_json: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    fig_dir: Path,
) -> tuple[Path, Path]:
    """Split 1x2 Stage 1: Physical 31-Atom King's-Grid Gadget -> Decoded 5-Vertex K_{2,3} Kernel."""
    qs = run_info["quantum_summary"]
    dl = run_info["shots_decoded_summary"]
    centers = qs["center_atoms_locked"]
    center_to_k = {a: k for k, a in enumerate(centers)}

    opt_emb_bs = qs["top10_fine"][0]["bitstring"]
    assert qs["top10_fine"][0]["is_opt"]
    opt_emb_sel = {i for i, ch in enumerate(opt_emb_bs) if ch == "1"}
    kern_sel = set(kern_json["opt_vertices"])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 4.4), dpi=220, facecolor="white")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.14, top=0.84, wspace=0.10)

    emb_pos = {int(r["idx"]): (float(r["grid_x"]), float(r["grid_y"])) for r in emb_rows}
    for i, nbrs in enumerate(g_emb.adj):
        for j in nbrs:
            if i < j:
                ax0.plot([emb_pos[i][0], emb_pos[j][0]], [emb_pos[i][1], emb_pos[j][1]],
                         c="#9AAABD", lw=0.8, alpha=0.55, zorder=0)
    xs_g = [emb_pos[int(r["idx"])][0] for r in emb_rows]
    ys_g = [emb_pos[int(r["idx"])][1] for r in emb_rows]
    xmid = 0.5 * (min(xs_g) + max(xs_g))
    for r in emb_rows:
        i = int(r["idx"])
        x, y = emb_pos[i]
        sel = i in opt_emb_sel
        is_c = i in center_to_k
        col = ("#2563EB" if sel else "#EEF2F7") if is_c else ("#60A5FA" if sel else "#EEF2F7")
        ec = "#1E3A8A" if is_c else ("#1D4ED8" if sel else "#64748B")
        sz = 155 if is_c else (80 if sel else 50)
        lw = 1.7 if is_c else 0.85
        ax0.scatter(x, y, s=sz, c=col, edgecolors=ec, linewidths=lw, zorder=2)
        if is_c:
            k = center_to_k[i]
            iid = kern_json["kernel_to_internal"][k]
            tag = f"z{iid}" if iid >= orig_json["n"] else f"v{iid}"
            dx = 10 if x >= xmid else -10
            dy = -5 if y <= min(ys_g) + 0.6 else 5
            ax0.annotate(f"k{k}/{tag}\n(a{i})", (x, y), xytext=(dx, dy), textcoords="offset points",
                         ha="left" if dx > 0 else "right", va="center", fontsize=7.6, weight="bold", color="#1E3A8A", zorder=4)
    ax0.set_xlim(min(xs_g) - 2.3, max(xs_g) + 2.6)
    ax0.set_ylim(min(ys_g) - 1.3, max(ys_g) + 1.3)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title(
        f"(a) Physical King's-Grid Gadget (31 Atoms)\n"
        f"W_emb={qs['opt_emb_weight']}, P_opt={100*qs['fine_grid_P_emb_opt']:.2f}% (shots {100*dl['shot_emb_opt_rate']:.2f}%)",
        fontsize=9.8,
    )

    k_pos = {0: (-0.52, 0.45), 1: (-0.52, -0.45), 2: (0.52, 0.65), 3: (0.52, 0.0), 4: (0.52, -0.65)}
    for u, v in kern_json["edges"]:
        ax1.plot([k_pos[u][0], k_pos[v][0]], [k_pos[u][1], k_pos[v][1]], c="#9AAABD", lw=1.2, alpha=0.70, zorder=0)
    for k, (x, y) in k_pos.items():
        sel = k in kern_sel
        iid = kern_json["kernel_to_internal"][k]
        ax1.scatter(x, y, s=260, c="#2563EB" if sel else "#EEF2F7",
                    edgecolors="#1E3A8A" if sel else "#64748B", lw=1.2, zorder=2)
        ax1.annotate(f"k{k} / {kernel_internal_label(iid)}\nw={kern_json['weights'][k]} (a{centers[k]})",
                     (x, y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8.0, zorder=3)
    ax1.set_xlim(-1.18, 1.18)
    ax1.set_ylim(-1.05, 1.12)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(
        rf"(b) Decoded $K_{{2,3}}$ Kernel (5 Vertices)" + "\n"
        rf"$W_K={kern_json['opt_weight']}$, rate={100*dl['shot_decoded_opt_rate']:.2f}% ({dl['shot_decoded_opt_count']:,}/4,096)",
        fontsize=9.8,
    )

    corresp_parts = []
    for k in sorted(kern_sel):
        iid = kern_json["kernel_to_internal"][k]
        if iid == 20:
            corresp_parts.append(f"a{centers[k]}->k{k}->z20->{{v4,v11}}")
        elif iid == 21:
            corresp_parts.append(f"a{centers[k]}->k{k}->z21->{{v6,v18}}")
        else:
            corresp_parts.append(f"a{centers[k]}->k{k}->v{iid}")
    fig.text(
        0.5, 0.045,
        "Selected kernel mapping: " + "  |  ".join(corresp_parts) + "   (blue = selected in 4,096 unrepaired shots)",
        ha="center", fontsize=8.2, color="#334155",
    )
    return _save_both(fig, fig_dir, "fig_k23_lift_stage1")


def render_k23_lift_stage2(
    run_info: dict,
    orig_json: dict,
    kern_json: dict,
    fig_dir: Path,
) -> tuple[Path, Path]:
    """Split 1x2 Stage 2: Double-Lifted 20-Vertex Non-UDG G20 vs. Exact 2^20 Reference."""
    dl = run_info["shots_decoded_summary"]
    lifted_sel = set(dl["best_lifted_solution"]["vertices"])
    classical_sel = set(orig_json["opt_vertices"])
    assert lifted_sel == classical_sel

    retained_direct = {v for v in kern_json["kernel_to_internal"] if v < orig_json["n"]}
    fold2_unfolded = {4, 11, 6, 18}
    restored_other = sorted(lifted_sel - (retained_direct & lifted_sel) - fold2_unfolded)
    offset = int(orig_json["opt_weight"]) - int(kern_json["opt_weight"])

    fig, (ax2, ax3) = plt.subplots(1, 2, figsize=(7.4, 4.4), dpi=220, facecolor="white")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.15, top=0.84, wspace=0.08)

    o_pos = compute_g20_layout(orig_json)
    for panel, ax in ((2, ax2), (3, ax3)):
        for u, v in orig_json["edges"]:
            ax.plot([o_pos[u][0], o_pos[v][0]], [o_pos[u][1], o_pos[v][1]], c="#9AAABD", lw=0.85, alpha=0.48, zorder=0)
        for v, (x, y) in o_pos.items():
            sel = v in (lifted_sel if panel == 2 else classical_sel)
            if panel == 2:
                if sel:
                    if v in retained_direct:
                        col, ec = "#2563EB", "#1E3A8A"
                    elif v in fold2_unfolded:
                        col, ec = "#0D9488", "#115E59"
                    else:
                        col, ec = "#F59E0B", "#92400E"
                    sz, lw = 165, 1.3
                else:
                    col = "#EEF2F7"
                    ec = "#2563EB" if v in retained_direct else "#64748B"
                    sz = 85 if v in retained_direct else 62
                    lw = 1.5 if v in retained_direct else 0.85
            else:
                col = "#8B5CF6" if sel else "#EEF2F7"
                ec = "#4C1D95" if sel else "#64748B"
                sz, lw = (165 if sel else 62), 0.9
            ax.scatter(x, y, s=sz, c=col, edgecolors=ec, linewidths=lw, zorder=2)
            label = f"v{v}\nw={orig_json['weights'][v]}" if (sel or v in retained_direct) else f"v{v}"
            ax.annotate(label, (x, y), xytext=(0, 7 if sel else 5.5), textcoords="offset points", ha="center",
                        fontsize=7.0 if sel else 6.6, linespacing=0.88,
                        color="#1D4ED8" if (panel == 2 and not sel and v in retained_direct) else "#111827", zorder=3)
        ax.set_xlim(-1.26, 1.26)
        ax.set_ylim(-1.22, 1.26)
        ax.set_aspect("equal")
        ax.axis("off")

    ax2.set_title(
        f"(a) Double-Lifted Non-UDG $G_{{20}}$ (20v, 33e)\n"
        f"W={dl['best_lifted_solution']['weight']} = {kern_json['opt_weight']} + offset {offset} ({len(lifted_sel)} vertices)",
        fontsize=9.8,
    )
    ax3.set_title(
        f"(b) Independent Exact Classical Reference\n"
        rf"MWIS $W^*={orig_json['opt_weight']}$ (exact $2^{{20}}$ enumeration)",
        fontsize=9.8,
    )

    fig.text(
        0.5, 0.048,
        "Blue: direct kernel (v2)   |   Teal: 2-fold unfolded ({v4,v11},{v6,v18})   |   Amber: local-rule ("
        + ",".join(f"v{v}" for v in restored_other) + f", +{offset})   |   Purple: exact opt",
        ha="center", fontsize=8.0, color="#334155",
    )
    return _save_both(fig, fig_dir, "fig_k23_lift_stage2")


def render_gadget_rydberg_density(
    run_dir: Path,
    run_info: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    fig_dir: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Landscape N=31 Rydberg Excitation Density (y horizontal, x vertical)."""
    qs = run_info["quantum_summary"]
    dl = run_info["shots_decoded_summary"]
    centers = qs["center_atoms_locked"]
    center_to_k = {a: k for k, a in enumerate(centers)}

    dens_rows = read_csv_rows(run_dir / "site_densities.csv")
    dens_map = {int(r["atom_idx"]): float(r["rydberg_density"]) for r in dens_rows}

    # Rotate 90 deg to landscape: horizontal = pos_y_um, vertical = pos_x_um
    raw_y = np.array([float(r["pos_y_um"]) for r in emb_rows])
    raw_x = np.array([float(r["pos_x_um"]) for r in emb_rows])
    pts = np.column_stack([raw_y - raw_y.min() + 5.0, raw_x - raw_x.min() + 5.0])
    dens = np.array([dens_map[int(r["idx"])] for r in emb_rows])

    fig, ax = plt.subplots(1, 1, figsize=(6.8, 4.1), dpi=220, facecolor="white", layout="constrained")
    for i, nbrs in enumerate(g_emb.adj):
        for j in nbrs:
            if i < j:
                ax.plot(pts[[i, j], 0], pts[[i, j], 1], color="#C8CFDA", lw=1.2, zorder=1)

    c_idx = [int(r["idx"]) for r in emb_rows if int(r["idx"]) in center_to_k]
    ax.scatter(pts[c_idx, 0], pts[c_idx, 1], s=400, facecolors="none", edgecolors="#1E3A8A", lw=2.0,
               zorder=2, label="Locked logical center")
    dots = ax.scatter(pts[:, 0], pts[:, 1], c=dens, vmin=0.0, vmax=1.0, cmap=DENSITY_CMAP,
                      s=220, edgecolors="#263141", lw=0.85, zorder=3)

    label_offsets = {
        0: (-15, 0, "right", "center"),
        1: (-15, 0, "right", "center"),
        7: (0, 14, "center", "bottom"),
        19: (0, 14, "center", "bottom"),
        29: (13, 11, "left", "bottom"),
    }
    for i, ((px, py), p) in enumerate(zip(pts, dens)):
        ax.annotate(f"{i}", (px, py), xytext=(0, 0), textcoords="offset points", ha="center", va="center",
                    weight="bold", fontsize=7.8, color="black" if p > 0.22 else "white", zorder=4)
        ax.annotate(f"{p:.2f}", (px, py), xytext=(0, -11.5), textcoords="offset points", ha="center", va="top",
                    color="#242F40", fontsize=7.0, zorder=4)
        if i in center_to_k:
            k = center_to_k[i]
            iid = kern_json["kernel_to_internal"][k]
            tag = f"k{k}(z{iid})" if iid >= 20 else f"k{k}(v{iid})"
            dx, dy, ha, va = label_offsets[i]
            ax.annotate(tag, (px, py), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=8.0, weight="bold", color="#1E3A8A", zorder=5)

    ax.set_xlim(pts[:, 0].min() - 12.0, pts[:, 0].max() + 10.5)
    ax.set_ylim(pts[:, 1].min() - 7.5, pts[:, 1].max() + 9.0)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Long Axis $y$ ($\mu$m)")
    ax.set_ylabel(r"Short Axis $x$ ($\mu$m)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True, markerscale=0.55)
    ax.set_title(
        rf"$G_{{20}}\to K_{{2,3}}$ Site Excitation $\langle n_i \rangle$ (31 Atoms, 26ch, $T={qs['T_max_us']:.1f}\,\mu$s, "
        rf"$P_{{\mathrm{{emb,opt}}}}={100*qs['fine_grid_P_emb_opt']:.2f}\%$)",
        fontsize=10.2, fontweight="bold", pad=8,
    )
    cbar = fig.colorbar(dots, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label(r"Rydberg Excitation $\langle n_i \rangle$", fontsize=9.2)

    out_png, out_pdf = _save_both(fig, fig_dir, "fig_k23_rydberg_density")
    shutil.copy2(out_png, out_dir / "N31_RYDBERG_DENSITY.png")
    return out_png, out_pdf


def write_report(best_name: str, summary: dict, report_dir: Path, hashes: dict[str, str]) -> None:
    rows = summary["comparison_table"]
    best_q = summary["runs"][best_name]["quantum_summary"]
    best_d = summary["runs"][best_name]["shots_decoded_summary"]
    opt_emb_w = int(best_q["opt_emb_weight"])
    opt_orig_w = int(best_d["best_lifted_solution"]["exact_opt_weight"])
    lines = [
        f"# Weighted $K_{{2,3}}$ Ancilla-Only GRAPE Verification Suite (Best: `{best_name}`)",
        "",
        "Baseline & GRAPE rows evaluated on unified Strang-Chebyshev fine grid ($\\Delta t = 0.0125\\,\\mu$s; 4,096 unrepaired shots).",
        "",
        f"| Scheme | Policy | $M$ | $T_{{\\max}}$ ($\\mu$s) | Fine $P_{{\\text{{emb,opt}}}}$ | $\\langle W_{{\\text{{emb}}}}\\rangle$ / {opt_emb_w} | 4,096-Shot $W^*={opt_orig_w}$ | Legal | Illegal | Fine $k_4$ Trap | Shot $k_4$ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        p_orig = f"{100*r['shot_orig_exact_opt_rate']:.2f}%" if r["shot_orig_exact_opt_rate"] is not None else "—"
        p_leg = f"{100*r['shot_decoded_legal_rate']:.2f}%" if r["shot_decoded_legal_rate"] is not None else "—"
        p_ill = f"{100*r['decoded_illegal_rate']:.2f}%" if r["decoded_illegal_rate"] is not None else "—"
        lines.append(
            f"| `{r['name']}` | `{r['center_control_policy']}` | {r['n_channels']} | {r['T_max_us']:.1f} | "
            f"{100*r['fine_P_emb_opt']:.2f}% | {r['fine_mean_emb_w']:.2f} | {p_orig} | {p_leg} | {p_ill} | "
            f"{100*r['trap_k4_fine_prob']:.2f}% | {100*r['trap_k4_shot_rate']:.2f}% |"
        )
    lines.extend([
        "",
        "Notes:",
        "- `4,096-Shot W*` is obtained from center-atom readout and two-stage exact lift-back without classical repair; this does not require all ancillas to sit in the embedded ground state and can therefore slightly exceed `Fine P_emb,opt`.",
        "- All GRAPE runs exited cleanly at fixed L-BFGS-B iteration caps (`STOP: TOTAL NO. of ITERATIONS REACHED LIMIT`, recorded under `stopping_status` and `fg_evals` in `planA_v2_ancilla_grape_summary.json`).",
        "",
        "## SHA-256 Verification",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ])
    for fname, h in hashes.items():
        lines.append(f"| `{fname}` | `{h}` |")
    (report_dir / "PRESENTATION-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grape-data", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape"))
    ap.add_argument("--cyclic-data", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"))
    ap.add_argument("--summary-json", type=Path, default=REPO / "gadget-reduction" / "planA_v2_ancilla_grape_summary.json")
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "showcase-gadget-er20-ancilla-grape")
    ap.add_argument("--fig-dir", type=Path, default=REPO / "gadget-reduction" / "figures")
    args = ap.parse_args()

    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
    runs = summary["runs"]
    best_name = max(runs.keys(), key=lambda k: runs[k]["quantum_summary"]["fine_grid_P_emb_opt"])
    best_dir = args.grape_data / best_name
    best_info = runs[best_name]

    orig_json = json.loads((args.cyclic_data / "orig_graph.json").read_text(encoding="utf-8"))
    kern_json = json.loads((args.cyclic_data / "kernel_graph.json").read_text(encoding="utf-8"))
    g_emb = bridge.read_metis(args.cyclic_data / "kernel_emb.metis")
    emb_rows = read_csv_rows(args.cyclic_data / "emb_coords.csv")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_conv, _ = render_k23_convergence(summary, args.grape_data, args.fig_dir)
    p_succ, _ = render_k23_success_rates(summary, args.fig_dir)
    p_trap, _ = render_k23_trap_suppression(summary, args.fig_dir)
    p_perf_trap, _ = render_k23_perf_and_traps(summary, args.fig_dir)
    p_mech, _ = render_k23_mechanism_waveform(args.grape_data, args.fig_dir)
    p_env, _ = render_k23_detuning_envelope(best_dir, best_info, args.fig_dir)
    p_top, _ = render_k23_top6_shots(best_info, args.fig_dir)
    p_lift1, _ = render_k23_lift_stage1(best_info, orig_json, kern_json, g_emb, emb_rows, args.fig_dir)
    p_lift2, _ = render_k23_lift_stage2(best_info, orig_json, kern_json, args.fig_dir)
    p_dens, _ = render_gadget_rydberg_density(best_dir, best_info, kern_json, g_emb, emb_rows, args.fig_dir, args.out_dir)

    mirrored = [args.out_dir / "N31_RYDBERG_DENSITY.png"]
    for src_p in (p_conv, p_succ, p_trap, p_perf_trap, p_mech, p_env, p_top, p_lift1, p_lift2, p_dens):
        dst_rep = args.out_dir / src_p.name
        shutil.copy2(src_p, dst_rep)
        mirrored.append(dst_rep)

    hashes = {}
    for p in mirrored:
        h = sha256(p)
        dst_dat = args.grape_data / p.name
        shutil.copy2(p, dst_dat)
        assert sha256(dst_dat) == h, f"DATA mirror SHA mismatch on {p.name}"
        if p.name != "N31_RYDBERG_DENSITY.png":
            assert sha256(args.fig_dir / p.name) == h, f"Figures mirror SHA mismatch on {p.name}"
        hashes[p.name] = h

    (args.out_dir / "PRESENTATION_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    write_report(best_name, summary, args.out_dir, hashes)
    print(json.dumps({"best_run": best_name, "hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()

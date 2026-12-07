"""Render the refactored ablation, zero-shot transfer, and C_5 second-topology figures:
  Uniform single-column figures in gadget-reduction/figures/:
    1. fig_k23_ablation_bars.{png,pdf}
    2. fig_k23_ablation_convergence.{png,pdf}
    3. fig_k23_transfer_T2.{png,pdf}         (standalone T=2.0 us transfer ↑)
    4. fig_k23_transfer_T4.{png,pdf}         (standalone T=4.0 us transfer ↑)
    5. fig_c5_success_rates.{png,pdf}
    6. fig_c5_convergence.{png,pdf}
    7. fig_c5_double_lift_rates.{png,pdf}
    8. fig_c5_vs_k23_waveforms.{png,pdf}
    9. fig_c5_detuning_envelope.{png,pdf}
   10. fig_c5_top6_shots.{png,pdf}
   11. fig_c5_lift_stage1.{png,pdf}          (1x2: Physical 30-Atom C_5 Gadget -> 5-Vertex Kernel)
   12. fig_c5_lift_stage2.{png,pdf}          (1x2: Double-Lifted G18 -> Exact 2^18 Reference)
   13. fig_c5_rydberg_density.{png,pdf}      (landscape N=30 site density; mirrored as N30_RYDBERG_DENSITY.png)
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


def compute_graph_layout(orig_json: dict, min_dist: float = 0.30) -> dict[int, tuple[float, float]]:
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
    for _ in range(90):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dvec = coords[i] - coords[j]
                dist = np.linalg.norm(dvec)
                if dist < min_dist:
                    push = (min_dist - dist) * 0.35 * (dvec / max(dist, 1e-4))
                    coords[i] += push
                    coords[j] -= push
                    moved = True
        if not moved:
            break
    coords -= coords.mean(axis=0)
    coords /= max(np.abs(coords).max(), 1e-6)
    return {i: (float(coords[i, 0]), float(coords[i, 1])) for i in range(n)}


def render_ablation_bars(ablation_csv: Path, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Five-Method Control Ablation Bars on G20 -> K_{2,3} (↑)."""
    ab_rows = {r["name"]: r for r in read_csv_rows(ablation_csv)}
    order_T2 = [
        ("baseline_T2", "Linear\nBase"),
        ("global_T2", "Global\n(2ch)"),
        ("grouped_T2", "Grouped\n(2ch)"),
        ("per_ancilla_T2", "Site-Anc\n(26ch)"),
        ("all31_T2", "All-Atom\n(31ch)"),
    ]
    order_T4 = [
        ("baseline_T4", "Linear\nBase"),
        ("global_T4", "Global\n(2ch)"),
        ("grouped_T4", "Grouped\n(2ch)"),
        ("per_ancilla_T4", "Site-Anc\n(26ch)"),
        ("all31_T4", "All-Atom\n(31ch)"),
    ]
    x_pos = np.array([0, 1.15, 2.30, 3.45, 4.60, 6.25, 7.40, 8.55, 9.70, 10.85])
    combined = order_T2 + order_T4
    p_emb = [100.0 * float(ab_rows[k]["fine_P_emb_opt"]) for k, _ in combined]
    p_shot = [100.0 * float(ab_rows[k]["shot_orig_exact_opt_rate"]) for k, _ in combined]
    w_bar = 0.36

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=220, facecolor="white", layout="constrained")
    b1 = ax.bar(x_pos - w_bar / 2, p_emb, width=w_bar, color="#2563EB", label=r"Exact 31-Atom GS $P_{\mathrm{emb,opt}}$")
    b2 = ax.bar(x_pos + w_bar / 2, p_shot, width=w_bar, color="#10B981", label=r"Lifted 20v MWIS $W^*=45$ (4,096 shots)")
    for bar, v in zip(b1, p_emb):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                rotation=90, fontsize=7.4, color="#1E3A8A", fontweight="bold")
    for bar, v in zip(b2, p_shot):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                rotation=90, fontsize=7.4, color="#065F46", fontweight="bold")

    ax.axvline(5.425, color="#64748B", ls="--", lw=1.1)
    ax.text(2.30, 131.0, r"Fast Evolution ($T = 2.0\,\mu$s)", ha="center", fontsize=8.8, weight="bold", color="#334155")
    ax.text(8.55, 131.0, r"Moderate Evolution ($T = 4.0\,\mu$s)", ha="center", fontsize=8.8, weight="bold", color="#334155")
    ax.annotate("Center-lock gap:\n0.49 pp", xy=(4.025, 113.0), xytext=(4.025, 121.0),
                ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F766E",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA", edgecolor="#0D9488", lw=0.75))
    ax.annotate("Center-lock gap:\n0.03 pp", xy=(10.275, 114.0), xytext=(10.275, 121.0),
                ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F766E",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#F0FDFA", edgecolor="#0D9488", lw=0.75))
    ax.set_xticks(x_pos, [lbl for _, lbl in combined], fontsize=8.2)
    ax.set_ylim(0, 146)
    ax.set(ylabel="Success Probability / Rate (%)")
    ax.set_title(r"Five-Method Control Ablation on $G_{20}\to K_{2,3}$ ($D=1.10\times 10^6$)", pad=28)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.1, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=True)
    return _save_both(fig, fig_dir, "fig_k23_ablation_bars")


def render_ablation_convergence(grape_data_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Answer-blind convergence at T=4.0 us (4 key controls, ↑)."""
    curve_specs = [
        ("global_T4", "#D97706", "--", "o", r"Global $\Omega+\Delta$ (2ch, $T=4\,\mu$s)"),
        ("grouped_T4", "#2563EB", "--", "^", r"Grouped Ancilla (2ch, $T=4\,\mu$s)"),
        ("per_ancilla_T4", "#0D9488", "-", "D", r"Site-Ancilla Locked-Center (26ch, $T=4\,\mu$s)"),
        ("all31_T4", "#7C3AED", ":", "s", r"All-Atom Unlocked Upper Bound (31ch, $T=4\,\mu$s)"),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    for rname, col, ls, mk, lbl in curve_specs:
        hrows = read_csv_rows(grape_data_dir / rname / "optimization_history.csv")
        fgs = [int(r["fg_eval"]) for r in hrows]
        pops = [100.0 * float(r["P_emb_opt"]) for r in hrows]
        ax.plot(fgs, pops, color=col, ls=ls, marker=mk, markersize=4.6, lw=2.1, alpha=0.92, label=lbl)

    ax.annotate(
        "Locking all 5 centers incurs\nonly 0.03 pp gap (99.47% vs 99.50%)",
        xy=(20, 99.47), xytext=(14.6, 88.5),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor="#0D9488", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.0),
    )
    ax.set_ylim(40, 106)
    ax.set(
        xlabel="Gradient-Evaluation Step",
        ylabel=r"Exact Ground-State Probability $P_{\mathrm{emb,opt}}$ (%)",
        title=r"Answer-Blind Convergence at $T = 4.0\,\mu$s (4 Key Controls)",
    )
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="lower right", frameon=True)
    return _save_both(fig, fig_dir, "fig_k23_ablation_convergence")


def _render_single_transfer_fig(
    tx_insts: list[dict],
    methods: list[tuple[str, str, str]],
    title: str,
    fig_dir: Path,
    stem: str,
) -> tuple[Path, Path]:
    same_rows = [r for r in tx_insts if r["side"] == "same_opt_00111"]
    flip_rows = [r for r in tx_insts if r["side"] == "flipped_opt_11000"]
    nm = len(methods)
    x_same = np.arange(nm, dtype=float) * 1.25
    x_flip = np.arange(nm, dtype=float) * 1.25 + (nm * 1.25 + 0.95)
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=220, facecolor="white", layout="constrained")
    for idx_m, (mkey, _, col) in enumerate(methods):
        vals_s = np.array([100.0 * float(r["results"][mkey]["P_emb_opt"]) for r in same_rows])
        vals_f = np.array([100.0 * float(r["results"][mkey]["P_emb_opt"]) for r in flip_rows])
        mean_s = float(vals_s.mean())
        mean_f = float(vals_f.mean())

        ax.bar(x_same[idx_m], mean_s, width=0.66, color=col, alpha=0.28, edgecolor=col, linewidth=1.4)
        ax.bar(x_flip[idx_m], mean_f, width=0.66, color=col, alpha=0.28, edgecolor=col, linewidth=1.4)

        jit_s = rng.uniform(-0.14, 0.14, size=len(vals_s))
        jit_f = rng.uniform(-0.14, 0.14, size=len(vals_f))
        ax.scatter(x_same[idx_m] + jit_s, vals_s, s=24, color=col, edgecolors="#1E293B", linewidths=0.5, zorder=4)
        ax.scatter(x_flip[idx_m] + jit_f, vals_f, s=24, color=col, edgecolors="#1E293B", linewidths=0.5, zorder=4)

        ax.text(x_same[idx_m], max(vals_s.max(), mean_s) + 2.5, f"Mean\n{mean_s:.1f}%",
                ha="center", va="bottom", fontsize=7.6, weight="bold", color="#0F172A", linespacing=0.95)
        ax.text(x_flip[idx_m], max(vals_f.max(), mean_f) + 2.5, f"{mean_f:.2f}%",
                ha="center", va="bottom", fontsize=7.7, color="#334155")

    sep_x = 0.5 * (x_same[-1] + x_flip[0])
    ax.axvline(sep_x, color="#64748B", ls="--", lw=1.1)
    ax.text(0.5 * (x_same[0] + x_same[-1]), 117.0, "Same-Opt Branch 00111 (n=8)",
            ha="center", fontsize=8.6, weight="bold", color="#065F46")
    ax.text(0.5 * (x_flip[0] + x_flip[-1]), 117.0, "Flipped Branch 11000 (n=8)",
            ha="center", fontsize=8.6, weight="bold", color="#9A3412")
    all_xticks = list(x_same) + list(x_flip)
    all_xlabels = [lbl for _, lbl, _ in methods] * 2
    ax.set_xticks(all_xticks, all_xlabels, fontsize=7.9)
    ax.set_ylim(0, 127)
    ax.set(
        ylabel=r"Zero-Shot Ground-State $P_{\mathrm{emb,opt}}$ (%)",
        title=title,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _save_both(fig, fig_dir, stem)


def render_transfer_split_figs(transfer_json: Path, fig_dir: Path) -> tuple[tuple[Path, Path], tuple[Path, Path]]:
    """Split zero-shot transfer into two uniform standalone panels: T=2.0 us (5 schemes) & T=4.0 us (4 schemes)."""
    tx_insts = json.loads(transfer_json.read_text(encoding="utf-8"))["instances"]
    methods_T2 = [
        ("baseline_T2", "Linear\nBase", "#64748B"),
        ("global_T2", "Global\n2ch", "#F59E0B"),
        ("grouped_T2", "Grouped\n2ch", "#0EA5E9"),
        ("per_ancilla_T2", "Site\n26ch", "#0D9488"),
        ("all31_T2", "All\n31ch", "#7C3AED"),
    ]
    methods_T4 = [
        ("baseline_T4", "Linear\nBase", "#64748B"),
        ("global_T4", "Global\n2ch", "#D97706"),
        ("grouped_T4", "Grouped\n2ch", "#2563EB"),
    ]
    if tx_insts and "per_ancilla_T4" in tx_insts[0]["results"]:
        methods_T4.append(("per_ancilla_T4", "Site\n26ch", "#0D9488"))
    methods_T4.append(("all31_T4", "All\n31ch", "#4C1D95"))
    p_t2 = _render_single_transfer_fig(
        tx_insts, methods_T2,
        rf"16-Instance Zero-Shot Transfer at $T = 2.0\,\mu\mathrm{{s}}$ ({len(methods_T2)} Schemes)",
        fig_dir, "fig_k23_transfer_T2",
    )
    p_t4 = _render_single_transfer_fig(
        tx_insts, methods_T4,
        rf"16-Instance Zero-Shot Transfer at $T = 4.0\,\mu\mathrm{{s}}$ ({len(methods_T4)} Schemes)",
        fig_dir, "fig_k23_transfer_T4",
    )
    return p_t2, p_t4


def render_c5_success_rates(c5_summary: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: C_5 Exact 30-Atom GS P_emb,opt & Cross-Topology Transfer Bars (↑)."""
    runs = c5_summary["runs"]
    xtopo = c5_summary["cross_topology_transfer_from_K23"]
    cats = [
        ("Linear\nBase", 100.0 * xtopo["T2"]["baseline_P_emb_opt"], None),
        ("K2,3->C5\nReuse", 100.0 * xtopo["T2"]["transfer_P_emb_opt"], None),
        ("C5 Grp\n2ch", 100.0 * runs["grouped_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["grouped_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("C5 Anc\n25ch", 100.0 * runs["per_ancilla_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["per_ancilla_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("Linear\nBase", 100.0 * xtopo["T4"]["baseline_P_emb_opt"], None),
        ("K2,3->C5\nReuse", 100.0 * xtopo["T4"]["transfer_P_emb_opt"], None),
        ("C5 Grp\n2ch", 100.0 * runs["grouped_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["grouped_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("C5 Anc\n25ch", 100.0 * runs["per_ancilla_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["per_ancilla_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
    ]
    xA = np.array([0.0, 1.05, 2.25, 3.45, 4.90, 5.95, 7.15, 8.35])
    wA = 0.36

    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=220, facecolor="white", layout="constrained")
    b1_handle = None
    b2_handle = None
    for i, (_, v_emb, v_shot) in enumerate(cats):
        if v_shot is None:
            bar1 = ax.bar(xA[i], v_emb, width=wA * 1.15, color="#2563EB",
                          label=r"Exact 30-Atom GS $P_{\mathrm{emb,opt}}$" if b1_handle is None else None)
            if b1_handle is None:
                b1_handle = bar1
            ax.text(xA[i], v_emb + 1.6, f"{v_emb:.1f}", ha="center", va="bottom",
                    fontsize=7.5, color="#1E3A8A", fontweight="bold")
        else:
            bar1 = ax.bar(xA[i] - wA / 2, v_emb, width=wA, color="#2563EB",
                          label=r"Exact 30-Atom GS $P_{\mathrm{emb,opt}}$" if b1_handle is None else None)
            bar2 = ax.bar(xA[i] + wA / 2, v_shot, width=wA, color="#10B981",
                          label=r"Lifted 18v MWIS $W^*=35$ (4,096 shots)" if b2_handle is None else None)
            if b1_handle is None:
                b1_handle = bar1
            if b2_handle is None:
                b2_handle = bar2
            ax.text(xA[i] - wA / 2 - 0.045, v_emb + 1.6, f"{v_emb:.1f}", ha="center", va="bottom",
                    fontsize=7.3, color="#1E3A8A", fontweight="bold")
            ax.text(xA[i] + wA / 2 + 0.045, v_shot + 1.6, f"{v_shot:.1f}", ha="center", va="bottom",
                    fontsize=7.3, color="#065F46", fontweight="bold")
    ax.axvline(4.175, color="#64748B", ls="--", lw=1.1)
    ax.text(1.70, 108.0, r"Fast ($T = 2.0\,\mu$s)", ha="center", fontsize=8.8, weight="bold", color="#334155")
    ax.text(6.65, 108.0, r"Moderate ($T = 4.0\,\mu$s)", ha="center", fontsize=8.8, weight="bold", color="#334155")
    ax.set_xticks(xA, [c[0] for c in cats], fontsize=8.1)
    ax.set_ylim(0, 127)
    ax.set(
        ylabel="Success Probability / Rate (%)",
        title=r"Second Topology $G_{18}\to C_5$: Ground State & Cross-Topology Reuse",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)
    return _save_both(fig, fig_dir, "fig_c5_success_rates")


def render_c5_perf_and_lift(c5_summary: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Merged stacked 2-panel Fig for C_5: (a) GS fidelity & cross-topology reuse, (b) double-lift legality & exact MWIS."""
    runs = c5_summary["runs"]
    xtopo = c5_summary["cross_topology_transfer_from_K23"]
    cats = [
        ("Linear\nBase", 100.0 * xtopo["T2"]["baseline_P_emb_opt"], None),
        ("K2,3->C5\nReuse", 100.0 * xtopo["T2"]["transfer_P_emb_opt"], None),
        ("C5 Grp\n2ch", 100.0 * runs["grouped_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["grouped_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("C5 Anc\n25ch", 100.0 * runs["per_ancilla_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["per_ancilla_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("Linear\nBase", 100.0 * xtopo["T4"]["baseline_P_emb_opt"], None),
        ("K2,3->C5\nReuse", 100.0 * xtopo["T4"]["transfer_P_emb_opt"], None),
        ("C5 Grp\n2ch", 100.0 * runs["grouped_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["grouped_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("C5 Anc\n25ch", 100.0 * runs["per_ancilla_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["per_ancilla_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
    ]
    xA = np.array([0.0, 1.05, 2.25, 3.45, 4.90, 5.95, 7.15, 8.35])
    wA = 0.36

    rnames = ["grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4"]
    rlabels = ["Grouped 2ch\nT=2.0 us", "Site-Anc 25ch\nT=2.0 us", "Grouped 2ch\nT=4.0 us", "Site-Anc 25ch\nT=4.0 us"]
    opt_rates = [100.0 * runs[k]["shots_decoded_summary"]["shot_orig_exact_opt_rate"] for k in rnames]
    leg_rates = [100.0 * runs[k]["shots_decoded_summary"]["shot_decoded_legal_rate"] for k in rnames]
    xC = np.arange(len(rnames), dtype=float)
    wC = 0.32

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(6.9, 6.4), dpi=220, facecolor="white",
        gridspec_kw={"hspace": 0.44}, layout="constrained",
    )

    b1_handle, b2_handle = None, None
    for i, (_, v_emb, v_shot) in enumerate(cats):
        if v_shot is None:
            bar1 = ax_top.bar(xA[i], v_emb, width=wA * 1.15, color="#2563EB",
                              label=r"Fine-Grid 30-Atom GS $P_{\mathrm{emb,opt}}$" if b1_handle is None else None)
            if b1_handle is None:
                b1_handle = bar1
            ax_top.text(xA[i], v_emb + 1.8, f"{v_emb:.1f}%", ha="center", va="bottom",
                        rotation=90, fontsize=7.3, color="#1E3A8A", fontweight="bold")
        else:
            bar1 = ax_top.bar(xA[i] - wA / 2, v_emb, width=wA, color="#2563EB",
                              label=r"Fine-Grid 30-Atom GS $P_{\mathrm{emb,opt}}$" if b1_handle is None else None)
            bar2 = ax_top.bar(xA[i] + wA / 2, v_shot, width=wA, color="#10B981",
                              label=r"Lifted 18v MWIS $W^*=35$ (4,096 shots)" if b2_handle is None else None)
            if b1_handle is None:
                b1_handle = bar1
            if b2_handle is None:
                b2_handle = bar2
            ax_top.text(xA[i] - wA / 2, v_emb + 1.8, f"{v_emb:.1f}%", ha="center", va="bottom",
                        rotation=90, fontsize=7.2, color="#1E3A8A", fontweight="bold")
            ax_top.text(xA[i] + wA / 2, v_shot + 1.8, f"{v_shot:.1f}%", ha="center", va="bottom",
                        rotation=90, fontsize=7.2, color="#065F46", fontweight="bold")
    ax_top.axvline(4.175, color="#64748B", ls="--", lw=1.1)
    ax_top.text(1.70, 124.0, r"Fast ($T = 2.0\,\mu$s)", ha="center", fontsize=8.4, weight="bold", color="#334155")
    ax_top.text(6.65, 124.0, r"Moderate ($T = 4.0\,\mu$s)", ha="center", fontsize=8.4, weight="bold", color="#334155")
    ax_top.set_xticks(xA, [c[0] for c in cats], fontsize=7.9)
    ax_top.set_ylim(0, 136)
    ax_top.set_ylabel("Success Probability / Rate (%)")
    ax_top.set_title(r"(a) Second Topology $G_{18}\to C_5$: Ground State & Cross-Topology Reuse", loc="left", pad=24)
    ax_top.grid(axis="y", alpha=0.25)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(fontsize=7.8, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=True)

    bc1 = ax_bot.bar(xC - wC / 2, leg_rates, width=wC, color="#60A5FA", label="Legal Decoded 18v Rate")
    bc2 = ax_bot.bar(xC + wC / 2, opt_rates, width=wC, color="#10B981", label=r"Exact Optimal MWIS $W^*=35$")
    for bar, v in zip(bc1, leg_rates):
        ax_bot.text(bar.get_x() + bar.get_width() / 2 - 0.03, v + 1.6, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=7.7, weight="bold", color="#1E3A8A")
    for bar, v in zip(bc2, opt_rates):
        ax_bot.text(bar.get_x() + bar.get_width() / 2 + 0.03, v + 1.6, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=7.7, weight="bold", color="#065F46")
    ax_bot.axvline(1.5, color="#94A3B8", ls="--", lw=1.1)
    ax_bot.set_xticks(xC, rlabels, fontsize=8.3)
    ax_bot.set_ylim(0, 120)
    ax_bot.set_ylabel("Decoded Rate (%)")
    ax_bot.set_title(r"(b) Unrepaired 4,096-Shot Double-Lift Legality & Optimal Recovery on $G_{18}$", loc="left", pad=24)
    ax_bot.grid(axis="y", alpha=0.25)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_bot.legend(fontsize=7.9, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=True)
    return _save_both(fig, fig_dir, "fig_c5_perf_and_lift")


def render_c5_convergence(c5_data_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Answer-blind convergence on frustrated odd cycle C_5 (legend ordered top-to-bottom)."""
    styles = [
        ("per_ancilla_T4", "#7C3AED", "-", "D", r"$C_5$ Site-Ancilla 25ch ($T=4.0\,\mu$s)"),
        ("per_ancilla_T2", "#0D9488", "--", "s", r"$C_5$ Site-Ancilla 25ch ($T=2.0\,\mu$s)"),
        ("grouped_T4", "#2563EB", "-", "^", r"$C_5$ Grouped 2ch ($T=4.0\,\mu$s)"),
        ("grouped_T2", "#0EA5E9", "--", "o", r"$C_5$ Grouped 2ch ($T=2.0\,\mu$s)"),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    for rname, col, ls, mk, lbl in styles:
        hrows = read_csv_rows(c5_data_dir / rname / "optimization_history.csv")
        fgs = [int(r["fg_eval"]) for r in hrows]
        pops = [100.0 * float(r["P_emb_opt"]) for r in hrows]
        ax.plot(fgs, pops, color=col, ls=ls, marker=mk, markersize=4.6, lw=2.0, label=lbl)
    ax.set_ylim(-2, 108)
    ax.set(
        xlabel="Gradient-Evaluation Step",
        ylabel=r"Ground-State Probability $P_{\mathrm{emb,opt}}$ (%)",
        title=r"Answer-Blind Convergence on Frustrated Odd Cycle $C_5$",
    )
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.1, loc="center right", bbox_to_anchor=(0.985, 0.54), frameon=True)
    return _save_both(fig, fig_dir, "fig_c5_convergence")


def render_c5_double_lift_rates(c5_summary: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Unrepaired 4,096-shot double-lift legality & exact MWIS W*=35 on G_18."""
    runs = c5_summary["runs"]
    rnames = ["grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4"]
    rlabels = ["Grouped 2ch\nT=2.0 us", "Site-Anc 25ch\nT=2.0 us", "Grouped 2ch\nT=4.0 us", "Site-Anc 25ch\nT=4.0 us"]
    opt_rates = [100.0 * runs[k]["shots_decoded_summary"]["shot_orig_exact_opt_rate"] for k in rnames]
    leg_rates = [100.0 * runs[k]["shots_decoded_summary"]["shot_decoded_legal_rate"] for k in rnames]
    xC = np.arange(len(rnames), dtype=float)
    wC = 0.34

    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    bc1 = ax.bar(xC - wC / 2, leg_rates, width=wC, color="#60A5FA", label="Legal Decoded 18v Rate")
    bc2 = ax.bar(xC + wC / 2, opt_rates, width=wC, color="#10B981", label=r"Exact Optimal MWIS $W^*=35$")
    for bar, v in zip(bc1, leg_rates):
        ax.text(bar.get_x() + bar.get_width() / 2 - 0.03, v + 1.5, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.8, weight="bold", color="#1E3A8A")
    for bar, v in zip(bc2, opt_rates):
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.03, v + 1.5, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.8, weight="bold", color="#065F46")
    ax.set_xticks(xC, rlabels, fontsize=8.5)
    ax.set_ylim(0, 120)
    ax.set(
        ylabel="Decoded Success Rate (%)",
        title=r"Unrepaired Double-Lift Legality & Exact Optimal on $G_{18}$",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)
    return _save_both(fig, fig_dir, "fig_c5_double_lift_rates")


def render_c5_vs_k23_waveforms(c5_data_dir: Path, k23_data_dir: Path, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: 2-channel boundary-zero waveforms at T=4.0 us (C_5 vs K_{2,3})."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0), dpi=220, facecolor="white", layout="constrained")
    specs_D = [
        (c5_data_dir / "grouped_T4" / "best_pulse.csv", "#2563EB", "#DC2626", "-", r"$C_5$ (frustrated)"),
        (k23_data_dir / "grouped_T4" / "best_pulse.csv", "#64748B", "#9333EA", "--", r"$K_{2,3}$ (bipartite)"),
    ]
    for pcsv, col_c, col_e, ls, topo in specs_D:
        prows = read_csv_rows(pcsv)
        cols = list(prows[0].keys())
        ch_cols = [c for c in cols if c.endswith("_delta_MHz")]
        assert len(ch_cols) == 2
        t_m = np.array([float(r["t_mid_us"]) for r in prows])
        t_max_p = t_m[-1] + (t_m[1] - t_m[0]) * 0.5
        t_f = np.concatenate(([0.0], t_m / t_max_p, [1.0]))
        d_ch = np.concatenate(([0.0], [float(r[ch_cols[0]]) for r in prows], [0.0]))
        d_en = np.concatenate(([0.0], [float(r[ch_cols[1]]) for r in prows], [0.0]))
        ax.plot(t_f, d_ch, color=col_c, ls=ls, lw=2.1, label=f"{topo}: Chain")
        ax.plot(t_f, d_en, color=col_e, ls=ls, lw=1.8, label=f"{topo}: Endpoint")
    ax.axhline(0.0, color="#111827", lw=1.3, ls=":", label=r"Locked centers ($\delta_c\equiv 0$)")
    ax.set_ylim(-1.08, 1.25)
    ax.set(
        xlabel=r"Normalized Evolution Time $t / T_{\max}$",
        ylabel=r"Ancilla Detuning Offset $\delta_a(t)/2\pi$ (MHz)",
        title=r"2-Channel Boundary-Zero Waveforms at $T=4.0\,\mu$s ($C_5$ vs. $K_{2,3}$)",
    )
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True)
    return _save_both(fig, fig_dir, "fig_c5_vs_k23_waveforms")


def render_c5_detuning_envelope(run_dir: Path, run_info: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: C_5 pure ancilla detuning offsets delta_a(t)/2pi (raw unsmoothed, MHz) vs. 5 locked centers."""
    qs = run_info["quantum_summary"]
    t_max = float(qs["T_max_us"])
    pulse_rows = read_csv_rows(run_dir / "best_pulse.csv")
    atom_det_rows = read_csv_rows(run_dir / "best_atom_detuning_MHz.csv")

    t_mid = np.array([float(r["t_mid_us"]) for r in pulse_rows])
    t_full = np.concatenate(([0.0], t_mid, [t_max]))

    pcols = list(pulse_rows[0].keys())
    cen_cols = [c for c in atom_det_rows[0].keys() if "center_locked" in c]
    anc_cols_hi = [c for c in pcols if c.startswith("anc_") and "_w28_delta_MHz" in c]
    anc_cols_lo = [c for c in pcols if c.startswith("anc_") and "_w14_delta_MHz" in c]
    assert len(cen_cols) == 5 and len(anc_cols_hi) == 18 and len(anc_cols_lo) == 7, (
        f"Unexpected C5 counts: centers={len(cen_cols)}, w28={len(anc_cols_hi)}, w14={len(anc_cols_lo)}"
    )

    mat_hi = np.array([[float(r[c]) for c in anc_cols_hi] for r in pulse_rows])
    mat_lo = np.array([[float(r[c]) for c in anc_cols_lo] for r in pulse_rows])
    full_hi = np.vstack([np.zeros((1, mat_hi.shape[1])), mat_hi, np.zeros((1, mat_hi.shape[1]))])
    full_lo = np.vstack([np.zeros((1, mat_lo.shape[1])), mat_lo, np.zeros((1, mat_lo.shape[1]))])

    fig, ax = plt.subplots(figsize=(6.8, 4.4), dpi=220, facecolor="white", layout="constrained")
    ax.axhspan(-0.72, 0.72, color="#F8FAFC", alpha=0.6, zorder=0)

    hi_min, hi_max, hi_mean = full_hi.min(axis=1), full_hi.max(axis=1), full_hi.mean(axis=1)
    lo_min, lo_max, lo_mean = full_lo.min(axis=1), full_lo.max(axis=1), full_lo.mean(axis=1)

    ax.fill_between(t_full, hi_min, hi_max, color="#0EA5E9", alpha=0.22,
                    label=rf"Chain ancillas ({len(anc_cols_hi)} sites, $w=28$, $\tilde{{w}}=0.824$)", zorder=1)
    ax.plot(t_full, hi_min, color="#0284C7", lw=0.85, alpha=0.65, zorder=2)
    ax.plot(t_full, hi_max, color="#0284C7", lw=0.85, alpha=0.65, zorder=2)
    ax.plot(t_full, hi_mean, color="#0369A1", lw=2.0, label="Chain ancillas (raw group mean)", zorder=4)

    ax.fill_between(t_full, lo_min, lo_max, color="#F59E0B", alpha=0.20,
                    label=rf"Endpoint ancillas ({len(anc_cols_lo)} sites, $w=14$, $\tilde{{w}}=0.412$)", zorder=1)
    ax.plot(t_full, lo_min, color="#D97706", lw=0.85, alpha=0.65, ls=":", zorder=2)
    ax.plot(t_full, lo_max, color="#D97706", lw=0.85, alpha=0.65, ls=":", zorder=2)
    ax.plot(t_full, lo_mean, color="#B45309", lw=2.0, ls="-.", label="Endpoint ancillas (raw group mean)", zorder=4)

    ax.axhline(0.0, color="#111827", ls="--", lw=1.5,
               label=rf"5 locked centers ($\delta_c\equiv 0$ atop $\tilde{{w}}_c\Delta_{{\mathrm{{base}}}}$)", zorder=5)

    max_abs = max(float(np.max(np.abs(full_hi))), float(np.max(np.abs(full_lo))))
    ax.text(0.985, 0.04,
            rf"Raw unsmoothed optimizer output | $\max|\delta_a|/2\pi = {max_abs:.3f}\,\mathrm{{MHz}}$" + "\n" +
            r"Total detuning: $\Delta_i(t)=\tilde{w}_i\Delta_{\mathrm{base}}(t)+\delta_i(t)$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, color="#334155",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E1", lw=0.75))

    ax.set_xlim(0.0, t_max)
    ax.set_ylim(-0.76, 0.76)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, labelspacing=0.24, frameon=True)
    ax.set(
        xlabel=r"Evolution Time $t$ ($\mu$s)",
        ylabel=r"Pure Ancilla Offset $\delta_a(t)/2\pi$ (MHz)",
    )
    ax.set_title(rf"$C_5$ Site-Ancilla (25ch) Pure Detuning Offsets ($T={t_max:.1f}\,\mu$s, Raw)", pad=44)
    return _save_both(fig, fig_dir, "fig_c5_detuning_envelope")


def render_c5_top6_shots(run_info: dict, fig_dir: Path) -> tuple[Path, Path]:
    """Standalone Fig: Top-6 raw observed decoded C_5 kernel outcomes from 4,096 shots (↑)."""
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
        title=rf"Decoded $C_5$ Outcomes (Top-6 of 4,096 Shots, 25ch $T={t_max:.1f}\,\mu$s)",
    )
    return _save_both(fig, fig_dir, "fig_c5_top6_shots")


def render_c5_lift_stage1(
    run_info: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    fig_dir: Path,
) -> tuple[Path, Path]:
    """Split 1x2 Stage 1: Physical 30-Atom C_5 Gadget -> Decoded 5-Vertex Pentagon Kernel."""
    qs = run_info["quantum_summary"]
    dl = run_info["shots_decoded_summary"]
    centers = qs["center_atoms_locked"]
    center_to_k = {a: k for k, a in enumerate(centers)}

    opt_emb_bs = qs["top10_fine"][0]["bitstring"]
    assert qs["top10_fine"][0]["is_opt"]
    opt_emb_sel = {i for i, ch in enumerate(opt_emb_bs) if ch == "1"}
    kern_sel = set(kern_json["opt_vertices"])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 4.45), dpi=220, facecolor="white")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.14, top=0.81, wspace=0.10)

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
            vid = kern_json["kernel_to_internal"][k]
            if y >= max(ys_g) - 0.6:
                dx, dy, ha, va = 0, 12, "center", "bottom"
            else:
                dx = 11 if x >= xmid else -11
                dy = -5 if y <= min(ys_g) + 0.6 else 5
                ha = "left" if dx > 0 else "right"
                va = "center"
            ax0.annotate(f"k{k}/v{vid}\n(a{i})", (x, y), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, va=va, fontsize=7.5, weight="bold", color="#1E3A8A", zorder=4)
    ax0.set_xlim(min(xs_g) - 2.3, max(xs_g) + 2.5)
    ax0.set_ylim(min(ys_g) - 1.5, max(ys_g) + 3.0)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title(
        f"(a) Physical King's-Grid Gadget (30 Atoms)\n"
        f"W_emb={qs['opt_emb_weight']}, P_opt={100*qs['fine_grid_P_emb_opt']:.2f}% (shots {100*dl['shot_emb_opt_rate']:.2f}%)",
        fontsize=9.8, pad=8,
    )

    k_pos = {
        k: (0.72 * float(np.cos(np.pi / 2 - 2 * np.pi * k / 5)), 0.72 * float(np.sin(np.pi / 2 - 2 * np.pi * k / 5)))
        for k in range(5)
    }
    for u, v in kern_json["edges"]:
        ax1.plot([k_pos[u][0], k_pos[v][0]], [k_pos[u][1], k_pos[v][1]], c="#9AAABD", lw=1.25, alpha=0.70, zorder=0)
    for k, (x, y) in k_pos.items():
        sel = k in kern_sel
        vid = kern_json["kernel_to_internal"][k]
        ax1.scatter(x, y, s=260, c="#2563EB" if sel else "#EEF2F7",
                    edgecolors="#1E3A8A" if sel else "#64748B", lw=1.2, zorder=2)
        dy_off, va_txt = (12, "bottom") if y >= -0.1 else (-13, "top")
        ax1.annotate(f"k{k} / v{vid}\nw={kern_json['weights'][k]} (a{centers[k]})",
                     (x, y), xytext=(0, dy_off), textcoords="offset points", ha="center", va=va_txt,
                     fontsize=7.9, linespacing=0.92, zorder=3)
    ax1.set_xlim(-1.22, 1.22)
    ax1.set_ylim(-1.12, 1.12)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(
        rf"(b) Decoded $C_5$ Kernel (5 Vertices)" + "\n"
        rf"$W_K={kern_json['opt_weight']}$, rate={100*dl['shot_decoded_opt_rate']:.2f}% ({dl['shot_decoded_opt_count']:,}/4,096)",
        fontsize=9.8,
    )

    corresp = "  |  ".join(f"a{centers[k]}->k{k}->v{kern_json['kernel_to_internal'][k]}" for k in sorted(kern_sel))
    fig.text(
        0.5, 0.045,
        f"Selected kernel mapping: {corresp}   (blue = selected in 4,096 unrepaired shots)",
        ha="center", fontsize=8.2, color="#334155",
    )
    return _save_both(fig, fig_dir, "fig_c5_lift_stage1")


def render_c5_lift_stage2(
    run_info: dict,
    orig_json: dict,
    kern_json: dict,
    fig_dir: Path,
) -> tuple[Path, Path]:
    """Split 1x2 Stage 2: Edge-Preserving Double-Lifted G18 vs. Exact 2^18 Reference."""
    dl = run_info["shots_decoded_summary"]
    lifted_sel = set(dl["best_lifted_solution"]["vertices"])
    classical_sel = set(orig_json["opt_vertices"])
    assert lifted_sel == classical_sel

    retained_direct = set(kern_json["kernel_to_internal"])
    restored_other = sorted(lifted_sel - (retained_direct & lifted_sel))
    offset = int(orig_json["opt_weight"]) - int(kern_json["opt_weight"])

    fig, (ax2, ax3) = plt.subplots(1, 2, figsize=(7.4, 4.4), dpi=220, facecolor="white")
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.15, top=0.84, wspace=0.08)

    o_pos = compute_graph_layout(orig_json)
    for panel, ax in ((2, ax2), (3, ax3)):
        for u, v in orig_json["edges"]:
            ax.plot([o_pos[u][0], o_pos[v][0]], [o_pos[u][1], o_pos[v][1]], c="#9AAABD", lw=0.85, alpha=0.45, zorder=0)
        for v, (x, y) in o_pos.items():
            sel = v in (lifted_sel if panel == 2 else classical_sel)
            if panel == 2:
                if sel:
                    col, ec = ("#2563EB", "#1E3A8A") if v in retained_direct else ("#F59E0B", "#92400E")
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
        f"(a) Double-Lifted Non-UDG $G_{{18}}$ (18v, 41e)\n"
        f"W={dl['best_lifted_solution']['weight']} = {kern_json['opt_weight']} + offset {offset} ({len(lifted_sel)} vertices)",
        fontsize=9.8,
    )
    ax3.set_title(
        f"(b) Independent Exact Classical Reference\n"
        rf"MWIS $W^*={orig_json['opt_weight']}$ (unique, exact $2^{{18}}$ enumeration)",
        fontsize=9.8,
    )

    fig.text(
        0.5, 0.048,
        "Blue: direct kernel (v0, v4)   |   Amber: local-rule restored ("
        + ",".join(f"v{v}" for v in restored_other) + f", +{offset})   |   Purple: exact reference",
        ha="center", fontsize=8.0, color="#334155",
    )
    return _save_both(fig, fig_dir, "fig_c5_lift_stage2")


def render_c5_rydberg_density(
    run_dir: Path,
    run_info: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    fig_dir: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Landscape N=30 Rydberg Excitation Density (y horizontal, x vertical)."""
    qs = run_info["quantum_summary"]
    centers = qs["center_atoms_locked"]
    center_to_k = {a: k for k, a in enumerate(centers)}

    dens_rows = read_csv_rows(run_dir / "site_densities.csv")
    dens_map = {int(r["atom_idx"]): float(r["rydberg_density"]) for r in dens_rows}

    raw_y = np.array([float(r["pos_y_um"]) for r in emb_rows])
    raw_x = np.array([float(r["pos_x_um"]) for r in emb_rows])
    pts = np.column_stack([raw_y - raw_y.min() + 5.0, raw_x - raw_x.min() + 5.0])
    dens = np.array([dens_map[int(r["idx"])] for r in emb_rows])

    fig, ax = plt.subplots(1, 1, figsize=(6.6, 4.5), dpi=220, facecolor="white", layout="constrained")
    for i, nbrs in enumerate(g_emb.adj):
        for j in nbrs:
            if i < j:
                ax.plot(pts[[i, j], 0], pts[[i, j], 1], color="#C8CFDA", lw=1.2, zorder=1)

    c_idx = [int(r["idx"]) for r in emb_rows if int(r["idx"]) in center_to_k]
    ax.scatter(pts[c_idx, 0], pts[c_idx, 1], s=255, facecolors="none", edgecolors="#1E3A8A", lw=1.9,
               zorder=2, label="Locked logical center")
    dots = ax.scatter(pts[:, 0], pts[:, 1], c=dens, vmin=0.0, vmax=1.0, cmap=DENSITY_CMAP,
                      s=140, edgecolors="#263141", lw=0.8, zorder=3)

    label_offsets = {
        0: (-13, 0, "right", "center"),
        1: (-13, 0, "right", "center"),
        7: (0, 13, "center", "bottom"),
        18: (-12, 10, "right", "bottom"),
        27: (13, 0, "left", "center"),
    }
    for i, ((px, py), p) in enumerate(zip(pts, dens)):
        ax.annotate(f"{i}", (px, py), xytext=(0, 0), textcoords="offset points", ha="center", va="center",
                    weight="bold", fontsize=7.0, color="black" if p > 0.22 else "white", zorder=4)
        y_den_off = -10.5 if i in center_to_k else -7.8
        ax.annotate(f"{p:.2f}", (px, py), xytext=(0, y_den_off), textcoords="offset points", ha="center", va="top",
                    color="#242F40", fontsize=6.2, zorder=4)
        if i in center_to_k:
            k = center_to_k[i]
            vid = kern_json["kernel_to_internal"][k]
            dx, dy, ha, va = label_offsets[i]
            ax.annotate(f"k{k}(v{vid})", (px, py), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, fontsize=8.0, weight="bold", color="#1E3A8A", zorder=5)

    ax.set_xlim(pts[:, 0].min() - 12.0, pts[:, 0].max() + 12.0)
    ax.set_ylim(pts[:, 1].min() - 6.0, pts[:, 1].max() + 7.5)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Long Axis $y$ ($\mu$m)")
    ax.set_ylabel(r"Short Axis $x$ ($\mu$m)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, markerscale=0.55)
    ax.set_title(
        rf"$G_{{18}}\to C_5$ Site Excitation $\langle n_i \rangle$ (30 Atoms, 25ch, $T={qs['T_max_us']:.1f}\,\mu$s, "
        rf"$P_{{\mathrm{{emb,opt}}}}={100*qs['fine_grid_P_emb_opt']:.2f}\%$)",
        fontsize=10.2, fontweight="bold", pad=8,
    )
    cbar = fig.colorbar(dots, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label(r"Rydberg Excitation $\langle n_i \rangle$", fontsize=9.2)

    out_png, out_pdf = _save_both(fig, fig_dir, "fig_c5_rydberg_density")
    shutil.copy2(out_png, out_dir / "N30_RYDBERG_DENSITY.png")
    return out_png, out_pdf


def write_c5_report(best_name: str, summary: dict, report_dir: Path, hashes: dict[str, str]) -> None:
    rows = summary["comparison_table"]
    best_q = summary["runs"][best_name]["quantum_summary"]
    best_d = summary["runs"][best_name]["shots_decoded_summary"]
    opt_emb_w = int(best_q["opt_emb_weight"])
    opt_orig_w = int(best_d["best_lifted_solution"]["exact_opt_weight"])
    lines = [
        f"# Second-Topology Showcase: $G_{{18}} \\to C_5$ (Best: `{best_name}`)",
        "",
        "All baselines & GRAPE runs evaluated on unified Strang-Chebyshev fine grid ($\\Delta t = 0.0125\\,\\mu$s or $0.00833\\,\\mu$s; 4,096 shots).",
        "",
        f"| Run | Policy | $M$ | $T_{{\\max}}$ ($\\mu$s) | Base $P_{{\\text{{emb,opt}}}}$ | Fine $P_{{\\text{{emb,opt}}}}$ | $\\langle W_{{\\text{{emb}}}}\\rangle$ / {opt_emb_w} | 4,096-Shot $W^*={opt_orig_w}$ | Legal | Illegal |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | `{r['center_control_policy']}` | {r['n_channels']} | {r['T_max_us']:.1f} | {100*r['baseline_P_emb_opt']:.2f}% | "
            f"{100*r['fine_P_emb_opt']:.2f}% | {r['fine_mean_emb_w']:.2f} | {100*r['shot_orig_exact_opt_rate']:.2f}% | "
            f"{100*r['shot_decoded_legal_rate']:.2f}% | {100*r['decoded_illegal_rate']:.2f}% |"
        )
    lines.extend([
        "",
        "Notes:",
        "- `4,096-Shot W*` is obtained from center-atom readout and two-stage exact lift-back without classical repair; this does not require all ancillas to sit in the embedded ground state and can therefore slightly exceed `Fine P_emb,opt`.",
        "- All GRAPE runs exited cleanly at fixed L-BFGS-B iteration caps (`STOP: TOTAL NO. of ITERATIONS REACHED LIMIT`, recorded under `stopping_status` and `fg_evals` in `planA_v3_c5_summary.json`).",
        "",
        "## SHA-256 Verification",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ])
    for fn, h in hashes.items():
        lines.append(f"| `{fn}` | `{h}` |")
    (report_dir / "PRESENTATION-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_matplotlib()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k23-data", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape"))
    ap.add_argument("--c5-data", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"))
    ap.add_argument("--ablation-csv", type=Path, default=REPO / "gadget-reduction" / "planA_v2_ablation_summary.csv")
    ap.add_argument("--transfer-json", type=Path, default=REPO / "gadget-reduction" / "planA_v2_multiweight_transfer.json")
    ap.add_argument("--c5-summary-json", type=Path, default=REPO / "gadget-reduction" / "planA_v3_c5_summary.json")
    ap.add_argument("--fig-dir", type=Path, default=REPO / "gadget-reduction" / "figures")
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "showcase-gadget-er20-c5-ancilla-grape")
    args = ap.parse_args()

    ab_bars_png, _ = render_ablation_bars(args.ablation_csv, args.fig_dir)
    ab_conv_png, _ = render_ablation_convergence(args.k23_data, args.fig_dir)
    (tx_t2_png, _), (tx_t4_png, _) = render_transfer_split_figs(args.transfer_json, args.fig_dir)

    c5_summary = json.loads(args.c5_summary_json.read_text(encoding="utf-8"))
    runs = c5_summary["runs"]
    best_name = max(runs.keys(), key=lambda k: runs[k]["quantum_summary"]["fine_grid_P_emb_opt"])
    best_dir = args.c5_data / best_name
    best_info = runs[best_name]
    orig_json = c5_summary["orig_graph"]
    kern_json = c5_summary["kernel_graph"]
    g_emb = bridge.read_metis(args.c5_data / "kernel_emb.metis")
    emb_rows = read_csv_rows(args.c5_data / "emb_coords.csv")

    p_c5_succ, _ = render_c5_success_rates(c5_summary, args.fig_dir)
    p_c5_conv, _ = render_c5_convergence(args.c5_data, args.fig_dir)
    p_c5_dl, _ = render_c5_double_lift_rates(c5_summary, args.fig_dir)
    p_c5_perf_lift, _ = render_c5_perf_and_lift(c5_summary, args.fig_dir)
    p_c5_wf, _ = render_c5_vs_k23_waveforms(args.c5_data, args.k23_data, args.fig_dir)
    p_c5_env, _ = render_c5_detuning_envelope(best_dir, best_info, args.fig_dir)
    p_c5_top, _ = render_c5_top6_shots(best_info, args.fig_dir)
    p_c5_lift1, _ = render_c5_lift_stage1(best_info, kern_json, g_emb, emb_rows, args.fig_dir)
    p_c5_lift2, _ = render_c5_lift_stage2(best_info, orig_json, kern_json, args.fig_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_c5_dens, _ = render_c5_rydberg_density(best_dir, best_info, kern_json, g_emb, emb_rows, args.fig_dir, args.out_dir)

    mirrored = [args.out_dir / "N30_RYDBERG_DENSITY.png"]
    for src_p in (
        ab_bars_png, ab_conv_png, tx_t2_png, tx_t4_png,
        p_c5_succ, p_c5_conv, p_c5_dl, p_c5_perf_lift, p_c5_wf,
        p_c5_env, p_c5_top, p_c5_lift1, p_c5_lift2, p_c5_dens,
    ):
        dst_rep = args.out_dir / src_p.name
        shutil.copy2(src_p, dst_rep)
        mirrored.append(dst_rep)

    hashes = {}
    for p in mirrored:
        h = sha256(p)
        dst_dat = args.c5_data / p.name
        shutil.copy2(p, dst_dat)
        assert sha256(dst_dat) == h, f"DATA mirror SHA mismatch on {p.name}"
        if p.name != "N30_RYDBERG_DENSITY.png":
            assert sha256(args.fig_dir / p.name) == h, f"Figures mirror SHA mismatch on {p.name}"
        hashes[p.name] = h

    (args.out_dir / "PRESENTATION_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    write_c5_report(best_name, c5_summary, args.out_dir, hashes)
    print(json.dumps({"best_run": best_name, "hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()

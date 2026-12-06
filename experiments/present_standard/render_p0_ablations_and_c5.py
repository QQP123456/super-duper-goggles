"""Render Phase 4 publication figures & 12-point standard C_5 showcase suite:
  1. gadget-reduction/figures/fig8_ablation_and_multiweight_transfer.{png,pdf}
  2. gadget-reduction/figures/fig9_second_topology_c5.{png,pdf}
  3. reports/showcase-gadget-er20-c5-ancilla-grape/{GADGET_RESULT,GADGET_KERNEL_LIFT,N30_RYDBERG_DENSITY}.png
     + PRESENTATION-REPORT.md + PRESENTATION_HASHES.json (and SHA-256 identical mirrors to DATA).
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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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


def render_fig8_ablation_and_transfer(
    ablation_csv: Path,
    transfer_json: Path,
    grape_data_dir: Path,
    fig_dir: Path,
) -> tuple[Path, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    ab_rows = {r["name"]: r for r in read_csv_rows(ablation_csv)}
    tx_data = json.loads(transfer_json.read_text(encoding="utf-8"))
    tx_insts = tx_data["instances"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 12.2), layout="constrained")
    fig.patch.set_facecolor("white")

    # ---- Panel (A): 5-Method Ablation on er20_cyclic_nonudg (T=2.0 & T=4.0 us) ----
    axA = axes[0, 0]
    order_T2 = [
        ("baseline_T2", "Base\nT=2"),
        ("global_T2", "Global\nT=2"),
        ("grouped_T2", "Grp 2ch\nT=2"),
        ("per_ancilla_T2", "Anc 26ch\nT=2"),
        ("all31_T2", "All 31ch\nT=2"),
    ]
    order_T4 = [
        ("baseline_T4", "Base\nT=4"),
        ("global_T4", "Global\nT=4"),
        ("grouped_T4", "Grp 2ch\nT=4"),
        ("per_ancilla_T4", "Anc 26ch\nT=4"),
        ("all31_T4", "All 31ch\nT=4"),
    ]
    x_pos = np.array([0, 1.08, 2.16, 3.24, 4.32, 5.9, 6.98, 8.06, 9.14, 10.22])
    combined = order_T2 + order_T4
    p_emb = [100.0 * float(ab_rows[k]["fine_P_emb_opt"]) for k, _ in combined]
    p_shot = [
        100.0 * float(ab_rows[k]["shot_orig_exact_opt_rate"])
        if ab_rows[k]["shot_orig_exact_opt_rate"]
        else 0.0
        for k, _ in combined
    ]
    w_bar = 0.40
    b1 = axA.bar(x_pos - w_bar / 2, p_emb, width=w_bar, color="#2563eb", label=r"Exact $P_{\mathrm{emb,opt}}$ (31a GS)")
    b2 = axA.bar(x_pos + w_bar / 2, p_shot, width=w_bar, color="#10b981", label="Lifted 20v MWIS W=45 (4,096 shots)")
    b2[0].set_alpha(0.18)

    for idx_b, (bar, v) in enumerate(zip(b1, p_emb)):
        axA.text(bar.get_x() + bar.get_width() / 2 - 0.02, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color="#1e3a8a")
    for idx_b, (bar, v) in enumerate(zip(b2, p_shot)):
        lbl = "N/A" if idx_b == 0 else f"{v:.1f}"
        axA.text(bar.get_x() + bar.get_width() / 2 + 0.02, v + 1.1, lbl, ha="center", va="bottom", fontsize=6.7,
                 color="#64748b" if idx_b == 0 else "#065f46")

    axA.axvline(5.11, color="#64748b", ls="--", lw=1.1)
    axA.text(2.16, 108.5, r"Fast quench ($T = 2.0\,\mu\mathrm{s}$)", ha="center", fontsize=8.8, weight="bold", color="#334155")
    axA.text(8.06, 108.5, r"Moderate quench ($T = 4.0\,\mu\mathrm{s}$)", ha="center", fontsize=8.8, weight="bold", color="#334155")
    axA.set_xticks(x_pos, [lbl for _, lbl in combined], fontsize=7.9)
    axA.set_ylim(0, 128)
    axA.set(ylabel="Exact / Lifted Success (%)", title=r"(A) Five-Method Control Ablation on er20_cyclic_nonudg ($D=1.10\times 10^6$)")
    axA.grid(axis="y", alpha=0.25)
    axA.legend(fontsize=8.1, loc="upper center", ncol=2, frameon=True)

    # ---- Panel (B): FG Convergence Curves Across Ablations ----
    axB = axes[0, 1]
    curve_specs = [
        ("global_T2", "#f59e0b", "--", "o", "Global Ω+Δ 2ch (T=2μs)"),
        ("grouped_T2", "#0ea5e9", "--", "^", "Grp Anc 2ch (T=2μs)"),
        ("per_ancilla_T2", "#0d9488", "--", "s", "Per-Anc 26ch (T=2μs)"),
        ("all31_T2", "#9333ea", "--", "v", "All-31 Unlocked (T=2μs)"),
        ("global_T4", "#d97706", "-", "o", "Global Ω+Δ 2ch (T=4μs)"),
        ("grouped_T4", "#2563eb", "-", "^", "Grp Anc 2ch (T=4μs)"),
        ("per_ancilla_T4", "#047857", "-", "D", "Per-Anc 26ch (T=4μs)"),
        ("all31_T4", "#4c1d95", "-", "P", "All-31 Unlocked (T=4μs)"),
    ]
    for rname, col, ls, mk, lbl in curve_specs:
        hrows = read_csv_rows(grape_data_dir / rname / "optimization_history.csv")
        fgs = [int(r["fg_eval"]) for r in hrows]
        pops = [100.0 * float(r["P_emb_opt"]) for r in hrows]
        axB.plot(fgs, pops, color=col, ls=ls, marker=mk, markersize=3.8, lw=1.6, alpha=0.92, label=lbl)
    axB.set_ylim(-2, 108)
    axB.set(
        xlabel="L-BFGS-B FG evaluation",
        ylabel=r"Gadget ground-state probability $P_{\mathrm{emb,opt}}$ (%)",
        title="(B) Answer-Blind Energy Optimization Convergence",
    )
    axB.grid(alpha=0.25)
    axB.legend(fontsize=7.7, loc="lower right", ncol=2, frameon=True)

    # ---- Panels (C) & (D): 16-Weight Zero-Shot Transfer at T=2.0 and T=4.0 us ----
    def plot_transfer_panel(ax, methods: list[tuple[str, str, str]], t_label: str, panel_letter: str) -> None:
        same_rows = [r for r in tx_insts if r["side"] == "same_opt_00111"]
        flip_rows = [r for r in tx_insts if r["side"] == "flipped_opt_11000"]
        nm = len(methods)
        x_same = np.arange(nm, dtype=float)
        x_flip = np.arange(nm, dtype=float) + (nm + 1.1)
        rng = np.random.default_rng(42)

        for idx_m, (mkey, mlbl, col) in enumerate(methods):
            vals_s = np.array([100.0 * float(r["results"][mkey]["P_emb_opt"]) for r in same_rows])
            vals_f = np.array([100.0 * float(r["results"][mkey]["P_emb_opt"]) for r in flip_rows])
            mean_s = float(vals_s.mean())
            mean_f = float(vals_f.mean())

            ax.bar(x_same[idx_m], mean_s, width=0.62, color=col, alpha=0.28, edgecolor=col, linewidth=1.4)
            ax.bar(x_flip[idx_m], mean_f, width=0.62, color=col, alpha=0.28, edgecolor=col, linewidth=1.4)

            jit_s = rng.uniform(-0.14, 0.14, size=len(vals_s))
            jit_f = rng.uniform(-0.14, 0.14, size=len(vals_f))
            ax.scatter(x_same[idx_m] + jit_s, vals_s, s=24, color=col, edgecolors="#1e293b", linewidths=0.5, zorder=4)
            ax.scatter(x_flip[idx_m] + jit_f, vals_f, s=24, color=col, edgecolors="#1e293b", linewidths=0.5, zorder=4)

            ax.text(x_same[idx_m], max(vals_s.max(), mean_s) + 2.0, f"μ={mean_s:.1f}%",
                    ha="center", va="bottom", fontsize=7.6, weight="bold", color="#0f172a")
            ax.text(x_flip[idx_m], max(vals_f.max(), mean_f) + 2.0, f"μ={mean_f:.2f}%",
                    ha="center", va="bottom", fontsize=7.4, color="#334155")

        sep_x = nm + 0.05
        ax.axvline(sep_x, color="#64748b", ls="--", lw=1.1)
        ax.text(0.5 * (x_same[0] + x_same[-1]), 106.5, "Same-Opt Branch 00111 (n=8)",
                ha="center", fontsize=9.0, weight="bold", color="#065f46")
        ax.text(0.5 * (x_flip[0] + x_flip[-1]), 106.5, "Flipped-Opt Branch 11000 (n=8)",
                ha="center", fontsize=9.0, weight="bold", color="#9a3412")
        all_xticks = list(x_same) + list(x_flip)
        all_xlabels = [lbl for _, lbl, _ in methods] * 2
        ax.set_xticks(all_xticks, all_xlabels, fontsize=8.0)
        ax.set_ylim(0, 115)
        ax.set(
            ylabel=r"Zero-shot $P_{\mathrm{emb,opt}}$ (%)",
            title=f"({panel_letter}) 16-Weight Zero-Shot Transfer at {t_label} (Zero Retraining)",
        )
        ax.grid(axis="y", alpha=0.25)

    methods_T2 = [
        ("baseline_T2", "Base", "#64748b"),
        ("global_T2", "Global\n2ch", "#f59e0b"),
        ("grouped_T2", "Grp\n2ch", "#0ea5e9"),
        ("per_ancilla_T2", "Anc\n26ch", "#0d9488"),
        ("all31_T2", "All\n31ch", "#7c3aed"),
    ]
    methods_T4 = [
        ("baseline_T4", "Base", "#64748b"),
        ("global_T4", "Global\n2ch", "#d97706"),
        ("grouped_T4", "Grp\n2ch", "#2563eb"),
        ("all31_T4", "All\n31ch", "#4c1d95"),
    ]
    plot_transfer_panel(axes[1, 0], methods_T2, r"$T = 2.0\,\mu\mathrm{s}$", "C")
    plot_transfer_panel(axes[1, 1], methods_T4, r"$T = 4.0\,\mu\mathrm{s}$", "D")

    fig.suptitle(
        r"P0 Validation: Control Ablations & 16-Instance Zero-Shot Weight Transfer on 31-Atom $K_{2,3}$ Gadget",
        fontsize=14.2, weight="bold",
    )
    out_png = fig_dir / "fig8_ablation_and_multiweight_transfer.png"
    out_pdf = fig_dir / "fig8_ablation_and_multiweight_transfer.pdf"
    fig.savefig(out_png, dpi=220, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)
    return out_png, out_pdf


def render_fig9_c5_topology(
    c5_summary: dict,
    c5_data_dir: Path,
    k23_data_dir: Path,
    fig_dir: Path,
) -> tuple[Path, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = c5_summary["runs"]
    xtopo = c5_summary["cross_topology_transfer_from_K23"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.8), layout="constrained")
    fig.patch.set_facecolor("white")

    # ---- Panel (A): C_5 Exact P_emb,opt & Cross-Topology Transfer Bars ----
    axA = axes[0, 0]
    cats = [
        ("Base\nT=2μs", 100.0 * xtopo["T2"]["baseline_P_emb_opt"], None),
        ("K23→C5\nZero-Shot T=2", 100.0 * xtopo["T2"]["transfer_P_emb_opt"], None),
        ("C5 Grp 2ch\nT=2μs", 100.0 * runs["grouped_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["grouped_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("C5 Anc 25ch\nT=2μs", 100.0 * runs["per_ancilla_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["per_ancilla_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("Base\nT=4μs", 100.0 * xtopo["T4"]["baseline_P_emb_opt"], None),
        ("K23→C5\nZero-Shot T=4", 100.0 * xtopo["T4"]["transfer_P_emb_opt"], None),
        ("C5 Grp 2ch\nT=4μs", 100.0 * runs["grouped_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["grouped_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
        ("C5 Anc 25ch\nT=4μs", 100.0 * runs["per_ancilla_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100.0 * runs["per_ancilla_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]),
    ]
    xA = np.array([0, 1, 2, 3, 4.4, 5.4, 6.4, 7.4])
    wA = 0.36
    vals_emb = [c[1] for c in cats]
    vals_shot = [c[2] if c[2] is not None else 0.0 for c in cats]
    b1 = axA.bar(xA - wA / 2, vals_emb, width=wA, color="#2563eb", label=r"Exact $P_{\mathrm{emb,opt}}$ (30a GS)")
    b2 = axA.bar(xA + wA / 2, vals_shot, width=wA, color="#10b981", label="Lifted 18v MWIS W=35 (4,096 shots)")
    for idx_b, (bar, v) in enumerate(zip(b1, vals_emb)):
        axA.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, color="#1e3a8a")
    for idx_b, (bar, v) in enumerate(zip(b2, vals_shot)):
        if cats[idx_b][2] is None:
            bar.set_alpha(0.0)
        else:
            axA.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, color="#065f46")
    axA.axvline(3.7, color="#64748b", ls="--", lw=1.1)
    axA.text(1.5, 107.0, r"$T = 2.0\,\mu\mathrm{s}$", ha="center", fontsize=9.2, weight="bold", color="#334155")
    axA.text(5.9, 107.0, r"$T = 4.0\,\mu\mathrm{s}$", ha="center", fontsize=9.2, weight="bold", color="#334155")
    axA.set_xticks(xA, [c[0] for c in cats], fontsize=7.8)
    axA.set_ylim(0, 126)
    axA.set(ylabel="Success Probability / Rate (%)", title=r"(A) Second Topology er18_cyclic_to_c5 ($D=1.19\times 10^6$, 30 Atoms)")
    axA.grid(axis="y", alpha=0.25)
    axA.legend(fontsize=8.2, loc="upper center", ncol=2, frameon=True)

    # ---- Panel (B): FG Convergence Curves on C_5 ----
    axB = axes[0, 1]
    styles_B = [
        ("grouped_T2", "#0ea5e9", "--", "^", "C5 Grp 2ch (T=2μs)"),
        ("per_ancilla_T2", "#0d9488", "--", "s", "C5 Anc 25ch (T=2μs)"),
        ("grouped_T4", "#2563eb", "-", "^", "C5 Grp 2ch (T=4μs)"),
        ("per_ancilla_T4", "#7c3aed", "-", "D", "C5 Anc 25ch (T=4μs)"),
    ]
    for rname, col, ls, mk, lbl in styles_B:
        hrows = read_csv_rows(c5_data_dir / rname / "optimization_history.csv")
        fgs = [int(r["fg_eval"]) for r in hrows]
        pops = [100.0 * float(r["P_emb_opt"]) for r in hrows]
        axB.plot(fgs, pops, color=col, ls=ls, marker=mk, markersize=4.4, lw=1.9, label=lbl)
    axB.set_ylim(-2, 108)
    axB.set(
        xlabel="L-BFGS-B FG evaluation",
        ylabel=r"Gadget ground-state probability $P_{\mathrm{emb,opt}}$ (%)",
        title=r"(B) Answer-Blind Convergence on Frustrated Odd Cycle $C_5$",
    )
    axB.grid(alpha=0.25)
    axB.legend(fontsize=8.4, loc="lower right")

    # ---- Panel (C): 4,096-Shot Double-Lift Breakdown ----
    axC = axes[1, 0]
    rnames = ["grouped_T2", "per_ancilla_T2", "grouped_T4", "per_ancilla_T4"]
    rlabels = ["C5 Grp 2ch\nT=2μs", "C5 Anc 25ch\nT=2μs", "C5 Grp 2ch\nT=4μs", "C5 Anc 25ch\nT=4μs"]
    opt_rates = [100.0 * runs[k]["shots_decoded_summary"]["shot_orig_exact_opt_rate"] for k in rnames]
    leg_sub = [
        100.0 * (
            runs[k]["shots_decoded_summary"]["shot_decoded_legal_rate"]
            - runs[k]["shots_decoded_summary"]["shot_orig_exact_opt_rate"]
        )
        for k in rnames
    ]
    def_rates = [100.0 * runs[k]["shots_decoded_summary"]["copy_line_defect_rate"] for k in rnames]
    xC = np.arange(len(rnames))
    axC.bar(xC, opt_rates, width=0.52, color="#10b981", label="Exact Lifted 18v MWIS (W=35)")
    axC.bar(xC, leg_sub, width=0.52, bottom=opt_rates, color="#60a5fa", label="Legal Lifted Suboptimal (W<35)")
    axC.bar(xC, def_rates, width=0.52, bottom=np.array(opt_rates) + np.array(leg_sub), color="#f97316", label="Copy-Line Defect (invalid)")
    for i_c in range(len(rnames)):
        if opt_rates[i_c] > 6.0:
            axC.text(xC[i_c], opt_rates[i_c] / 2, f"{opt_rates[i_c]:.1f}%", ha="center", va="center", fontsize=8.4, weight="bold", color="white")
        else:
            axC.text(xC[i_c], opt_rates[i_c] + 1.5, f"{opt_rates[i_c]:.1f}%", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#065f46")
        axC.text(xC[i_c], 101.2, f"legal={opt_rates[i_c] + leg_sub[i_c]:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#1e293b")
    axC.set_xticks(xC, rlabels, fontsize=8.5)
    axC.set_ylim(0, 124)
    axC.set(ylabel="Share of 4,096 Raw Shots (%)", title="(C) 4,096-Shot Double-Lift Outcome Breakdown (No Repair)")
    axC.grid(axis="y", alpha=0.25)
    axC.legend(fontsize=7.9, loc="upper center", ncol=2, frameon=True)

    # ---- Panel (D): 2-Channel Ancilla Modulation Overlay (C_5 vs K_{2,3}) ----
    axD = axes[1, 1]
    specs_D = [
        (c5_data_dir / "grouped_T2" / "best_pulse.csv", "#0ea5e9", "#f59e0b", "--", "C5", "T=2μs"),
        (c5_data_dir / "grouped_T4" / "best_pulse.csv", "#2563eb", "#dc2626", "-", "C5", "T=4μs"),
        (k23_data_dir / "grouped_T4" / "best_pulse.csv", "#475569", "#9333ea", ":", "K2,3", "T=4μs"),
    ]
    for pcsv, col_c, col_e, ls, topo, tlbl in specs_D:
        prows = read_csv_rows(pcsv)
        cols = list(prows[0].keys())
        ch_cols = [c for c in cols if c.endswith("_delta_MHz")]
        assert len(ch_cols) == 2
        t_m = np.array([float(r["t_mid_us"]) for r in prows])
        t_max_p = t_m[-1] + (t_m[1] - t_m[0]) * 0.5
        t_f = np.concatenate(([0.0], t_m / t_max_p, [1.0]))
        d_ch = np.concatenate(([0.0], [float(r[ch_cols[0]]) for r in prows], [0.0]))
        d_en = np.concatenate(([0.0], [float(r[ch_cols[1]]) for r in prows], [0.0]))
        axD.plot(t_f, d_ch, color=col_c, ls=ls, lw=1.9, label=f"{topo} Chain ({tlbl})")
        axD.plot(t_f, d_en, color=col_e, ls=ls, lw=1.6, label=f"{topo} End ({tlbl})")
    axD.axhline(0.0, color="#111827", lw=1.3, ls="-.", label=r"Locked centers ($\delta_c\equiv 0$)")
    axD.set(
        xlabel="Normalized time t / T_max",
        ylabel=r"Learned ancilla offset $\delta_a(t)/2\pi$ (MHz)",
        title=r"(D) Boundary-Zero 2-Channel Waveforms ($C_5$ vs $K_{2,3}$)",
    )
    axD.grid(alpha=0.25)
    axD.legend(fontsize=7.6, loc="lower left", ncol=2)

    fig.suptitle(
        r"Second Irreducible Topology Validation: Edge-Preserving Reduction $\to$ 30-Atom Weighted $C_5$ Gadget",
        fontsize=14.0, weight="bold",
    )
    out_png = fig_dir / "fig9_second_topology_c5.png"
    out_pdf = fig_dir / "fig9_second_topology_c5.pdf"
    fig.savefig(out_png, dpi=220, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)
    return out_png, out_pdf


def render_c5_gadget_result(
    run_name: str,
    run_dir: Path,
    run_info: dict,
    orig_json: dict,
    kern_json: dict,
    embed_info: dict,
    out_dir: Path,
) -> Path:
    qs = run_info["quantum_summary"]
    dl = run_info["shots_decoded_summary"]
    t_max = float(qs["T_max_us"])

    pulse_rows = read_csv_rows(run_dir / "best_pulse.csv")
    atom_det_rows = read_csv_rows(run_dir / "best_atom_detuning_MHz.csv")
    hist_rows = read_csv_rows(run_dir / "optimization_history.csv")

    t_mid = np.array([float(r["t_mid_us"]) for r in pulse_rows])
    t_full = np.concatenate(([0.0], t_mid, [t_max]))
    om_mid = np.array([float(r["omega_MHz"]) for r in pulse_rows])
    om_full = np.concatenate(([0.0], om_mid, [0.0]))
    db_mid = np.array([float(r["delta_base_MHz"]) for r in pulse_rows])
    db_full = np.concatenate(([db_mid[0]], db_mid, [db_mid[-1]]))

    fig, axes = plt.subplots(3, 2, figsize=(15, 14), layout="constrained")
    fig.patch.set_facecolor("white")

    ax = axes[0, 0]
    ax.plot(t_full, om_full, color="#2563eb", lw=2.0, label="Optimized run (global Omega fixed)")
    ax.plot(t_full, om_full, "--", color="#f97316", lw=1.4, label="Initial baseline sweep")
    ax.legend(fontsize=9)
    ax.set(xlabel="Time (\u03bcs)", ylabel="\u03a9_re / 2\u03c0 (MHz)",
           title="Physical pulse channel: omega_re (untouched by ancilla-GRAPE)")

    ax = axes[1, 0]
    ax.plot(t_full, np.zeros_like(t_full), color="#2563eb", lw=2.0, label="Optimized (real drive = 0)")
    ax.plot(t_full, np.zeros_like(t_full), "--", color="#f97316", lw=1.4, label="Initial = 0")
    ax.set_ylim(-1.0, 1.0)
    ax.legend(fontsize=9)
    ax.set(xlabel="Time (\u03bcs)", ylabel="\u03a9_im / 2\u03c0 (MHz)", title="Physical pulse channel: omega_im")

    ax = axes[2, 0]
    ax.plot(t_full, 1.0 * db_full, "--", color="#94a3b8", lw=1.4, label=r"Initial reference ($\tilde{w}=1.0$)")
    ax.plot(t_full, 0.411765 * db_full, ":", color="#94a3b8", lw=1.4, label=r"Initial ancilla endpoint ($\tilde{w}=0.41$)")

    all_cols = list(atom_det_rows[0].keys())
    cen_cols = [c for c in all_cols if "center_locked" in c]
    anc_cols = [c for c in all_cols if "ancilla_grape" in c]
    anc_w_vals = sorted({int(c.split("_w")[-1]) for c in anc_cols}, reverse=True)
    max_anc_w, min_anc_w = anc_w_vals[0], anc_w_vals[-1]
    anc_cols_hi = [c for c in anc_cols if c.endswith(f"_w{max_anc_w}")]
    anc_cols_lo = [c for c in anc_cols if c.endswith(f"_w{min_anc_w}")]

    mat_hi = np.array([[float(r[c]) for c in anc_cols_hi] for r in atom_det_rows])
    mat_lo = np.array([[float(r[c]) for c in anc_cols_lo] for r in atom_det_rows])
    wt_hi = max_anc_w / float(max(max_anc_w, 34))
    wt_lo = min_anc_w / float(max(max_anc_w, 34))
    # Infer exact w_tilde boundaries from last slice ratio
    wt_hi_exact = round(float(mat_hi[-1, 0]) / float(db_mid[-1]), 4)
    wt_lo_exact = round(float(mat_lo[-1, 0]) / float(db_mid[-1]), 4)

    for mat_g, wt_g, fc, lc, lbl_tag in (
        (mat_hi, wt_hi_exact, "#0ea5e9", "#0284c7", f"chain w={max_anc_w} ({len(anc_cols_hi)}x)"),
        (mat_lo, wt_lo_exact, "#f59e0b", "#d97706", f"end w={min_anc_w} ({len(anc_cols_lo)}x)"),
    ):
        gmin = np.concatenate(([wt_g * db_full[0]], mat_g.min(axis=1), [wt_g * db_full[-1]]))
        gmax = np.concatenate(([wt_g * db_full[0]], mat_g.max(axis=1), [wt_g * db_full[-1]]))
        gmean = np.concatenate(([wt_g * db_full[0]], mat_g.mean(axis=1), [wt_g * db_full[-1]]))
        ax.fill_between(t_full, gmin, gmax, color=fc, alpha=0.22, label=f"GRAPE {lbl_tag} spread")
        ax.plot(t_full, gmean, color=lc, lw=1.9, label=f"GRAPE {lbl_tag} mean")

    c_styles = [("#1e3a8a", "-"), ("#4338ca", "-."), ("#7c3aed", (0, (4, 1.5, 1, 1.5))), ("#be123c", ":"), ("#0f766e", (0, (2, 1)))]
    seen_cw = set()
    for c in cen_cols:
        arr = np.array([float(r[c]) for r in atom_det_rows])
        wt = round(arr[-1] / db_mid[-1], 3)
        if wt in seen_cw:
            continue
        col, ls = c_styles[len(seen_cw) % len(c_styles)]
        seen_cw.add(wt)
        full_arr = np.concatenate(([wt * db_full[0]], arr, [wt * db_full[-1]]))
        ax.plot(t_full, full_arr, color=col, ls=ls, lw=1.7, label=rf"Center LOCKED ($\tilde{{w}}$={wt:.2f})")

    ax.legend(fontsize=7.1, loc="upper left", ncol=1)
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u0394_i / 2\u03c0 (MHz)",
        title=r"Local detuning: locked centers ($\delta_c\equiv 0$) vs GRAPE ancillas ($\delta_a(0)=\delta_a(T)=0$)",
    )

    ax_hist = axes[0, 1]
    fgs = [int(r["fg_eval"]) for r in hist_rows]
    e_costs = [float(r["energy_cost"]) for r in hist_rows]
    ax_hist.plot(fgs, e_costs, ".-", color="#2563eb", lw=1.8, markersize=6.5,
                 label=r"Energy cost $-\langle W_{\mathrm{emb}}\rangle$ (answer-blind)")
    opt_emb_w = int(qs["opt_emb_weight"])
    ax_hist.axhline(-opt_emb_w, color="#8b5cf6", ls=":", lw=1.7,
                    label=f"Classical exact gadget optimum = -{opt_emb_w}")
    ax_hist.annotate(
        f"Init baseline\n<W>={qs['baseline_mean_emb_w']:.2f}\nP_opt={100*qs['baseline_P_emb_opt']:.1f}%",
        (fgs[0], e_costs[0]),
        xytext=(36, -24),
        textcoords="offset points",
        fontsize=8.3,
        color="#475569",
        arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=0.8),
    )
    best_fg_idx = int(np.argmin(e_costs))
    ax_hist.annotate(
        f"Fine-grid verified\n<W>={qs['fine_grid_mean_emb_w']:.2f}\nP_opt={100*qs['fine_grid_P_emb_opt']:.2f}%",
        (fgs[best_fg_idx], e_costs[best_fg_idx]),
        xytext=(-125, 24),
        textcoords="offset points",
        fontsize=8.5,
        weight="bold",
        color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=0.9),
    )
    ax_hist.set_ylim(min(-opt_emb_w - 2.5, min(e_costs) - 2.5), max(e_costs) + 3.0)
    ax_hist.legend(fontsize=8.6, loc="upper right")
    ax_hist.set(
        xlabel="L-BFGS-B FG evaluation (not accepted iter)",
        ylabel="Gadget energy cost (-\u27e8W_emb\u27e9)",
        title=f"Ancilla-GRAPE convergence ({run_name}, M={qs['n_channels']} ancilla channels, T={t_max:.1f} \u03bcs)",
    )

    ax_top = axes[1, 1]
    pat = re.compile(r"^([01]+)\(legal=([01]),w=(\d+)\)$")
    labels, pcts, cols = [], [], []
    for item in dl["top_kernel_outcomes"][:10]:
        m = pat.match(item["state"])
        assert m
        bs, leg, w = m.group(1), int(m.group(2)), int(m.group(3))
        labels.append(f"{bs}  W={w}" + ("" if leg == 1 else "  invalid"))
        pcts.append(100.0 * float(item["rate"]))
        cols.append("#32936f" if leg == 1 else "#e58f65")
    bars = ax_top.barh(labels[::-1], pcts[::-1], color=cols[::-1])
    ax_top.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=8.8)
    ax_top.set_xlim(0, max(pcts) * 1.24)
    ax_top.tick_params(axis="y", labelsize=8.8)
    ax_top.set(
        xlabel="Observed frequency across 4,096 raw shots (%)",
        title=r"Top decoded $C_5$ kernel states from 4,096 shots (green: independent)",
    )

    ax_sum = axes[2, 1]
    ax_sum.axis("off")
    r0_n = embed_info["route0_direct"]["n_emb"]
    r2_n = embed_info["route2_kernel"]["n_emb"]
    n_shots = int(dl["n_shots"])
    kw_opt = int(kern_json["opt_weight"])
    offset = int(orig_json["opt_weight"]) - kw_opt
    text = (
        f"Ancilla-Only GRAPE ({run_name}) on er18_cyclic_to_c5 -> 30-atom C_5 Gadget\n\n"
        f"Red Line 1 (Locked centers): 5 centers {qs['center_atoms_locked']} strictly at w_tilde * Delta_base(t);\n"
        f"  {qs['n_channels']} ancilla channels modulated with sin^2(pi*t/T) so delta_a(0)=delta_a(T)=0 (H(T) intact).\n"
        f"Red Line 2 (Answer-blind): Minimize -<W_emb> + {qs['lambda_smooth']:.5f}*smooth (zero bitstring knowledge).\n"
        f"Edge-preserving 4-rule reduction: 18v (41e, 2-connected leaf-free) -> 5v C_5 (enable_fold2=False), offset={offset}\n"
        f"King's-grid gadget: {r2_n} atoms / {qs['m_emb']} edges (vs {r0_n} direct, -{100*(1-r2_n/r0_n):.2f}% atoms), D={qs['D']:,}\n\n"
        f"Optimization: {qs['iters_accepted']} accepted iters, {qs['fg_evals']} FG evals ({qs['opt_wall_sec']:.1f}s)\n"
        f"  max|delta_a| = {qs['max_abs_delta_MHz']:.3f} MHz | dt_opt={qs['dt_opt_us']:.5f} us -> dt_verify={qs['dt_verify_us']:.5f} us\n"
        f"  Fine-grid verification: overlap={qs['overlap_fidelity_opt_vs_fine']:.6f}, max|dP|={qs['max_prob_diff_opt_vs_fine']:.2e}, norm_err={qs['norm_err_fine']:.2e}\n"
        f"  Exact P_emb,opt: {100*qs['baseline_P_emb_opt']:.2f}% (baseline) -> {100*qs['fine_grid_P_emb_opt']:.2f}% (verified)\n"
        f"  <W_emb>: {qs['baseline_mean_emb_w']:.2f} -> {qs['fine_grid_mean_emb_w']:.2f} / {opt_emb_w}\n\n"
        f"{n_shots:,} raw projective shots (NO classical repair):\n"
        f"  Exact 30-atom GS: {100*dl['shot_emb_opt_rate']:.2f}% ({dl['shot_emb_opt_count']}/{n_shots})\n"
        f"  Decoded legal on C_5 & lifted legal on 18v: {100*dl['shot_decoded_legal_rate']:.2f}% ({dl['shot_decoded_legal_count']}/{n_shots})\n"
        f"  Exact 18v original MWIS W={orig_json['opt_weight']} ({kw_opt}+{offset}): {100*dl['shot_orig_exact_opt_rate']:.2f}% ({dl['shot_orig_exact_opt_count']}/{n_shots})\n"
        f"  Gadget copy-line defect (invalid): {100*dl['copy_line_defect_rate']:.2f}% ({dl['copy_line_defect_count']}/{n_shots})\n"
    )
    ax_sum.text(0.0, 1.0, text, va="top", fontsize=8.4, wrap=True)

    out_path = out_dir / "GADGET_RESULT.png"
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    return out_path


def render_c5_kernel_lift(
    run_name: str,
    run_info: dict,
    orig_json: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    out_dir: Path,
) -> Path:
    qs = run_info["quantum_summary"]
    dl = run_info["shots_decoded_summary"]
    centers = qs["center_atoms_locked"]
    center_to_k = {a: k for k, a in enumerate(centers)}

    opt_emb_bs = qs["top10_fine"][0]["bitstring"]
    assert qs["top10_fine"][0]["is_opt"]
    opt_emb_sel = {i for i, ch in enumerate(opt_emb_bs) if ch == "1"}
    kern_sel = set(kern_json["opt_vertices"])
    lifted_sel = set(dl["best_lifted_solution"]["vertices"])
    classical_sel = set(orig_json["opt_vertices"])
    assert lifted_sel == classical_sel

    retained_direct = set(kern_json["kernel_to_internal"])
    restored_other = sorted(lifted_sel - (retained_direct & lifted_sel))
    offset = int(orig_json["opt_weight"]) - int(kern_json["opt_weight"])

    fig, axes = plt.subplots(1, 4, figsize=(24, 8.8))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.25, top=0.84, wspace=0.08)

    # Panel 1: 30-atom King's-grid GS
    ax0 = axes[0]
    emb_pos = {int(r["idx"]): (float(r["grid_x"]), float(r["grid_y"])) for r in emb_rows}
    for i, nbrs in enumerate(g_emb.adj):
        for j in nbrs:
            if i < j:
                ax0.plot([emb_pos[i][0], emb_pos[j][0]], [emb_pos[i][1], emb_pos[j][1]],
                         c="#9aaabd", lw=0.75, alpha=0.55, zorder=0)
    xs_g = [emb_pos[int(r["idx"])][0] for r in emb_rows]
    ys_g = [emb_pos[int(r["idx"])][1] for r in emb_rows]
    xmid = 0.5 * (min(xs_g) + max(xs_g))
    for r in emb_rows:
        i = int(r["idx"])
        x, y = emb_pos[i]
        sel = i in opt_emb_sel
        is_c = i in center_to_k
        col = ("#2563eb" if sel else "#eef2f7") if is_c else ("#60a5fa" if sel else "#eef2f7")
        ec = "#1e3a8a" if is_c else ("#1d4ed8" if sel else "#64748b")
        sz = 230 if is_c else (115 if sel else 70)
        lw = 2.0 if is_c else 0.9
        ax0.scatter(x, y, s=sz, c=col, edgecolors=ec, linewidths=lw, zorder=2)
        if is_c:
            k = center_to_k[i]
            vid = kern_json["kernel_to_internal"][k]
            if y >= max(ys_g) - 0.6:
                dx, dy, ha = 0, 15, "center"
            else:
                dx = 14 if x >= xmid else -14
                dy = -7 if y <= min(ys_g) + 0.6 else 7
                ha = "left" if dx > 0 else "right"
            ax0.annotate(
                f"k{k}/v{vid}\n(a{i})", (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=7.6, weight="bold", color="#1e3a8a", zorder=4,
            )
    ax0.set_xlim(min(xs_g) - 1.8, max(xs_g) + 2.2)
    ax0.set_ylim(min(ys_g) - 1.5, max(ys_g) + 1.4)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title(
        f"1. Weighted King's-grid gadget: 30 atoms\n"
        f"W_emb={qs['opt_emb_weight']}, p_exact={100*qs['fine_grid_P_emb_opt']:.2f}% (shots {100*dl['shot_emb_opt_rate']:.2f}%)",
        fontsize=11.3,
    )

    # Panel 2: Decoded 5v C_5 kernel on a regular pentagon
    ax1 = axes[1]
    k_pos = {
        k: (0.72 * float(np.cos(np.pi / 2 - 2 * np.pi * k / 5)), 0.72 * float(np.sin(np.pi / 2 - 2 * np.pi * k / 5)))
        for k in range(5)
    }
    for u, v in kern_json["edges"]:
        ax1.plot([k_pos[u][0], k_pos[v][0]], [k_pos[u][1], k_pos[v][1]], c="#9aaabd", lw=1.25, alpha=0.70, zorder=0)
    for k, (x, y) in k_pos.items():
        sel = k in kern_sel
        vid = kern_json["kernel_to_internal"][k]
        ax1.scatter(x, y, s=340, c="#2563eb" if sel else "#eef2f7",
                    edgecolors="#1e3a8a" if sel else "#64748b", lw=1.2, zorder=2)
        dy_off = 15 if y >= -0.1 else -24
        ax1.annotate(
            f"k{k} / v{vid}\nw{kern_json['weights'][k]} (a{centers[k]})",
            (x, y), xytext=(0, dy_off), textcoords="offset points", ha="center", fontsize=8.2, zorder=3,
        )
    ax1.set_xlim(-1.25, 1.25)
    ax1.set_ylim(-1.15, 1.15)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(
        f"2. Decoded $C_5$ kernel: 5 vertices (rank #1)\n"
        f"W={kern_json['opt_weight']}, p(decoded)={100*dl['shot_decoded_opt_rate']:.2f}% ({dl['shot_decoded_opt_count']:,}/4,096 shots)",
        fontsize=11.3,
    )

    # Panel 3 & 4: Double-lifted 18v ER non-UDG & Independent classical exact reference
    o_pos = compute_graph_layout(orig_json)
    for panel, ax in ((2, axes[2]), (3, axes[3])):
        for u, v in orig_json["edges"]:
            ax.plot([o_pos[u][0], o_pos[v][0]], [o_pos[u][1], o_pos[v][1]], c="#9aaabd", lw=0.85, alpha=0.45, zorder=0)
        for v, (x, y) in o_pos.items():
            sel = v in (lifted_sel if panel == 2 else classical_sel)
            if panel == 2:
                if sel:
                    col, ec = ("#2563eb", "#1e3a8a") if v in retained_direct else ("#f59e0b", "#92400e")
                    sz, lw = 230, 1.4
                else:
                    col = "#eef2f7"
                    ec = "#2563eb" if v in retained_direct else "#64748b"
                    sz = 110 if v in retained_direct else 80
                    lw = 1.6 if v in retained_direct else 0.85
            else:
                col = "#8b5cf6" if sel else "#eef2f7"
                ec = "#4c1d95" if sel else "#64748b"
                sz, lw = (230 if sel else 80), 0.9
            ax.scatter(x, y, s=sz, c=col, edgecolors=ec, linewidths=lw, zorder=2)
            label = f"v{v}\nw{orig_json['weights'][v]}" if (sel or v in retained_direct) else f"v{v}"
            ax.annotate(
                label, (x, y), xytext=(0, 8 if sel else 6), textcoords="offset points", ha="center",
                fontsize=7.3 if sel else 6.6,
                color="#1d4ed8" if (panel == 2 and not sel and v in retained_direct) else "#111827",
                zorder=3,
            )
        ax.set_xlim(-1.26, 1.26)
        ax.set_ylim(-1.24, 1.28)
        ax.set_aspect("equal")
        ax.axis("off")

    axes[2].set_title(
        f"3. Double-lifted 2-connected non-UDG: 18v (41e)\n"
        f"W={dl['best_lifted_solution']['weight']} = {kern_json['opt_weight']} + offset {offset} ({len(lifted_sel)} vertices selected)",
        fontsize=11.3,
    )
    axes[3].set_title(
        f"4. Independent classical exact reference\n"
        f"Original MWIS W={orig_json['opt_weight']} (unique, exact $2^{{18}}$ enum)",
        fontsize=11.3,
    )

    fig.suptitle(
        rf"Ancilla-Only GRAPE ({run_name}, T={qs['T_max_us']:.1f} $\mu$s): 30-atom King's-grid -> 5v $C_5$ (edge-preserving) -> 18v cyclic ER non-UDG",
        fontsize=15.0,
    )

    corresp = ";   ".join(f"a{centers[k]} -> k{k} -> v{kern_json['kernel_to_internal'][k]}" for k in sorted(kern_sel))
    fig.text(0.5, 0.17, f"Selected double-lift correspondence (0-based): {corresp}", ha="center", fontsize=10.3)
    fig.text(
        0.5, 0.125,
        "Blue: direct retained from C_5 kernel (v0, v4)   |   Orange: restored via nbr_dom / pendant_fold / simplicial_fold   |   Purple: exact opt",
        ha="center", fontsize=10.0,
    )
    fig.text(
        0.5, 0.08,
        f"Restored original vertices ({len(restored_other)}): {', '.join(f'v{v}' for v in restored_other)}   |   offset {offset} = {orig_json['opt_weight']} - {kern_json['opt_weight']}",
        ha="center", fontsize=9.8,
    )
    fig.text(
        0.5, 0.04,
        "Probabilities belong to the 30-atom King's-grid quantum evolution (4,096 raw shots, no repair). The 18-vertex non-UDG was not directly quantum-evolved.",
        ha="center", fontsize=9.8, color="#475569",
    )

    out_path = out_dir / "GADGET_KERNEL_LIFT.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def render_c5_rydberg_density(
    run_name: str,
    run_dir: Path,
    run_info: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    out_dir: Path,
) -> Path:
    qs = run_info["quantum_summary"]
    dl = run_info["shots_decoded_summary"]
    centers = qs["center_atoms_locked"]
    center_to_k = {a: k for k, a in enumerate(centers)}

    dens_rows = read_csv_rows(run_dir / "site_densities.csv")
    dens_map = {int(r["atom_idx"]): float(r["rydberg_density"]) for r in dens_rows}
    pts_raw = np.array([[float(r["pos_x_um"]), float(r["pos_y_um"])] for r in emb_rows])
    pts = pts_raw - pts_raw.min(axis=0) + np.array([5.0, 5.0])
    dens = np.array([dens_map[int(r["idx"])] for r in emb_rows])

    fig, ax = plt.subplots(1, 1, figsize=(8.2, 8.6), layout="constrained")
    fig.patch.set_facecolor("white")

    for i, nbrs in enumerate(g_emb.adj):
        for j in nbrs:
            if i < j:
                ax.plot(pts[[i, j], 0], pts[[i, j], 1], color="#c8cfda", lw=1.25, zorder=1)

    c_idx = [int(r["idx"]) for r in emb_rows if int(r["idx"]) in center_to_k]
    ax.scatter(
        pts[c_idx, 0], pts[c_idx, 1],
        s=620, facecolors="none", edgecolors="#1e3a8a", lw=2.0, zorder=2,
        label="Locked center atom (k0..k4)",
    )
    dots = ax.scatter(
        pts[:, 0], pts[:, 1],
        c=dens, vmin=0.0, vmax=1.0, cmap=DENSITY_CMAP,
        s=340, edgecolors="#263141", lw=0.85, zorder=3,
    )

    xmid = 0.5 * (pts[:, 0].min() + pts[:, 0].max())
    for i, ((x, y), p) in enumerate(zip(pts, dens)):
        ax.annotate(
            f"{i}", (x, y), xytext=(0, 0), textcoords="offset points",
            ha="center", va="center", weight="bold", fontsize=8.5,
            color="black" if p > 0.22 else "white", zorder=4,
        )
        ax.annotate(
            f"{p:.2f}", (x, y), xytext=(0, -13), textcoords="offset points",
            ha="center", va="top", color="#242f40", fontsize=7.5, zorder=4,
        )
        if i in center_to_k:
            k = center_to_k[i]
            vid = kern_json["kernel_to_internal"][k]
            if y >= pts[:, 1].max() - 1.5:
                dx, dy, ha = 0, 18, "center"
            else:
                dx = 18 if x > xmid else -18
                dy = 8
                ha = "left" if dx > 0 else "right"
            ax.annotate(
                f"k{k}(v{vid})", (x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=8.6, weight="bold", color="#1e3a8a", zorder=5,
            )

    pad = 6.0
    ax.set_xlim(pts[:, 0].min() - pad - 1.5, pts[:, 0].max() + pad + 3.0)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x (\u03bcm)")
    ax.set_ylabel("y (\u03bcm)")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True, markerscale=0.52)
    ax.set_title(
        f"C_5 Ancilla-GRAPE ({run_name}, T = {qs['T_max_us']:.1f} \u03bcs, D = {qs['D']:,})\n"
        f"a = {qs['a_um']:.2f} \u03bcm, Rb = {qs['Rb_um']:.2f} \u03bcm, P_emb,opt = {100*qs['fine_grid_P_emb_opt']:.2f}%, "
        f"P_orig,opt (shots) = {100*dl['shot_orig_exact_opt_rate']:.2f}%",
        fontsize=10.0,
    )
    cbar = fig.colorbar(dots, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label(r"Rydberg excitation probability $\langle n_i \rangle$ (fine-grid wavefunction)")
    fig.suptitle(
        rf"N30 $C_5$ Ancilla-GRAPE ({run_name}) • Site-resolved Rydberg density",
        fontsize=11.8, weight="bold",
    )

    out_path = out_dir / "N30_RYDBERG_DENSITY.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def write_c5_report(best_name: str, summary: dict, report_dir: Path, hashes: dict[str, str]) -> None:
    rows = summary["comparison_table"]
    xt = summary["cross_topology_transfer_from_K23"]
    lines = [
        f"# Second-Topology Showcase: `er18_cyclic_to_c5` (Best: `{best_name}`)",
        "",
        "Generated strictly following [RESULT_PRESENTATION_STANDARD.md](../../docs/notes/RESULT_PRESENTATION_STANDARD.md) and both red lines.",
        "",
        "## $C_5$ 30-Atom Weighted Gadget (`D = 1,192,038`, 5 Locked Centers `[0, 27, 18, 1, 7]`)",
        "",
        "| Run | Channels | $T_{\\max}$ ($\\mu$s) | Base $P_{\\text{emb,opt}}$ | Fine $P_{\\text{emb,opt}}$ | $\\langle W_{\\text{emb}}\\rangle$ / 347 | 4,096-Shot `W=35` | Decoded Legal | Defect |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | {r['n_channels']} | {r['T_max_us']:.1f} | {100*r['baseline_P_emb_opt']:.2f}% | "
            f"{100*r['fine_P_emb_opt']:.2f}% | {r['fine_mean_emb_w']:.2f} | {100*r['shot_orig_exact_opt_rate']:.2f}% | "
            f"{100*r['shot_decoded_legal_rate']:.2f}% | {100*r['copy_line_defect_rate']:.2f}% |"
        )
    lines.extend([
        "",
        "## Cross-Topology Zero-Shot Transfer ($K_{2,3}$ 2-ch $\\to C_5$)",
        "",
        f"- **T = 2.0 $\\mu$s**: `{100*xt['T2']['baseline_P_emb_opt']:.2f}%` $\\to$ **`{100*xt['T2']['transfer_P_emb_opt']:.2f}%`** (`{xt['T2']['gain_P_opt_ratio']:.2f}x`, `{xt['T2']['gain_P_opt_pp']:+.2f} pp`)",
        f"- **T = 4.0 $\\mu$s**: `{100*xt['T4']['baseline_P_emb_opt']:.2f}%` $\\to$ **`{100*xt['T4']['transfer_P_emb_opt']:.2f}%`** (`{xt['T4']['gain_P_opt_ratio']:.2f}x`, `{xt['T4']['gain_P_opt_pp']:+.2f} pp`)",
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fig8-only", action="store_true")
    ap.add_argument("--k23-data", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_ancilla_grape"))
    ap.add_argument("--c5-data", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v3_c5"))
    ap.add_argument("--ablation-csv", type=Path, default=REPO / "gadget-reduction" / "planA_v2_ablation_summary.csv")
    ap.add_argument("--transfer-json", type=Path, default=REPO / "gadget-reduction" / "planA_v2_multiweight_transfer.json")
    ap.add_argument("--c5-summary-json", type=Path, default=REPO / "gadget-reduction" / "planA_v3_c5_summary.json")
    ap.add_argument("--fig-dir", type=Path, default=REPO / "gadget-reduction" / "figures")
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "showcase-gadget-er20-c5-ancilla-grape")
    args = ap.parse_args()

    f8_png, f8_pdf = render_fig8_ablation_and_transfer(
        args.ablation_csv, args.transfer_json, args.k23_data, args.fig_dir
    )
    print(json.dumps({"fig8_png": str(f8_png), "fig8_pdf": str(f8_pdf), "sha256": sha256(f8_png)}, indent=2))
    if args.fig8_only:
        return

    c5_summary = json.loads(args.c5_summary_json.read_text(encoding="utf-8"))
    f9_png, f9_pdf = render_fig9_c5_topology(c5_summary, args.c5_data, args.k23_data, args.fig_dir)

    runs = c5_summary["runs"]
    best_name = max(runs.keys(), key=lambda k: runs[k]["quantum_summary"]["fine_grid_P_emb_opt"])
    best_dir = args.c5_data / best_name
    best_info = runs[best_name]
    orig_json = c5_summary["orig_graph"]
    kern_json = c5_summary["kernel_graph"]
    embed_info = c5_summary["embed_summary"]
    g_emb = bridge.read_metis(args.c5_data / "kernel_emb.metis")
    emb_rows = read_csv_rows(args.c5_data / "emb_coords.csv")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_res = render_c5_gadget_result(best_name, best_dir, best_info, orig_json, kern_json, embed_info, args.out_dir)
    p_lift = render_c5_kernel_lift(best_name, best_info, orig_json, kern_json, g_emb, emb_rows, args.out_dir)
    p_dens = render_c5_rydberg_density(best_name, best_dir, best_info, kern_json, g_emb, emb_rows, args.out_dir)

    hashes = {p.name: sha256(p) for p in (p_res, p_lift, p_dens, f9_png)}
    for p in (p_res, p_lift, p_dens, f9_png):
        dst = args.c5_data / p.name
        shutil.copy2(p, dst)
        assert sha256(dst) == hashes[p.name]

    (args.out_dir / "PRESENTATION_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    write_c5_report(best_name, c5_summary, args.out_dir, hashes)
    print(json.dumps({"c5_best_run": best_name, "fig9_png": str(f9_png), "hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
scripts/revision_v2_exact/plot_rydberg_density_gallery.py

Publication-grade reusable 2D King's-grid Rydberg spatial density figure generator
for the v2_exact strict-diagonal-blockade suite (K23 31-atom & C5 30-atom).

Reads:  results/revision_v2_exact/m10_rydberg_densities_v2_exact.json
Writes: 8 high-resolution PNG (300 dpi) + PDF figures into BOTH:
  - results/revision_v2_exact/figures_rydberg_density/
  - D:\Desktop\学习课件\论文撰写\figures_rydberg_density/
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_JSON = REPO_ROOT / "results" / "revision_v2_exact" / "m10_rydberg_densities_v2_exact.json"
OUT_REPO = REPO_ROOT / "results" / "revision_v2_exact" / "figures_rydberg_density"
OUT_PAPER = Path(r"D:\Desktop\学习课件\论文撰写\figures_rydberg_density")

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFD",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

# High-contrast perceptually uniform colormap for <n_i> in [0, 1]
CMAP_OCC = LinearSegmentedColormap.from_list(
    "rydberg_occ",
    ["#F4F6FA", "#C7DCF0", "#5B9BD5", "#1F5AA6", "#0D2B52"],
    N=256,
)
# Warm error colormap for |<n_i> - n_i^*| in [0, 1]
CMAP_ERR = LinearSegmentedColormap.from_list(
    "rydberg_err",
    ["#F4F8F4", "#FDE68A", "#F59E0B", "#DC2626", "#7F1D1D"],
    N=256,
)


def draw_king_panel(
    ax: plt.Axes,
    topo_data: dict,
    values: list[float] | np.ndarray,
    title: str,
    subtitle: str = "",
    cmap=CMAP_OCC,
    vmin: float = 0.0,
    vmax: float = 1.0,
    show_values: bool = True,
    show_target_ring: bool = False,
):
    coords = np.asarray(topo_data["coords"], dtype=float)
    edges = topo_data["edges"]
    centers = set(topo_data["center_atoms"])
    target = topo_data["target_bits"]
    vals = np.asarray(values, dtype=float)

    # Draw King's-grid edges
    for u, v in edges:
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        is_diag = (abs(x0 - x1) > 0.5) and (abs(y0 - y1) > 0.5)
        ax.plot(
            [x0, x1], [y0, y1],
            color="#CBD5E1" if is_diag else "#94A3B8",
            lw=0.9 if is_diag else 1.4,
            ls="--" if is_diag else "-",
            alpha=0.75 if is_diag else 0.9,
            zorder=1,
        )

    # Separate logical centers (squares) vs ancillas (circles)
    n = len(coords)
    anc_idx = [i for i in range(n) if i not in centers]
    cen_idx = [i for i in range(n) if i in centers]

    # Ancilla atoms
    ax.scatter(
        coords[anc_idx, 0], coords[anc_idx, 1],
        c=vals[anc_idx], cmap=cmap, vmin=vmin, vmax=vmax,
        s=250, marker="o", edgecolors="#334155", linewidths=1.1, zorder=3,
    )
    # Logical center atoms (larger square with gold/amber highlight border)
    ax.scatter(
        coords[cen_idx, 0], coords[cen_idx, 1],
        c=vals[cen_idx], cmap=cmap, vmin=vmin, vmax=vmax,
        s=310, marker="s", edgecolors="#D97706", linewidths=2.2, zorder=4,
    )

    # Optional subtle dashed ring on target |r>=1 atoms
    if show_target_ring:
        t1 = [i for i in range(n) if target[i] == 1]
        ax.scatter(
            coords[t1, 0], coords[t1, 1],
            facecolors="none", edgecolors="#10B981", linewidths=1.5,
            s=410, marker="o", linestyle=":", zorder=2,
        )

    # Per-atom numeric labels
    if show_values:
        for i in range(n):
            v = vals[i]
            txt_color = "white" if v >= 0.55 else "#0F172A"
            if v >= 0.995:
                lbl = "1"
            elif v < 0.005:
                lbl = "0"
            else:
                lbl = f"{v:.2f}"[1:]
            ax.text(
                coords[i, 0], coords[i, 1], lbl,
                ha="center", va="center", fontsize=6.2, fontweight="bold",
                color=txt_color, zorder=5,
            )

    xs, ys = coords[:, 0], coords[:, 1]
    pad = 0.85
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#E2E8F0")
        sp.set_linewidth(0.9)

    full_title = f"{title}\n{subtitle}" if subtitle else title
    ax.set_title(full_title, pad=6)


def add_legend_and_cbar(fig: plt.Figure, cmap, label: str, include_target_ring: bool = False):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.925, 0.16, 0.015, 0.68])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(label, fontsize=10, fontweight="bold")
    cbar.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])

    handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#5B9BD5",
               markeredgecolor="#D97706", markeredgewidth=2.0, markersize=9, label="Logical Center (locked)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#5B9BD5",
               markeredgecolor="#334155", markeredgewidth=1.1, markersize=8.5, label="Gadget Ancilla"),
        Line2D([0], [0], color="#94A3B8", lw=1.4, label="NN edge (a)"),
        Line2D([0], [0], color="#CBD5E1", lw=1.0, ls="--", label="Diag edge (√2 a)"),
    ]
    if include_target_ring:
        handles.append(
            Line2D([0], [0], marker="o", color="none", markerfacecolor="none",
                   markeredgecolor="#10B981", markeredgewidth=1.6, markersize=10, label="Exact MWIS |r⟩=1")
        )
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(0.47, 0.01))


def save_fig(fig: plt.Figure, name: str):
    OUT_REPO.mkdir(parents=True, exist_ok=True)
    OUT_PAPER.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p1 = OUT_REPO / f"{name}.{ext}"
        fig.savefig(p1, bbox_inches="tight")
        shutil.copy2(p1, OUT_PAPER / f"{name}.{ext}")
    plt.close(fig)
    print(f"  [SAVED] {name}.png/.pdf")


def main():
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    k23 = data["k23"]
    c5 = data["c5"]

    # -------------------------------------------------------------------------
    # Fig 1: K23 & C5 Core Comparison (Baseline vs Gadget-Role vs Exact MWIS)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    fig.subplots_adjust(left=0.03, right=0.90, top=0.90, bottom=0.10, wspace=0.12, hspace=0.25)
    for r, (td, name, gch) in enumerate([(k23, "K2,3 (31 atoms)", "9ch"), (c5, "C5 (30 atoms)", "10ch")]):
        pb = td["pulses"]["baseline_T2"]
        pg = td["pulses"]["gadget_role_T2"]
        draw_king_panel(axes[r, 0], td, pb["occ"], f"{name} — Linear Baseline",
                        f"P_opt = {100*pb['P_opt']:.2f}%  |  L1 err = {pb['mean_l1_err']:.3f}", show_target_ring=True)
        draw_king_panel(axes[r, 1], td, pg["occ"], f"{name} — Gadget Role ({gch})",
                        f"P_opt = {100*pg['P_opt']:.2f}%  |  L1 err = {pg['mean_l1_err']:.3f}", show_target_ring=True)
        draw_king_panel(axes[r, 2], td, td["target_bits"], f"{name} — Exact Target MWIS",
                        f"W_emb* = {td['opt_emb_w']}  (Ground Truth)", show_target_ring=False)
    fig.suptitle("v2_exact Spatial Rydberg Density ⟨n_i⟩: Baseline vs. Gadget-Role Shaping vs. Exact MWIS (T = 2.0 μs)",
                 fontsize=12.5, fontweight="bold", y=0.97)
    add_legend_and_cbar(fig, CMAP_OCC, "Rydberg Excitation Density ⟨n_i⟩", include_target_ring=True)
    save_fig(fig, "fig01_k23_c5_baseline_vs_gadget_vs_target")

    # -------------------------------------------------------------------------
    # Fig 2: K23 Full Channel-Compression Ladder (6 panels)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.4))
    fig.subplots_adjust(left=0.03, right=0.90, top=0.90, bottom=0.10, wspace=0.12, hspace=0.26)
    k23_ladder = [
        ("baseline_T2", "Baseline (Linear, 0 aux ch)"),
        ("grouped_T2", "Grouped (2 aux ch)"),
        ("parity_role_T2", "Parity Role (6 aux ch)"),
        ("gadget_role_T2", "Gadget Role (9 aux ch)"),
        ("per_ancilla_T2", "Per-Ancilla (26 aux ch)"),
        ("TARGET", "Exact MWIS Ground State"),
    ]
    for ax, (key, ttl) in zip(axes.flat, k23_ladder):
        if key == "TARGET":
            draw_king_panel(ax, k23, k23["target_bits"], ttl, f"W_emb* = {k23['opt_emb_w']}")
        else:
            p = k23["pulses"][key]
            draw_king_panel(ax, k23, p["occ"], ttl,
                            f"Closed P_opt = {100*p['P_opt']:.2f}%  |  L1 = {p['mean_l1_err']:.3f}")
    fig.suptitle("K2,3 (31 Atoms): Spatial Rydberg Density Across the Control-Channel Hierarchy (T = 2.0 μs)",
                 fontsize=12.5, fontweight="bold", y=0.97)
    add_legend_and_cbar(fig, CMAP_OCC, "Rydberg Excitation Density ⟨n_i⟩")
    save_fig(fig, "fig02_k23_channel_ladder_density")

    # -------------------------------------------------------------------------
    # Fig 3: C5 Full Channel-Compression Ladder (6 panels)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.4))
    fig.subplots_adjust(left=0.03, right=0.90, top=0.90, bottom=0.10, wspace=0.12, hspace=0.26)
    c5_ladder = [
        ("baseline_T2", "Baseline (Linear, 0 aux ch)"),
        ("global_d_T2", "Global Δ(t) (1 ch)"),
        ("parity_role_T2", "Parity Role (6 aux ch)"),
        ("gadget_role_T2", "Gadget Role (10 aux ch)"),
        ("per_ancilla_T2", "Per-Ancilla (25 aux ch)"),
        ("TARGET", "Exact MWIS Ground State"),
    ]
    for ax, (key, ttl) in zip(axes.flat, c5_ladder):
        if key == "TARGET":
            draw_king_panel(ax, c5, c5["target_bits"], ttl, f"W_emb* = {c5['opt_emb_w']}")
        else:
            p = c5["pulses"][key]
            draw_king_panel(ax, c5, p["occ"], ttl,
                            f"Closed P_opt = {100*p['P_opt']:.2f}%  |  L1 = {p['mean_l1_err']:.3f}")
    fig.suptitle("C5 (30 Atoms, with Turn Primitives): Spatial Rydberg Density Across Control Channels (T = 2.0 μs)",
                 fontsize=12.5, fontweight="bold", y=0.97)
    add_legend_and_cbar(fig, CMAP_OCC, "Rydberg Excitation Density ⟨n_i⟩")
    save_fig(fig, "fig03_c5_channel_ladder_density")

    # -------------------------------------------------------------------------
    # Fig 4 & Fig 5: Early-Freezing Time-Evolution Snapshots (K23 & C5)
    # -------------------------------------------------------------------------
    snap_keys = ["0.50", "0.90", "1.20", "1.60", "2.00"]
    for td, fname, tlabel, gch in [
        (k23, "fig04_k23_early_freezing_snapshots", "K2,3 (31 Atoms)", "9ch"),
        (c5,  "fig05_c5_early_freezing_snapshots",  "C5 (30 Atoms)",   "10ch"),
    ]:
        fig, axes = plt.subplots(2, 5, figsize=(18.5, 7.6))
        fig.subplots_adjust(left=0.04, right=0.91, top=0.89, bottom=0.11, wspace=0.08, hspace=0.22)
        for row, (pkey, rlabel) in enumerate([("baseline_T2", "Baseline (Linear)"), ("gadget_role_T2", f"Gadget Role ({gch})")]):
            snaps = td["pulses"][pkey]["snapshots"]
            for col, sk in enumerate(snap_keys):
                s = snaps[sk]
                draw_king_panel(
                    axes[row, col], td, s["occ"],
                    f"t = {sk} μs",
                    f"P_opt = {100*s['P_opt']:.2f}%",
                    show_values=True,
                )
            axes[row, 0].set_ylabel(rlabel, fontsize=11, fontweight="bold", labelpad=8)
        fig.suptitle(f"{tlabel}: Time-Resolved Spatial Rydberg Density — Copy-Chain Early Freezing vs. Controlled Passage",
                     fontsize=13, fontweight="bold", y=0.96)
        add_legend_and_cbar(fig, CMAP_OCC, "Rydberg Excitation Density ⟨n_i(t)⟩")
        save_fig(fig, fname)

    # -------------------------------------------------------------------------
    # Fig 6: K23 Counterfactual Ablation + Pure Shot-Based Hardware Closed-Loop
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.4))
    fig.subplots_adjust(left=0.03, right=0.90, top=0.90, bottom=0.10, wspace=0.12, hspace=0.26)
    k23_cf_shot = [
        ("baseline_T2", "Baseline (No Modulation)"),
        ("ablate_075_135", "Ablate Critical [0.75, 1.35] μs"),
        ("only_060_150", "Keep Only [0.60, 1.50] μs"),
        ("m5_crab36_shot", "Shot-Based CRAB (36p, m5)"),
        ("m5c_winknot36_shot", "Shot-Based WinKnot (36p, m5c)"),
        ("gadget_role_T2", "Offline Exact GRAPE (9ch, 360p)"),
    ]
    for ax, (key, ttl) in zip(axes.flat, k23_cf_shot):
        p = k23["pulses"][key]
        draw_king_panel(ax, k23, p["occ"], ttl,
                        f"Closed P_opt = {100*p['P_opt']:.2f}%  |  L1 = {p['mean_l1_err']:.3f}", show_target_ring=True)
    fig.suptitle("K2,3 (31 Atoms): Causal Window Ablation (m6) & Pure Shot-Based Closed-Loop Recovery (m5 / m5c)",
                 fontsize=12.5, fontweight="bold", y=0.97)
    add_legend_and_cbar(fig, CMAP_OCC, "Rydberg Excitation Density ⟨n_i⟩", include_target_ring=True)
    save_fig(fig, "fig06_k23_counterfactual_and_shot_closedloop")

    # -------------------------------------------------------------------------
    # Fig 7: C5 Counterfactual Ablation + Pure Shot-Based Hardware Closed-Loop
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 5, figsize=(18.5, 4.4))
    fig.subplots_adjust(left=0.03, right=0.91, top=0.82, bottom=0.16, wspace=0.09)
    c5_cf_shot = [
        ("baseline_T2", "Baseline"),
        ("ablate_075_135", "Ablate [0.75,1.35] μs"),
        ("only_060_150", "Only [0.60,1.50] μs"),
        ("m5b_crab60_shot", "Shot CRAB 60p (m5b)"),
        ("gadget_role_T2", "Offline GRAPE 10ch"),
    ]
    for ax, (key, ttl) in zip(axes.flat, c5_cf_shot):
        p = c5["pulses"][key]
        draw_king_panel(ax, c5, p["occ"], ttl,
                        f"P_opt = {100*p['P_opt']:.2f}% | L1={p['mean_l1_err']:.3f}", show_target_ring=True)
    fig.suptitle("C5 (30 Atoms): Causal Window Ablation (m6) & Pure Shot-Based Closed-Loop (m5b)",
                 fontsize=12.5, fontweight="bold", y=0.96)
    add_legend_and_cbar(fig, CMAP_OCC, "Rydberg Excitation Density ⟨n_i⟩", include_target_ring=True)
    save_fig(fig, "fig07_c5_counterfactual_and_shot_closedloop")

    # -------------------------------------------------------------------------
    # Fig 8: Spatial Error Maps |<n_i> - n_i^*| (Baseline vs Shot-Based vs Gadget-Role)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2))
    fig.subplots_adjust(left=0.03, right=0.90, top=0.90, bottom=0.10, wspace=0.12, hspace=0.25)
    err_specs = [
        (k23, "K2,3", [("baseline_T2", "Baseline Error"), ("m5c_winknot36_shot", "Shot WinKnot 36p Error"), ("gadget_role_T2", "Gadget Role 9ch Error")]),
        (c5,  "C5",   [("baseline_T2", "Baseline Error"), ("m5b_crab60_shot", "Shot CRAB 60p Error"), ("gadget_role_T2", "Gadget Role 10ch Error")]),
    ]
    for r, (td, nm, cols) in enumerate(err_specs):
        tgt = np.asarray(td["target_bits"], dtype=float)
        for c, (pkey, cttl) in enumerate(cols):
            p = td["pulses"][pkey]
            err = np.abs(np.asarray(p["occ"], dtype=float) - tgt)
            draw_king_panel(axes[r, c], td, err, f"{nm} — {cttl}",
                            f"Mean |Δn| = {err.mean():.3f}  |  Max |Δn| = {err.max():.3f}",
                            cmap=CMAP_ERR, vmin=0.0, vmax=1.0)
    fig.suptitle("Per-Atom Spatial Excitation Error |⟨n_i⟩ − n_i*| (Darker = Stronger Defect / Domain-Wall Trap)",
                 fontsize=12.5, fontweight="bold", y=0.97)
    add_legend_and_cbar(fig, CMAP_ERR, "Absolute Density Error |⟨n_i⟩ − n_i*|")
    save_fig(fig, "fig08_k23_c5_spatial_error_maps")

    print(f"\nAll 8 figures saved to:\n  - {OUT_REPO}\n  - {OUT_PAPER}")


if __name__ == "__main__":
    main()

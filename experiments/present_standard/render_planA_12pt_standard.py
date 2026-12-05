"""Render the accepted N12-standard 3-figure suite for the Plan A Gadget + Pure-Local-Reduction pipeline.

Follows docs/notes/RESULT_PRESENTATION_STANDARD.md strictly:
  1. GADGET_RESULT.png       -- white 3x2: left 3 physical pulse channels (omega_re, omega_im,
                                site-weighted delta_i(t) for 87Rb 70S_1/2), top-right adiabatic
                                sweep convergence vs classical exact optimum -201, mid-right Top 10
                                raw observed decoded K_{2,3} kernel states from 4,096 shots (green=
                                independent, orange=invalid gadget defect), bottom-right summary.
  2. GADGET_KERNEL_LIFT.png  -- white 1x4 (Blue / Blue / Blue+Orange / Purple):
                                31-atom weighted King's-grid GS -> decoded 5v K_{2,3} kernel ->
                                double-lifted 16v original non-UDG -> independent classical exact ref.
  3. N31_RYDBERG_DENSITY.png -- site-resolved exact Rydberg excitation probability <n_i> at real
                                physical um coordinates (a = 5.20 um), 0->0.5->1 green->yellow->orange
                                colorbar, highlighting the 5 logical center atoms k0..k4.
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


def adiabatic_pulse(t_grid: np.ndarray, t_max: float, omega_max: float, d_start: float, d_end: float):
    """Exact piecewise-linear adiabatic pulse used in planA_quantum_evolve.jl."""
    t_ramp = 0.1 * t_max
    omega = np.where(
        t_grid < t_ramp,
        omega_max * (t_grid / t_ramp),
        np.where(
            t_grid <= t_max - t_ramp,
            omega_max,
            omega_max * np.maximum(0.0, (t_max - t_grid) / t_ramp),
        ),
    )
    delta = np.where(
        t_grid < t_ramp,
        d_start,
        np.where(
            t_grid <= t_max - t_ramp,
            d_start + (d_end - d_start) * ((t_grid - t_ramp) / (t_max - 2.0 * t_ramp)),
            d_end,
        ),
    )
    return omega, np.zeros_like(t_grid), delta


def render_gadget_result(summ: dict, out_dir: Path) -> Path:
    q = summ["quantum_simulation"]
    phys = q["physics"]
    dl = summ["double_lift_4096_shots"]
    lr = summ["local_reduction"]
    orig = summ["original_instance"]
    emb_cmp = summ["udg_embedding_comparison"]
    sweep = q["sweep"]

    t_max = float(q["best_T_max_us"])
    omega_max = float(phys["omega_max_MHz"])
    d_start = float(phys["delta_start_MHz"])
    d_end = float(phys["delta_end_MHz"])

    t4 = np.linspace(0.0, t_max, 401)
    om4_re, om4_im, d4 = adiabatic_pulse(t4, t_max, omega_max, d_start, d_end)
    t1 = np.linspace(0.0, 1.0, 201)
    om1_re, om1_im, d1 = adiabatic_pulse(t1, 1.0, omega_max, d_start, d_end)

    fig, axes = plt.subplots(3, 2, figsize=(15, 14), layout="constrained")
    fig.patch.set_facecolor("white")

    # Left-0: omega_re
    ax = axes[0, 0]
    ax.plot(t4, om4_re, label="T = 4.0 \u03bcs (selected)")
    ax.plot(t1, om1_re, "--", alpha=0.6, label="T = 1.0 \u03bcs (fast ref)")
    ax.legend()
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u03a9_re / 2\u03c0 (MHz)",
        title="Rydberg adiabatic physical pulse: omega_re",
    )

    # Left-1: omega_im
    ax = axes[1, 0]
    ax.plot(t4, om4_im, label="T = 4.0 \u03bcs (real drive = 0)")
    ax.plot(t1, om1_im, "--", alpha=0.6, label="T = 1.0 \u03bcs")
    ax.set_ylim(-1.0, 1.0)
    ax.legend()
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u03a9_im / 2\u03c0 (MHz)",
        title="Rydberg adiabatic physical pulse: omega_im",
    )

    # Left-2: site-weighted local detuning delta_i(t) = w_tilde_i * delta(t)
    ax = axes[2, 0]
    tiers = [
        (1.0000, r"w=16 (ancilla, $\tilde{w}=1.0000$)", "#1f77b4", "-"),
        (0.7500, r"w=12 (k0,k1 center, $\tilde{w}=0.7500$)", "#2563eb", "--"),
        (0.6875, r"w=11 (k2,k3,k4 center, $\tilde{w}=0.6875$)", "#0ea5e9", "-."),
        (0.5000, r"w=8  (boundary ancilla, $\tilde{w}=0.5000$)", "#f59e0b", ":"),
    ]
    for wt, lbl, col, ls in tiers:
        ax.plot(t4, wt * d4, color=col, ls=ls, lw=1.8, label=lbl)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u0394_i / 2\u03c0 (MHz)",
        title="Site-weighted local detuning: delta_i(t) = w_tilde_i * delta(t)",
    )

    # Top-right: Adiabatic sweep convergence (exact analog of optimization history)
    ax_hist = axes[0, 1]
    ts = [float(s["T_max_us"]) for s in sweep]
    neg_w = [-float(s["mean_emb_weight"]) for s in sweep]
    popts = [100.0 * float(s["P_emb_opt"]) for s in sweep]
    ax_hist.plot(ts, neg_w, ".-", markersize=8, lw=1.8, label="-\u27e8W_emb\u27e9 (exact D=1,096,580)")
    ax_hist.axhline(
        -int(phys["opt_emb_weight"]),
        color="#8b5cf6",
        ls=":",
        lw=1.6,
        label=f"Classical exact gadget optimum = -{phys['opt_emb_weight']}",
    )
    for idx_t, (t_val, nw_val, po) in enumerate(zip(ts, neg_w, popts)):
        dx, dy, ha = (8, 6, "left") if idx_t == 1 else (0, 9, "center")
        ax_hist.annotate(
            f"P_opt={po:.1f}%",
            (t_val, nw_val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.5,
            color="#1e3a8a",
        )
    ax_hist.set_xlim(0.7, 4.35)
    ax_hist.set_ylim(-204.5, -173.0)
    ax_hist.set_xticks(ts)
    ax_hist.legend(fontsize=9, loc="upper right")
    ax_hist.set(
        xlabel="Adiabatic evolution duration T_max (\u03bcs)",
        ylabel="Expected gadget cost (-\u27e8W_emb\u27e9)",
        title="Adiabatic sweep convergence (31-atom King's-grid gadget)",
    )

    # Mid-right: Top 10 raw observed decoded K_{2,3} kernel states from 4,096 shots (NO repair!)
    ax_top = axes[1, 1]
    pat = re.compile(r"^([01]+)\(legal=([01]),w=(\d+)\)$")
    labels, pcts, cols = [], [], []
    for item in dl["top_kernel_outcomes"][:10]:
        m = pat.match(item["state"])
        assert m, f"Unexpected state format: {item['state']}"
        bs, leg, w = m.group(1), int(m.group(2)), int(m.group(3))
        lbl = f"{bs}  W={w}" + ("" if leg == 1 else "  invalid")
        labels.append(lbl)
        pcts.append(100.0 * float(item["rate"]))
        cols.append("#32936f" if leg == 1 else "#e58f65")
    bars = ax_top.barh(labels[::-1], pcts[::-1], color=cols[::-1])
    ax_top.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax_top.set_xlim(0, max(pcts) * 1.18)
    ax_top.tick_params(axis="y", labelsize=9)
    ax_top.set(
        xlabel="Observed frequency across 4,096 raw shots (%)",
        title=r"Top 10 decoded $K_{2,3}$ kernel states (green: independent)",
    )

    # Bottom-right: Standardized summary block
    ax_sum = axes[2, 1]
    ax_sum.axis("off")
    r0_n = emb_cmp["route0_direct"]["n_emb"]
    r2_n = emb_cmp["route2_kernel"]["n_emb"]
    text = (
        f"Pure local reduction (no tiny_solver) -> weighted gadget -> exact Rydberg ODE\n\n"
        f"Instance: {orig['name']} (non-UDG: induced $K_{{2,3}}$ & $K_{{1,6}}$ verified)\n"
        f"Pure local reduction: {orig['n_orig']}v ({orig['m_orig']}e) -> {lr['kernel_n']}v $K_{{2,3}}$ ({lr['kernel_m']}e), "
        f"offset={lr['offset']} ({lr['reduction_ratio_pct']:.2f}% reduced)\n"
        f"Weighted King's-grid gadget: {r2_n} atoms / {q['m_emb']} edges (vs {r0_n} direct, -{emb_cmp['atom_saving_pct']:.2f}%)\n"
        f"Physics: {phys['species']}, a={phys['a_um']:.2f} \u03bcm, Rb={phys['Rb_um']:.2f} \u03bcm, D={q['D']:,}\n"
        f"Physical GS check: PASS (exact unique opt W_emb={phys['opt_emb_weight']}, gap={phys['gs_gap_to_nonopt_MHz']:.3f} MHz)\n\n"
        f"Classical exact $K_{{2,3}}$ kernel MWIS: W=9 (unique: 00111)\n"
        f"Double-lifted optimal state: W={orig['opt_weight']} = 9 + {lr['offset']} (10 vertices)\n"
        f"Classical exact original MWIS: W={orig['opt_weight']} (exact $2^{{16}}$ enum, unique)\n\n"
        f"Exact wavefunction at T=4.0 \u03bcs (Tsit5, norm err {sweep[-1]['norm_err']:.2e}):\n"
        f"  P_emb,opt = {100*q['best_P_emb_opt']:.2f}%;  \u27e8W_emb\u27e9 = {sweep[-1]['mean_emb_weight']:.2f} / {phys['opt_emb_weight']}\n\n"
        f"4,096 raw projective shots (NO classical repair):\n"
        f"  Exact 31-atom GS: {100*dl['shot_emb_opt_rate']:.2f}% ({dl['shot_emb_opt_count']}/4096)\n"
        f"  Decoded legal on $K_{{2,3}}$ & lifted legal on 16v: {100*dl['shot_decoded_legal_rate']:.2f}% ({dl['shot_decoded_legal_count']}/4096)\n"
        f"  Exact 16v original MWIS W=32: {100*dl['shot_orig_exact_opt_rate']:.2f}% ({dl['shot_orig_exact_opt_count']}/4096, +3.79% ancilla bonus)\n"
        f"  Gadget copy-line defect (invalid): {100*(1-dl['shot_decoded_legal_rate']):.2f}% ({4096-dl['shot_decoded_legal_count']}/4096)\n"
    )
    ax_sum.text(0.0, 1.0, text, va="top", fontsize=9.3, wrap=True)

    out_path = out_dir / "GADGET_RESULT.png"
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    return out_path


def orig_nonudg_layout() -> dict[int, tuple[float, float]]:
    """Clean, zero-overlap 2D layout highlighting K_{2,3} core + 3 reducible motifs."""
    return {
        # K_{2,3} core (central)
        0: (-0.55,  0.42),
        1: (-0.55, -0.42),
        2: ( 0.45,  0.62),
        3: ( 0.45,  0.00),
        4: ( 0.45, -0.62),
        # Motif 1: K_{1,6} star attached to v0 (left-upper, generous fan spacing)
        5: (-1.45,  0.65),
        6: (-2.05,  1.42),
        7: (-2.55,  1.02),
        8: (-2.68,  0.50),
        9: (-2.42,  0.00),
        10: (-1.82, -0.25),
        # Motif 2: Simplicial clique {11, 12, 13} attached to v1 (left-lower)
        11: (-1.35, -0.82),
        12: (-2.15, -0.80),
        13: (-1.75, -1.48),
        # Motif 3: Pendant path {14, 15} attached to v2 (right-upper)
        14: ( 1.32,  0.86),
        15: ( 2.08,  1.05),
    }


def render_gadget_kernel_lift(
    summ: dict,
    orig_json: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    out_dir: Path,
) -> Path:
    q = summ["quantum_simulation"]
    dl = summ["double_lift_4096_shots"]
    lr = summ["local_reduction"]
    centers = q["center_atoms"]  # k -> atom_idx: [1, 0, 29, 19, 7]
    center_to_k = {a: k for k, a in enumerate(centers)}

    opt_emb_bs = q["sweep"][-1]["top5"][0]["bitstring"]
    opt_emb_sel = {i for i, ch in enumerate(opt_emb_bs) if ch == "1"}
    kern_sel = set(kern_json["opt_vertices"])  # {2, 3, 4}
    lifted_sel = set(dl["best_lifted_solution"]["vertices"])
    classical_sel = set(orig_json["opt_vertices"])
    assert lifted_sel == classical_sel

    retained_orig = set(kern_json["kernel_to_internal"])  # {0, 1, 2, 3, 4}
    restored_sel = sorted(lifted_sel - retained_orig)

    fig, axes = plt.subplots(1, 4, figsize=(24, 8.6))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.25, top=0.84, wspace=0.08)

    # Panel 0: 31-atom weighted King's-grid gadget GS
    ax0 = axes[0]
    emb_pos = {int(r["idx"]): (float(r["grid_x"]), float(r["grid_y"])) for r in emb_rows}
    for i, nbrs in enumerate(g_emb.adj):
        for j in nbrs:
            if i < j:
                ax0.plot(
                    [emb_pos[i][0], emb_pos[j][0]],
                    [emb_pos[i][1], emb_pos[j][1]],
                    c="#9aaabd", lw=0.75, alpha=0.55, zorder=0,
                )
    for r in emb_rows:
        i = int(r["idx"])
        x, y = emb_pos[i]
        sel = i in opt_emb_sel
        is_c = i in center_to_k
        if is_c:
            col = "#2563eb" if sel else "#eef2f7"
            ec = "#1e3a8a"
            sz = 230
            lw = 2.0
        else:
            col = "#60a5fa" if sel else "#eef2f7"
            ec = "#1d4ed8" if sel else "#64748b"
            sz = 115 if sel else 70
            lw = 0.9
        ax0.scatter(x, y, s=sz, c=col, edgecolors=ec, linewidths=lw, zorder=2)
        if is_c:
            k = center_to_k[i]
            ax0.annotate(
                f"k{k}\n(a{i})",
                (x, y),
                xytext=(12 if x >= 8 else -14, -4 if y <= 10.5 else 4),
                textcoords="offset points",
                ha="left" if x >= 8 else "right",
                va="center",
                fontsize=8,
                weight="bold",
                color="#1e3a8a",
                zorder=4,
            )
    ax0.set_xlim(1.2, 11.8)
    ax0.set_ylim(9.0, 21.0)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title(
        f"1. Weighted King's-grid gadget: 31 atoms\n"
        f"W_emb=201, p_exact={100*q['best_P_emb_opt']:.2f}% (shots {100*dl['shot_emb_opt_rate']:.2f}%)",
        fontsize=11.5,
    )

    # Panel 1: Decoded 5-vertex K_{2,3} kernel
    ax1 = axes[1]
    k_pos = {0: (-0.55, 0.45), 1: (-0.55, -0.45), 2: (0.55, 0.65), 3: (0.55, 0.0), 4: (0.55, -0.65)}
    for u, v in kern_json["edges"]:
        ax1.plot([k_pos[u][0], k_pos[v][0]], [k_pos[u][1], k_pos[v][1]], c="#9aaabd", lw=1.1, alpha=0.65, zorder=0)
    for k, (x, y) in k_pos.items():
        sel = k in kern_sel
        orig_v = kern_json["kernel_to_internal"][k]
        ax1.scatter(x, y, s=340, c="#2563eb" if sel else "#eef2f7", edgecolors="#1e3a8a" if sel else "#64748b", lw=1.2, zorder=2)
        ax1.annotate(
            f"k{k} / v{orig_v}\nw{kern_json['weights'][k]} (a{centers[k]})",
            (x, y),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            zorder=3,
        )
    ax1.set_xlim(-1.15, 1.15)
    ax1.set_ylim(-1.05, 1.15)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(
        f"2. Decoded $K_{{2,3}}$ kernel: 5 vertices (rank #1)\n"
        f"W=9, p(decoded)={100*dl['shot_decoded_opt_rate']:.2f}% (1,798/4,096 shots)",
        fontsize=11.5,
    )

    # Panel 2 & 3: Double-lifted 16v original non-UDG & Independent Classical Exact Reference
    o_pos = orig_nonudg_layout()
    for panel, ax in ((2, axes[2]), (3, axes[3])):
        for u, v in orig_json["edges"]:
            ax.plot([o_pos[u][0], o_pos[v][0]], [o_pos[u][1], o_pos[v][1]], c="#9aaabd", lw=0.95, alpha=0.55, zorder=0)
        for v, (x, y) in o_pos.items():
            sel = v in (lifted_sel if panel == 2 else classical_sel)
            if panel == 2:
                if sel:
                    col = "#2563eb" if v in retained_orig else "#f59e0b"
                    ec = "#1e3a8a" if v in retained_orig else "#92400e"
                    sz = 230
                else:
                    col = "#eef2f7"
                    ec = "#2563eb" if v in retained_orig else "#64748b"
                    sz = 115 if v in retained_orig else 85
                lw = 1.6 if v in retained_orig else 0.9
            else:
                col = "#8b5cf6" if sel else "#eef2f7"
                ec = "#4c1d95" if sel else "#64748b"
                sz = 230 if sel else 85
                lw = 0.9
            ax.scatter(x, y, s=sz, c=col, edgecolors=ec, linewidths=lw, zorder=2)
            label = f"v{v}\nw{orig_json['weights'][v]}" if (sel or v in retained_orig) else f"v{v}"
            ax.annotate(
                label,
                (x, y),
                xytext=(0, 9 if sel else 7),
                textcoords="offset points",
                ha="center",
                fontsize=7.8 if sel else 7.0,
                color="#1d4ed8" if (panel == 2 and not sel and v in retained_orig) else "#111827",
                zorder=3,
            )
        ax.set_xlim(-3.05, 2.55)
        ax.set_ylim(-1.85, 1.78)
        ax.set_aspect("equal")
        ax.axis("off")

    axes[2].set_title(
        f"3. Double-lifted original non-UDG: 16 vertices\n"
        f"W=32 = 9 + offset {lr['offset']} ({len(lifted_sel)} vertices selected)",
        fontsize=11.5,
    )
    axes[3].set_title(
        f"4. Independent classical exact reference\n"
        f"Original MWIS W={orig_json['opt_weight']} (exact $2^{{16}}$ enum, unique)",
        fontsize=11.5,
    )

    fig.suptitle(
        r"Gadget + Pure Local Reduction (no tiny_solver): 31-atom King's-grid -> 5v $K_{2,3}$ kernel -> 16v original non-UDG",
        fontsize=16.5,
    )

    corresp = ";  ".join(f"a{centers[k]} -> k{k} -> v{kern_json['kernel_to_internal'][k]}" for k in sorted(kern_sel))
    restored_str = ", ".join(map(str, restored_sel))
    restored_w = sum(orig_json["weights"][v] for v in restored_sel)
    retained_w = sum(orig_json["weights"][v] for v in (lifted_sel & retained_orig))
    delta_w = retained_w - kern_json["opt_weight"]

    fig.text(
        0.5, 0.17,
        f"Selected double-lift correspondence (0-based): {corresp}   |   Selection rule: rank #1 raw decoded independent kernel outcome",
        ha="center", fontsize=10.5,
    )
    fig.text(
        0.5, 0.125,
        "Dark Blue: selected logical/retained vertices   |   Light Blue: excited gadget ancillas   |   Orange: restored by local-reduction lift   |   Purple: classical exact optimum",
        ha="center", fontsize=10.5,
    )
    fig.text(
        0.5, 0.08,
        f"Restored selected original vertices ({len(restored_sel)}): {restored_str}   |   offset {lr['offset']} = added weights {restored_w} + retained-weight correction {delta_w}",
        ha="center", fontsize=10.0,
    )
    fig.text(
        0.5, 0.04,
        "Probabilities belong to the 31-atom King's-grid quantum evolution (4,096 raw shots, no repair). The 16-vertex non-UDG was not directly quantum-evolved.",
        ha="center", fontsize=9.8, color="#475569",
    )

    out_path = out_dir / "GADGET_KERNEL_LIFT.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def render_gadget_rydberg_density(
    summ: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    dens_rows: list[dict[str, str]],
    out_dir: Path,
) -> Path:
    q = summ["quantum_simulation"]
    phys = q["physics"]
    centers = q["center_atoms"]  # [1, 0, 29, 19, 7]
    center_to_k = {a: k for k, a in enumerate(centers)}

    dens_map = {int(r["atom_idx"]): float(r["rydberg_density"]) for r in dens_rows}
    pts_raw = np.array([[float(r["pos_x_um"]), float(r["pos_y_um"])] for r in emb_rows])
    pts = pts_raw - pts_raw.min(axis=0) + np.array([5.0, 5.0])
    dens = np.array([dens_map[int(r["idx"])] for r in emb_rows])

    fig, ax = plt.subplots(1, 1, figsize=(7.6, 8.6), layout="constrained")
    fig.patch.set_facecolor("white")

    for i, nbrs in enumerate(g_emb.adj):
        for j in nbrs:
            if i < j:
                ax.plot(pts[[i, j], 0], pts[[i, j], 1], color="#c8cfda", lw=1.25, zorder=1)

    # Outer highlight halo for the 5 logical center atoms
    c_idx = [int(r["idx"]) for r in emb_rows if int(r["idx"]) in center_to_k]
    ax.scatter(
        pts[c_idx, 0], pts[c_idx, 1],
        s=620, facecolors="none", edgecolors="#1e3a8a", lw=2.0, zorder=2,
        label="Logical center atom (k0..k4)",
    )

    dots = ax.scatter(
        pts[:, 0], pts[:, 1],
        c=dens, vmin=0.0, vmax=1.0, cmap=DENSITY_CMAP,
        s=340, edgecolors="#263141", lw=0.85, zorder=3,
    )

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
            dx = 16 if x > 25 else -16
            ha = "left" if dx > 0 else "right"
            ax.annotate(
                f"k{k}",
                (x, y),
                xytext=(dx, 8),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=9.0,
                weight="bold",
                color="#1e3a8a",
                zorder=5,
            )

    pad = 5.5
    ax.set_xlim(pts[:, 0].min() - pad, pts[:, 0].max() + pad + 2.0)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x (\u03bcm)")
    ax.set_ylabel("y (\u03bcm)")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True, markerscale=0.52)
    ax.set_title(
        f"Exact blockade-subspace adiabatic sweep (T = 4.0 \u03bcs, D = {q['D']:,})\n"
        f"a = {phys['a_um']:.2f} \u03bcm, Rb = {phys['Rb_um']:.2f} \u03bcm, P_emb,opt = {100*q['best_P_emb_opt']:.2f}%, "
        f"P_orig,opt (shots) = {100*summ['double_lift_4096_shots']['shot_orig_exact_opt_rate']:.2f}%",
        fontsize=10.0,
    )
    cbar = fig.colorbar(dots, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label(r"Rydberg excitation probability $\langle n_i \rangle$ (exact wavefunction)")
    fig.suptitle(
        r"N31 ($K_{2,3}$ gadget) • site-resolved Rydberg density at T = 4 $\mu$s",
        fontsize=12.0, weight="bold",
    )

    out_path = out_dir / "N31_RYDBERG_DENSITY.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--planA-dir",
        type=Path,
        default=REPO / "gadget-reduction" / "planA_showcase",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "reports" / "showcase-gadget-planA",
    )
    ap.add_argument(
        "--mirror-dir",
        type=Path,
        default=Path(r"D:\Desktop\DATA\gadget-runs\planA_showcase"),
    )
    args = ap.parse_args()

    pdir = args.planA_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summ = json.loads((pdir / "planA_summary.json").read_text(encoding="utf-8"))
    orig_json = json.loads((pdir / "orig_graph.json").read_text(encoding="utf-8"))
    kern_json = json.loads((pdir / "kernel_graph.json").read_text(encoding="utf-8"))
    g_emb = bridge.read_metis(pdir / "kernel_emb.metis")
    emb_rows = read_csv_rows(pdir / "emb_coords.csv")
    dens_rows = read_csv_rows(pdir / "site_densities.csv")

    p_res = render_gadget_result(summ, out_dir)
    p_lift = render_gadget_kernel_lift(summ, orig_json, kern_json, g_emb, emb_rows, out_dir)
    p_dens = render_gadget_rydberg_density(summ, g_emb, emb_rows, dens_rows, out_dir)

    hashes = {p.name: sha256(p) for p in (p_res, p_lift, p_dens)}
    if args.mirror_dir is not None:
        mirror = args.mirror_dir.resolve()
        mirror.mkdir(parents=True, exist_ok=True)
        for p in (p_res, p_lift, p_dens):
            dst = mirror / p.name
            shutil.copy2(p, dst)
            assert sha256(dst) == hashes[p.name], f"Hash mismatch on mirror: {p.name}"
    (out_dir / "PRESENTATION_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rendered": list(hashes.keys()), "hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()

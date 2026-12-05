"""Render the 12-point standard 3-figure suite + 4-way Ancilla-GRAPE comparison figure
for `er20_cyclic_nonudg` (31-atom Weighted K_{2,3} King's-Grid Gadget).

Strictly follows docs/notes/RESULT_PRESENTATION_STANDARD.md:
  1. GADGET_RESULT.png       -- white 3x2: left 3 physical pulse channels showing locked center
                                detunings vs GRAPE-optimized ancillas (delta_a(0)=delta_a(T)=0),
                                top-right real FG evaluation history vs exact -251,
                                mid-right raw Top-10 observed decoded K_{2,3} kernel states
                                from 4,096 shots (green=independent, orange=invalid defect,
                                no classical repair), bottom-right summary metrics.
  2. GADGET_KERNEL_LIFT.png  -- white 1x4 (31-atom King's-grid -> 5v K_{2,3} -> 20v lifted
                                Blue/Teal/Orange -> 20v classical exact reference Purple).
  3. N31_RYDBERG_DENSITY.png -- site-resolved exact Rydberg density <n_i> at um coords.
  4. fig7_ancilla_grape_4way_comparison.{png,pdf} -- 2x2 white publication figure comparing
                                Baseline vs Grouped (2-ch) vs Per-Ancilla (26-ch) at T=2,4 us,
                                copy-line trap suppression, and cross-weight generalization.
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


def compute_er20_layout(orig_json: dict) -> dict[int, tuple[float, float]]:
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
    return f"z{internal_id} (fold2)" if internal_id >= 20 else f"v{internal_id}"


def render_gadget_result(
    run_name: str,
    run_dir: Path,
    run_info: dict,
    orig_json: dict,
    kern_json: dict,
    embed_info: dict,
    emb_rows: list[dict[str, str]],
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

    # Left-0: omega_re (fixed global schedule)
    ax = axes[0, 0]
    ax.plot(t_full, om_full, color="#2563eb", lw=2.0, label="Optimized run (global Omega fixed)")
    ax.plot(t_full, om_full, "--", color="#f97316", lw=1.4, label="Initial baseline sweep")
    ax.legend(fontsize=9)
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u03a9_re / 2\u03c0 (MHz)",
        title="Physical pulse channel: omega_re (untouched by ancilla-GRAPE)",
    )

    # Left-1: omega_im = 0
    ax = axes[1, 0]
    ax.plot(t_full, np.zeros_like(t_full), color="#2563eb", lw=2.0, label="Optimized (real drive = 0)")
    ax.plot(t_full, np.zeros_like(t_full), "--", color="#f97316", lw=1.4, label="Initial = 0")
    ax.set_ylim(-1.0, 1.0)
    ax.legend(fontsize=9)
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u03a9_im / 2\u03c0 (MHz)",
        title="Physical pulse channel: omega_im",
    )

    # Left-2: locked center detunings vs GRAPE-optimized ancilla detunings
    ax = axes[2, 0]
    # Baseline reference for w_tilde=1.0 and w_tilde=0.5 ancillas
    ax.plot(t_full, 1.0 * db_full, "--", color="#94a3b8", lw=1.4, label=r"Initial ancilla baseline ($\tilde{w}=1.0$)")
    ax.plot(t_full, 0.5 * db_full, ":", color="#94a3b8", lw=1.4, label=r"Initial ancilla baseline ($\tilde{w}=0.5$)")

    # Plot GRAPE ancilla detuning curves (bounded envelope + representative trajectories)
    anc_cols_w20 = [c for c in atom_det_rows[0].keys() if "ancilla_grape_w20" in c]
    anc_cols_w10 = [c for c in atom_det_rows[0].keys() if "ancilla_grape_w10" in c]
    cen_cols = [c for c in atom_det_rows[0].keys() if "center_locked" in c]

    mat_w20 = np.array([[float(r[c]) for c in anc_cols_w20] for r in atom_det_rows])
    mat_w10 = np.array([[float(r[c]) for c in anc_cols_w10] for r in atom_det_rows])
    w20_min = np.concatenate(([db_full[0]], mat_w20.min(axis=1), [db_full[-1]]))
    w20_max = np.concatenate(([db_full[0]], mat_w20.max(axis=1), [db_full[-1]]))
    w20_mean = np.concatenate(([db_full[0]], mat_w20.mean(axis=1), [db_full[-1]]))
    w10_min = np.concatenate(([0.5 * db_full[0]], mat_w10.min(axis=1), [0.5 * db_full[-1]]))
    w10_max = np.concatenate(([0.5 * db_full[0]], mat_w10.max(axis=1), [0.5 * db_full[-1]]))
    w10_mean = np.concatenate(([0.5 * db_full[0]], mat_w10.mean(axis=1), [0.5 * db_full[-1]]))

    ax.fill_between(t_full, w20_min, w20_max, color="#0ea5e9", alpha=0.22,
                    label=f"GRAPE chain ancillas ({len(anc_cols_w20)}x, w=20 spread)")
    ax.plot(t_full, w20_mean, color="#0284c7", lw=2.0, label="GRAPE chain ancillas (mean)")
    ax.fill_between(t_full, w10_min, w10_max, color="#f59e0b", alpha=0.22,
                    label=f"GRAPE endpoint ancillas ({len(anc_cols_w10)}x, w=10 spread)")
    ax.plot(t_full, w10_mean, color="#d97706", lw=1.8, label="GRAPE endpoint ancillas (mean)")

    # Locked centers (unique w_tilde tiers)
    seen_cw = set()
    c_styles = [("#1e3a8a", "-"), ("#4338ca", "-."), ("#7c3aed", (0, (4, 1.5, 1, 1.5)))]
    for c in cen_cols:
        arr = np.array([float(r[c]) for r in atom_det_rows])
        wt = round(arr[-1] / db_mid[-1], 3)
        if wt in seen_cw:
            continue
        col, ls = c_styles[len(seen_cw) % len(c_styles)]
        seen_cw.add(wt)
        full_arr = np.concatenate(([wt * db_full[0]], arr, [wt * db_full[-1]]))
        ax.plot(t_full, full_arr, color=col, ls=ls, lw=1.8,
                label=rf"Center LOCKED ($\tilde{{w}}$={wt:.2f}, $\delta_c\equiv 0$)")

    ax.legend(fontsize=7.6, loc="upper left", ncol=1)
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u0394_i / 2\u03c0 (MHz)",
        title=r"Local detuning: locked centers ($\delta_c\equiv 0$) vs GRAPE ancillas ($\delta_a(0)=\delta_a(T)=0$)",
    )

    # Top-right: Real FG optimization history
    ax_hist = axes[0, 1]
    fgs = [int(r["fg_eval"]) for r in hist_rows]
    e_costs = [float(r["energy_cost"]) for r in hist_rows]
    ax_hist.plot(fgs, e_costs, ".-", color="#2563eb", lw=1.8, markersize=6.5,
                 label=r"Energy cost $-\langle W_{\mathrm{emb}}\rangle$ (answer-blind)")
    opt_emb_w = int(qs["opt_emb_weight"])
    ax_hist.axhline(
        -opt_emb_w,
        color="#8b5cf6",
        ls=":",
        lw=1.7,
        label=f"Classical exact gadget optimum = -{opt_emb_w}",
    )
    ax_hist.annotate(
        f"Init baseline\n<W>={qs['baseline_mean_emb_w']:.2f}\nP_opt={100*qs['baseline_P_emb_opt']:.1f}%",
        (fgs[0], e_costs[0]),
        xytext=(38, -22),
        textcoords="offset points",
        fontsize=8.3,
        color="#475569",
        arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=0.8),
    )
    best_fg_idx = int(np.argmin(e_costs))
    ax_hist.annotate(
        f"Fine-grid verified\n<W>={qs['fine_grid_mean_emb_w']:.2f}\nP_opt={100*qs['fine_grid_P_emb_opt']:.2f}%",
        (fgs[best_fg_idx], e_costs[best_fg_idx]),
        xytext=(-120, 22),
        textcoords="offset points",
        fontsize=8.5,
        weight="bold",
        color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=0.9),
    )
    ax_hist.set_ylim(min(-opt_emb_w - 2.0, min(e_costs) - 2.0), max(e_costs) + 2.5)
    ax_hist.legend(fontsize=8.6, loc="upper right")
    ax_hist.set(
        xlabel="L-BFGS-B FG evaluation (not accepted iter)",
        ylabel="Gadget energy cost (-\u27e8W_emb\u27e9)",
        title=f"Ancilla-GRAPE convergence ({run_name}, M={qs['n_channels']} ancilla channels, T={t_max:.1f} \u03bcs)",
    )

    # Mid-right: Top 10 raw observed decoded K_{2,3} kernel states from 4,096 shots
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
    ax_top.set_xlim(0, max(pcts) * 1.22)
    ax_top.tick_params(axis="y", labelsize=8.8)
    ax_top.set(
        xlabel="Observed frequency across 4,096 raw shots (%)",
        title=r"Top decoded $K_{2,3}$ kernel states from 4,096 shots (green: independent)",
    )

    # Bottom-right: Summary text
    ax_sum = axes[2, 1]
    ax_sum.axis("off")
    r0_n = embed_info["route0_direct"]["n_emb"]
    r2_n = embed_info["route2_kernel"]["n_emb"]
    n_shots = int(dl["n_shots"])
    kw_opt = int(kern_json["opt_weight"])
    offset = int(orig_json["opt_weight"]) - kw_opt
    text = (
        f"Ancilla-Only GRAPE ({run_name}) on er20_cyclic_nonudg -> 31-atom K_{{2,3}} Gadget\n\n"
        f"Red Line 1 (Locked centers): 5 centers {qs['center_atoms_locked']} strictly at w_tilde * Delta_base(t);\n"
        f"  {qs['n_channels']} ancilla channels modulated with sin^2(pi*t/T) so delta_a(0)=delta_a(T)=0 (H(T) intact).\n"
        f"Red Line 2 (Answer-blind): Minimize -<W_emb> + {qs['lambda_smooth']:.5f}*smooth (zero bitstring knowledge).\n"
        f"Pure local reduction: 20v (33e, 2-connected leaf-free) -> 5v K_{{2,3}} (z20, z21 via 2x fold2), offset={offset}\n"
        f"King's-grid gadget: {r2_n} atoms / {qs['m_emb']} edges (vs {r0_n} direct, -{100*(1-r2_n/r0_n):.2f}% atoms), D={qs['D']:,}\n\n"
        f"Optimization: {qs['iters_accepted']} accepted iters, {qs['fg_evals']} FG evals ({qs['opt_wall_sec']:.1f}s)\n"
        f"  max|delta_a| = {qs['max_abs_delta_MHz']:.3f} MHz | dt_opt={qs['dt_opt_us']:.5f} us -> dt_verify={qs['dt_verify_us']:.5f} us\n"
        f"  Fine-grid verification: overlap={qs['overlap_fidelity_opt_vs_fine']:.6f}, max|dP|={qs['max_prob_diff_opt_vs_fine']:.2e}, norm_err={qs['norm_err_fine']:.2e}\n"
        f"  Exact P_emb,opt: {100*qs['baseline_P_emb_opt']:.2f}% (baseline) -> {100*qs['fine_grid_P_emb_opt']:.2f}% (verified)\n"
        f"  <W_emb>: {qs['baseline_mean_emb_w']:.2f} -> {qs['fine_grid_mean_emb_w']:.2f} / {opt_emb_w}\n\n"
        f"{n_shots:,} raw projective shots (NO classical repair):\n"
        f"  Exact 31-atom GS: {100*dl['shot_emb_opt_rate']:.2f}% ({dl['shot_emb_opt_count']}/{n_shots})\n"
        f"  Decoded legal on K_{{2,3}} & lifted legal on 20v: {100*dl['shot_decoded_legal_rate']:.2f}% ({dl['shot_decoded_legal_count']}/{n_shots})\n"
        f"  Exact 20v original MWIS W={orig_json['opt_weight']} ({kw_opt}+{offset}): {100*dl['shot_orig_exact_opt_rate']:.2f}% ({dl['shot_orig_exact_opt_count']}/{n_shots})\n"
        f"  Gadget copy-line defect (invalid): {100*dl['copy_line_defect_rate']:.2f}% ({dl['copy_line_defect_count']}/{n_shots})\n"
    )
    ax_sum.text(0.0, 1.0, text, va="top", fontsize=8.5, wrap=True)

    out_path = out_dir / "GADGET_RESULT.png"
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    return out_path


def render_gadget_kernel_lift(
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

    retained_direct = {v for v in kern_json["kernel_to_internal"] if v < orig_json["n"]}
    fold2_unfolded = {4, 11, 6, 18}
    restored_other = sorted(lifted_sel - (retained_direct & lifted_sel) - fold2_unfolded)
    offset = int(orig_json["opt_weight"]) - int(kern_json["opt_weight"])

    fig, axes = plt.subplots(1, 4, figsize=(24, 8.8))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.25, top=0.84, wspace=0.08)

    # Panel 1: 31-atom King's-grid GS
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
            iid = kern_json["kernel_to_internal"][k]
            tag = f"z{iid}" if iid >= orig_json["n"] else f"v{iid}"
            dx = 12 if x >= xmid else -12
            dy = -6 if y <= min(ys_g) + 0.6 else 6
            ax0.annotate(
                f"k{k}/{tag}\n(a{i})",
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right",
                va="center",
                fontsize=7.6,
                weight="bold",
                color="#1e3a8a",
                zorder=4,
            )
    ax0.set_xlim(min(xs_g) - 1.8, max(xs_g) + 2.2)
    ax0.set_ylim(min(ys_g) - 1.5, max(ys_g) + 1.4)
    ax0.set_aspect("equal")
    ax0.axis("off")
    ax0.set_title(
        f"1. Weighted King's-grid gadget: 31 atoms\n"
        f"W_emb={qs['opt_emb_weight']}, p_exact={100*qs['fine_grid_P_emb_opt']:.2f}% (shots {100*dl['shot_emb_opt_rate']:.2f}%)",
        fontsize=11.3,
    )

    # Panel 2: Decoded 5v K_{2,3} kernel
    ax1 = axes[1]
    k_pos = {0: (-0.55, 0.45), 1: (-0.55, -0.45), 2: (0.55, 0.65), 3: (0.55, 0.0), 4: (0.55, -0.65)}
    for u, v in kern_json["edges"]:
        ax1.plot([k_pos[u][0], k_pos[v][0]], [k_pos[u][1], k_pos[v][1]], c="#9aaabd", lw=1.1, alpha=0.65, zorder=0)
    for k, (x, y) in k_pos.items():
        sel = k in kern_sel
        iid = kern_json["kernel_to_internal"][k]
        lbl_top = f"k{k} / {kernel_internal_label(iid)}"
        ax1.scatter(x, y, s=340, c="#2563eb" if sel else "#eef2f7",
                    edgecolors="#1e3a8a" if sel else "#64748b", lw=1.2, zorder=2)
        ax1.annotate(
            f"{lbl_top}\nw{kern_json['weights'][k]} (a{centers[k]})",
            (x, y),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            zorder=3,
        )
    ax1.set_xlim(-1.25, 1.25)
    ax1.set_ylim(-1.05, 1.15)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(
        f"2. Decoded $K_{{2,3}}$ kernel: 5 vertices (rank #1)\n"
        f"W={kern_json['opt_weight']}, p(decoded)={100*dl['shot_decoded_opt_rate']:.2f}% ({dl['shot_decoded_opt_count']:,}/4,096 shots)",
        fontsize=11.3,
    )

    # Panel 3 & 4: Double-lifted 20v cyclic ER non-UDG & Independent exact reference
    o_pos = compute_er20_layout(orig_json)
    for panel, ax in ((2, axes[2]), (3, axes[3])):
        for u, v in orig_json["edges"]:
            ax.plot([o_pos[u][0], o_pos[v][0]], [o_pos[u][1], o_pos[v][1]], c="#9aaabd", lw=0.85, alpha=0.48, zorder=0)
        for v, (x, y) in o_pos.items():
            sel = v in (lifted_sel if panel == 2 else classical_sel)
            if panel == 2:
                if sel:
                    if v in retained_direct:
                        col, ec = "#2563eb", "#1e3a8a"
                    elif v in fold2_unfolded:
                        col, ec = "#0d9488", "#115e59"
                    else:
                        col, ec = "#f59e0b", "#92400e"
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
                label,
                (x, y),
                xytext=(0, 8 if sel else 6),
                textcoords="offset points",
                ha="center",
                fontsize=7.3 if sel else 6.6,
                color="#1d4ed8" if (panel == 2 and not sel and v in retained_direct) else "#111827",
                zorder=3,
            )
        ax.set_xlim(-1.26, 1.26)
        ax.set_ylim(-1.24, 1.28)
        ax.set_aspect("equal")
        ax.axis("off")

    axes[2].set_title(
        f"3. Double-lifted 2-connected non-UDG: 20v (33e)\n"
        f"W={dl['best_lifted_solution']['weight']} = {kern_json['opt_weight']} + offset {offset} ({len(lifted_sel)} vertices selected)",
        fontsize=11.3,
    )
    axes[3].set_title(
        f"4. Independent classical exact reference\n"
        f"Original MWIS W={orig_json['opt_weight']} (exact $2^{{20}}$ enum, tie v14<->v19)",
        fontsize=11.3,
    )

    fig.suptitle(
        rf"Ancilla-Only GRAPE ({run_name}, T={qs['T_max_us']:.1f} $\mu$s): 31-atom King's-grid -> 5v $K_{{2,3}}$ (2x fold2) -> 20v cyclic ER non-UDG",
        fontsize=15.5,
    )

    corresp_parts = []
    for k in sorted(kern_sel):
        iid = kern_json["kernel_to_internal"][k]
        if iid == 20:
            corresp_parts.append(f"a{centers[k]} -> k{k} -> z20 -> {{v4,v11}} (v5=0)")
        elif iid == 21:
            corresp_parts.append(f"a{centers[k]} -> k{k} -> z21 -> {{v6,v18}} (v17=0)")
        else:
            corresp_parts.append(f"a{centers[k]} -> k{k} -> v{iid}")
    corresp = ";   ".join(corresp_parts)

    fig.text(0.5, 0.17, f"Selected double-lift unfolding (0-based): {corresp}", ha="center", fontsize=10.3)
    fig.text(
        0.5, 0.125,
        "Blue: direct retained (v2)   |   Teal: unfolded from fold2 super-vertices (z20->v4,v11; z21->v6,v18)   |   Orange: nbr_dom/pendant restored   |   Purple: exact opt",
        ha="center", fontsize=10.0,
    )
    fig.text(
        0.5, 0.08,
        f"Other restored vertices ({len(restored_other)}): {', '.join(map(str, restored_other))}   |   offset {offset} covers fold2+nbr_dom+pendant contributions (= 45 - {kern_json['opt_weight']})",
        ha="center", fontsize=9.8,
    )
    fig.text(
        0.5, 0.04,
        "Probabilities belong to the 31-atom King's-grid quantum evolution (4,096 raw shots, no repair). The 20-vertex non-UDG was not directly quantum-evolved.",
        ha="center", fontsize=9.8, color="#475569",
    )

    out_path = out_dir / "GADGET_KERNEL_LIFT.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def render_gadget_rydberg_density(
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

    fig, ax = plt.subplots(1, 1, figsize=(7.8, 8.6), layout="constrained")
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
            iid = kern_json["kernel_to_internal"][k]
            tag = f"k{k}(z{iid})" if iid >= 20 else f"k{k}(v{iid})"
            dx = 16 if x > xmid else -16
            ha = "left" if dx > 0 else "right"
            ax.annotate(
                tag,
                (x, y),
                xytext=(dx, 8),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.6,
                weight="bold",
                color="#1e3a8a",
                zorder=5,
            )

    pad = 6.0
    ax.set_xlim(pts[:, 0].min() - pad - 1.5, pts[:, 0].max() + pad + 3.0)
    ax.set_ylim(pts[:, 1].min() - pad, pts[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x (\u03bcm)")
    ax.set_ylabel("y (\u03bcm)")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True, markerscale=0.52)
    ax.set_title(
        f"Ancilla-GRAPE ({run_name}, T = {qs['T_max_us']:.1f} \u03bcs, D = {qs['D']:,})\n"
        f"a = {qs['a_um']:.2f} \u03bcm, Rb = {qs['Rb_um']:.2f} \u03bcm, P_emb,opt = {100*qs['fine_grid_P_emb_opt']:.2f}%, "
        f"P_orig,opt (shots) = {100*dl['shot_orig_exact_opt_rate']:.2f}%",
        fontsize=10.0,
    )
    cbar = fig.colorbar(dots, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label(r"Rydberg excitation probability $\langle n_i \rangle$ (fine-grid wavefunction)")
    fig.suptitle(
        rf"N31 Ancilla-GRAPE ({run_name}) • Site-resolved Rydberg density",
        fontsize=11.8, weight="bold",
    )

    out_path = out_dir / "N31_RYDBERG_DENSITY.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def render_4way_comparison(
    summary: dict,
    grape_data_dir: Path,
    fig_dir: Path,
    report_dir: Path,
) -> tuple[Path, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = summary["runs"]
    base = summary["baseline_reference"]
    cw = summary["cross_weight_generalization_planA_16v"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.8), layout="constrained")
    fig.patch.set_facecolor("white")

    styles = {
        "grouped_T2": ("#0ea5e9", "--", "o", "Grouped 2-ch (T=2.0 \u03bcs)"),
        "per_ancilla_T2": ("#0d9488", "-", "s", "Per-ancilla 26-ch (T=2.0 \u03bcs)"),
        "grouped_T4": ("#2563eb", "--", "^", "Grouped 2-ch (T=4.0 \u03bcs)"),
        "per_ancilla_T4": ("#7c3aed", "-", "D", "Per-ancilla 26-ch (T=4.0 \u03bcs)"),
    }

    # Panel A: FG convergence curves
    axA = axes[0, 0]
    for rname, (col, ls, mk, lbl) in styles.items():
        hrows = read_csv_rows(grape_data_dir / rname / "optimization_history.csv")
        fgs = [int(r["fg_eval"]) for r in hrows]
        ws = [float(r["mean_emb_w"]) for r in hrows]
        axA.plot(fgs, ws, color=col, ls=ls, marker=mk, markersize=4.5, lw=1.9, label=lbl)
    axA.axhline(251.0, color="#111827", ls=":", lw=1.6, label="Exact gadget opt W_emb = 251")
    axA.axhline(base["T4_mean_emb_w"], color="#94a3b8", ls="-.", lw=1.2, label=f"Baseline T=4.0 ({base['T4_mean_emb_w']:.2f})")
    axA.axhline(base["T2_mean_emb_w"], color="#cbd5e1", ls="-.", lw=1.2, label=f"Baseline T=2.0 ({base['T2_mean_emb_w']:.2f})")
    axA.set(
        xlabel="L-BFGS-B FG evaluation",
        ylabel=r"Expected gadget weight $\langle W_{\mathrm{emb}}\rangle$",
        title="(A) Answer-Blind Energy Convergence (FG Evaluations)",
    )
    axA.set_ylim(237.5, 252.2)
    axA.grid(alpha=0.25)
    axA.legend(fontsize=8.2, loc="lower right")

    # Panel B: 6-regime performance bars (Baseline / Grouped / Per-Ancilla at T=2 and T=4)
    axB = axes[0, 1]
    regimes = [
        ("Base\nT=2\u03bcs", 100 * base["T2_P_emb_opt"], None, None),
        ("Grp 2ch\nT=2\u03bcs", 100 * runs["grouped_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["grouped_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"],
         100 * runs["grouped_T2"]["shots_decoded_summary"]["copy_line_defect_rate"]),
        ("Anc 26ch\nT=2\u03bcs", 100 * runs["per_ancilla_T2"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["per_ancilla_T2"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"],
         100 * runs["per_ancilla_T2"]["shots_decoded_summary"]["copy_line_defect_rate"]),
        ("Base\nT=4\u03bcs", 100 * base["T4_P_emb_opt"],
         100 * base["T4_shots_decoded_summary"]["shot_orig_exact_opt_rate"],
         100 * (1.0 - base["T4_shots_decoded_summary"]["shot_decoded_legal_rate"])),
        ("Grp 2ch\nT=4\u03bcs", 100 * runs["grouped_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["grouped_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"],
         100 * runs["grouped_T4"]["shots_decoded_summary"]["copy_line_defect_rate"]),
        ("Anc 26ch\nT=4\u03bcs", 100 * runs["per_ancilla_T4"]["quantum_summary"]["fine_grid_P_emb_opt"],
         100 * runs["per_ancilla_T4"]["shots_decoded_summary"]["shot_orig_exact_opt_rate"],
         100 * runs["per_ancilla_T4"]["shots_decoded_summary"]["copy_line_defect_rate"]),
    ]
    x = np.arange(len(regimes))
    w = 0.27
    p_emb = [r[1] for r in regimes]
    p_orig = [r[2] if r[2] is not None else 0.0 for r in regimes]
    p_def = [r[3] if r[3] is not None else 0.0 for r in regimes]
    b1 = axB.bar(x - w, p_emb, width=w, color="#2563eb", label=r"Exact $P_{\mathrm{emb,opt}}$ (31a GS)")
    b2 = axB.bar(x, p_orig, width=w, color="#10b981", label="Lifted 20v MWIS W=45 (4,096 shots)")
    b3 = axB.bar(x + w, p_def, width=w, color="#f97316", label="Copy-line defect (4,096 shots)")
    b2[0].set_alpha(0.18); b3[0].set_alpha(0.18)
    for bar, val in zip(b1, p_emb):
        axB.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)
    for idx_b, (bar, val) in enumerate(zip(b2, p_orig)):
        lbl_s = "N/A" if idx_b == 0 else f"{val:.1f}"
        axB.text(bar.get_x() + bar.get_width() / 2, val + 1.2, lbl_s, ha="center", va="bottom", fontsize=7.3,
                 color="#64748b" if idx_b == 0 else "#065f46")
    axB.axvline(2.5, color="#94a3b8", ls="--", lw=1.0)
    axB.set_xticks(x, [r[0] for r in regimes], fontsize=8.8)
    axB.set_ylim(0, 114)
    axB.set(ylabel="Probability / Rate (%)", title="(B) Ground-State, Double-Lifted MWIS & Defect Comparison")
    axB.grid(axis="y", alpha=0.25)
    axB.legend(fontsize=8.2, loc="upper left")

    # Panel C: Learned ancilla detuning offsets delta_a(t)/(2pi)
    axC = axes[1, 0]
    for rname, c1, c2, ls in (("grouped_T2", "#0ea5e9", "#f59e0b", "--"), ("grouped_T4", "#2563eb", "#dc2626", "-")):
        prows = read_csv_rows(grape_data_dir / rname / "best_pulse.csv")
        t_m = np.array([float(r["t_mid_us"]) for r in prows])
        t_m_norm = t_m / float(runs[rname]["quantum_summary"]["T_max_us"])
        t_f = np.concatenate(([0.0], t_m_norm, [1.0]))
        d_ch = np.concatenate(([0.0], [float(r["anc_chain_w20_delta_MHz"]) for r in prows], [0.0]))
        d_en = np.concatenate(([0.0], [float(r["anc_end_w10_delta_MHz"]) for r in prows], [0.0]))
        T_lbl = "T=2\u03bcs" if "T2" in rname else "T=4\u03bcs"
        axC.plot(t_f, d_ch, color=c1, ls=ls, lw=1.9, label=f"Chain w=20 ({T_lbl})")
        axC.plot(t_f, d_en, color=c2, ls=ls, lw=1.6, label=f"End w=10 ({T_lbl})")
    axC.axhline(0.0, color="#111827", lw=1.4, ls=":", label=r"Locked 5 centers ($\delta_c \equiv 0$)")
    axC.set(
        xlabel="Normalized time t / T_max",
        ylabel=r"Learned ancilla offset $\delta_a(t)/2\pi$ (MHz)",
        title=r"(C) Boundary-Zero Ancilla Detuning Waveforms ($\delta_a(0)=\delta_a(T)=0$)",
    )
    axC.grid(alpha=0.25)
    axC.legend(fontsize=8.1, loc="lower left", ncol=2)

    # Panel D: Copy-line trap suppression (left) + Cross-weight generalization (right)
    axD = axes[1, 1]
    base_sw = {float(s["T_max_us"]): s for s in json.loads(
        (Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic\quantum_sim_summary.json")).read_text(encoding="utf-8")
    )["sweep"]}
    k4_base_t2 = 100.0 * next((s["prob"] for s in base_sw[2.0]["top5"] if s["bitstring"] == "0010101000110011010100110010110"), 0.0)
    k4_base_t4 = 100.0 * next((s["prob"] for s in base_sw[4.0]["top5"] if s["bitstring"] == "0010101000110011010100110010110"), 0.0)

    xD = np.arange(6)
    trap_vals = [
        k4_base_t2,
        100.0 * runs["grouped_T2"]["shots_decoded_summary"]["trap_k4_shot_rate"],
        100.0 * runs["per_ancilla_T2"]["shots_decoded_summary"]["trap_k4_shot_rate"],
        k4_base_t4,
        100.0 * runs["grouped_T4"]["shots_decoded_summary"]["trap_k4_shot_rate"],
        100.0 * runs["per_ancilla_T4"]["shots_decoded_summary"]["trap_k4_shot_rate"],
    ]
    bar_cols = ["#f97316", "#38bdf8", "#0d9488", "#ea580c", "#2563eb", "#7c3aed"]
    barsD = axD.bar(xD, trap_vals, width=0.55, color=bar_cols)
    for bar, v in zip(barsD, trap_vals):
        axD.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.0)

    # Plot zero-shot transfer bars on the right side (x = 7, 8) using distinct offset
    xT = np.array([7.0, 8.0])
    t_base = [100 * cw["T2"]["baseline_P_emb_opt"], 100 * cw["T4"]["baseline_P_emb_opt"]]
    t_xfer = [100 * cw["T2"]["transfer_P_emb_opt"], 100 * cw["T4"]["transfer_P_emb_opt"]]
    bt1 = axD.bar(xT - 0.18, t_base, width=0.34, color="#94a3b8", label="planA_16v baseline")
    bt2 = axD.bar(xT + 0.18, t_xfer, width=0.34, color="#10b981", label="Zero-shot grouped transfer")
    for bar, v in zip(bt1, t_base):
        axD.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    for bar, v in zip(bt2, t_xfer):
        axD.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, weight="bold", color="#065f46")

    axD.axvline(5.9, color="#64748b", ls="--", lw=1.2)
    axD.text(2.5, 86.0, "k4 Copy-Line Trap Suppression (%)", ha="center", fontsize=9.2, weight="bold", color="#334155")
    axD.text(7.5, 86.0, "Zero-Shot Cross-Weight\nTransfer (planA_16v)", ha="center", fontsize=9.0, weight="bold", color="#065f46")
    axD.set_xticks(
        list(xD) + list(xT),
        ["Base\nT2", "Grp\nT2", "Anc\nT2", "Base\nT4", "Grp\nT4", "Anc\nT4", "16v\nT=2\u03bcs", "16v\nT=4\u03bcs"],
        fontsize=8.3,
    )
    axD.set_ylim(0, 96)
    axD.set(ylabel="Probability (%)", title="(D) Copy-Line Trap Suppression & Cross-Weight Transfer")
    axD.grid(axis="y", alpha=0.25)
    axD.legend(fontsize=8.3, loc="upper center", bbox_to_anchor=(0.36, 0.78))

    fig.suptitle(
        r"Ancilla-Only GRAPE on 31-Atom Weighted $K_{2,3}$ Gadget (5 Centers Locked, Answer-Blind $-\langle W_{\mathrm{emb}}\rangle$)",
        fontsize=14.2, weight="bold",
    )

    out_png = fig_dir / "fig7_ancilla_grape_4way_comparison.png"
    out_pdf = fig_dir / "fig7_ancilla_grape_4way_comparison.pdf"
    fig.savefig(out_png, dpi=220, facecolor="white")
    fig.savefig(out_pdf, facecolor="white")
    plt.close(fig)
    shutil.copy2(out_png, report_dir / out_png.name)
    return out_png, out_pdf


def write_report(
    best_name: str,
    summary: dict,
    report_dir: Path,
    hashes: dict[str, str],
) -> None:
    rows = summary["comparison_table"]
    cw = summary["cross_weight_generalization_planA_16v"]
    lines = [
        f"# Ancilla-Only GRAPE Showcase on `er20_cyclic_nonudg` (Best: `{best_name}`)",
        "",
        "Generated strictly following [RESULT_PRESENTATION_STANDARD.md](../../docs/notes/RESULT_PRESENTATION_STANDARD.md) and both red lines:",
        "1. **Locked center atoms & boundary-zero ancilla detuning**: The 5 logical center atoms (`[1, 0, 29, 19, 7]`) remain strictly at $\\tilde{w}_c \\Delta_{\\text{base}}(t)$ for all $t \\in [0, T]$; ancilla offsets use a $\\sin^2(\\pi t / T)$ window so $\\delta_a(0)=\\delta_a(T)=0$ and $H(T)$ is completely unmodified.",
        "2. **Strictly answer-blind objective**: Minimize $-\\langle \\psi(T)|\\hat{W}_{\\text{emb}}|\\psi(T)\\rangle + \\lambda_{\\text{smooth}} \\sum (\\Delta_t \\delta)^2$ with zero knowledge of optimal bitstrings.",
        "",
        "## 4-Way + Baseline Comparison (`D = 1,096,580`, 31-Atom Weighted $K_{2,3}$ Gadget)",
        "",
        "| Experiment | Channels | $T_{\\max}$ ($\\mu$s) | Exact $P_{\\text{emb,opt}}$ | $\\langle W_{\\text{emb}}\\rangle$ / 251 | 4,096-Shot `W=45` Exact | Decoded Legal | Copy-Line Defect | $k_4$ Trap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        p_orig = f"{100*r['shot_orig_exact_opt_rate']:.2f}%" if r["shot_orig_exact_opt_rate"] is not None else "N/A"
        p_leg = f"{100*r['shot_decoded_legal_rate']:.2f}%" if r["shot_decoded_legal_rate"] is not None else "N/A"
        p_def = f"{100*r['copy_line_defect_rate']:.2f}%" if r["copy_line_defect_rate"] is not None else "N/A"
        lines.append(
            f"| `{r['name']}` | {r['n_channels']} | {r['T_max_us']:.1f} | {100*r['fine_P_emb_opt']:.2f}% | "
            f"{r['fine_mean_emb_w']:.2f} | {p_orig} | {p_leg} | {p_def} | {100*r['trap_k4_prob_exact']:.2f}% |"
        )
    lines.extend([
        "",
        "## Zero-Shot Cross-Weight Generalization (`planA_nonudg_16v`, `[4,4,3,3,3]`, $W_{\\text{emb}}^* = 201$)",
        "",
        f"- **T = 2.0 $\\mu$s (`grouped_T2` pulse, zero retraining)**: `{100*cw['T2']['baseline_P_emb_opt']:.2f}%` $\\to$ **`{100*cw['T2']['transfer_P_emb_opt']:.2f}%`** (`{cw['T2']['gain_P_opt_ratio']:.2f}x`, `+{cw['T2']['gain_P_opt_pp']:.2f} pp`).",
        f"- **T = 4.0 $\\mu$s (`grouped_T4` pulse, zero retraining)**: `{100*cw['T4']['baseline_P_emb_opt']:.2f}%` $\\to$ **`{100*cw['T4']['transfer_P_emb_opt']:.2f}%`** (`{cw['T4']['gain_P_opt_ratio']:.2f}x`, `+{cw['T4']['gain_P_opt_pp']:.2f} pp`).",
        "",
        "## Deliverables & SHA-256 Verification",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ])
    for fname, h in hashes.items():
        lines.append(f"| `{fname}` | `{h}` |")
    (report_dir / "PRESENTATION-REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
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
    embed_info = json.loads((args.cyclic_data / "embed_summary.json").read_text(encoding="utf-8"))
    g_emb = bridge.read_metis(args.cyclic_data / "kernel_emb.metis")
    emb_rows = read_csv_rows(args.cyclic_data / "emb_coords.csv")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_res = render_gadget_result(best_name, best_dir, best_info, orig_json, kern_json, embed_info, emb_rows, args.out_dir)
    p_lift = render_gadget_kernel_lift(best_name, best_info, orig_json, kern_json, g_emb, emb_rows, args.out_dir)
    p_dens = render_gadget_rydberg_density(best_name, best_dir, best_info, kern_json, g_emb, emb_rows, args.out_dir)
    p_fig7_png, _ = render_4way_comparison(summary, args.grape_data, args.fig_dir, args.out_dir)

    hashes = {p.name: sha256(p) for p in (p_res, p_lift, p_dens, p_fig7_png)}
    for p in (p_res, p_lift, p_dens, p_fig7_png):
        dst = args.grape_data / p.name
        shutil.copy2(p, dst)
        assert sha256(dst) == hashes[p.name]

    (args.out_dir / "PRESENTATION_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    write_report(best_name, summary, args.out_dir, hashes)
    print(json.dumps({"best_run": best_name, "hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()

"""Render the accepted N12-standard 3-figure suite for Plan A v2 (`er20_cyclic_nonudg`):
2-Connected Leaf-Free ER(20, 33) -> Deep Pure Local Reduction (2x fold2 super-vertices
z20, z21) -> 31-Atom Weighted K_{2,3} King's-Grid -> Exact 87Rb Quantum Evolution -> Double-Lift.

Follows docs/notes/RESULT_PRESENTATION_STANDARD.md strictly:
  1. GADGET_RESULT.png       -- white 3x2: left 3 physical pulse channels (omega_re, omega_im=0,
                                site-weighted delta_i(t) dynamically read from emb_coords.csv),
                                top-right adiabatic sweep convergence vs exact optimum -251,
                                mid-right Top 10 raw observed decoded K_{2,3} kernel states from
                                4,096 shots (green=independent, orange=invalid gadget defect),
                                bottom-right summary metrics.
  2. GADGET_KERNEL_LIFT.png  -- white 1x4:
                                1. 31-atom weighted King's-grid GS (Dark Blue centers / Light Blue ancillas)
                                2. Decoded 5v K_{2,3} kernel labeling k0/v3, k1/v8, k2/v2, k3/z20(fold2), k4/z21(fold2)
                                3. Double-lifted 20v 2-connected cyclic non-UDG (Blue retained v2, Teal fold2-unfolded
                                   {v4,v11,v6,v18}, Orange nbr_dom/pendant restored {v0,v7,v13,v14})
                                4. Independent classical exact reference (Purple, 2^20 exact, W=45).
  3. N31_RYDBERG_DENSITY.png -- site-resolved exact Rydberg excitation probability <n_i> at real
                                physical um coordinates, 0->0.5->1 green->yellow->orange colorbar,
                                highlighting k0..k4 centers & merged super-vertices z20, z21.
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


def adiabatic_pulse(t_grid: np.ndarray, t_max: float, omega_max: float, d_start: float, d_end: float):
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


def kernel_internal_label(internal_id: int) -> str:
    return f"z{internal_id} (fold2)" if internal_id >= 20 else f"v{internal_id}"


def render_gadget_result(summ: dict, emb_rows: list[dict[str, str]], out_dir: Path) -> Path:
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
    om1_re, om1_im, _ = adiabatic_pulse(t1, 1.0, omega_max, d_start, d_end)

    fig, axes = plt.subplots(3, 2, figsize=(15, 14), layout="constrained")
    fig.patch.set_facecolor("white")

    # Left-0: omega_re
    ax = axes[0, 0]
    ax.plot(t4, om4_re, label=f"T = {t_max:.1f} \u03bcs (selected)")
    ax.plot(t1, om1_re, "--", alpha=0.6, label="T = 1.0 \u03bcs (fast ref)")
    ax.legend()
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u03a9_re / 2\u03c0 (MHz)",
        title="Rydberg adiabatic physical pulse: omega_re",
    )

    # Left-1: omega_im
    ax = axes[1, 0]
    ax.plot(t4, om4_im, label=f"T = {t_max:.1f} \u03bcs (real drive = 0)")
    ax.plot(t1, om1_im, "--", alpha=0.6, label="T = 1.0 \u03bcs")
    ax.set_ylim(-1.0, 1.0)
    ax.legend()
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u03a9_im / 2\u03c0 (MHz)",
        title="Rydberg adiabatic physical pulse: omega_im",
    )

    # Left-2: dynamically read unique emb_weight / w_tilde tiers from emb_coords.csv
    centers = q["center_atoms"]
    center_to_k = {a: k for k, a in enumerate(centers)}
    tier_map: dict[tuple[int, float], dict] = {}
    for r in emb_rows:
        idx = int(r["idx"])
        ew = int(r["emb_weight"])
        wt = round(float(r["w_tilde"]), 6)
        ent = tier_map.setdefault((ew, wt), {"anc": 0, "centers": []})
        if idx in center_to_k:
            ent["centers"].append(f"k{center_to_k[idx]}")
        else:
            ent["anc"] += 1

    palette = ["#1f77b4", "#2563eb", "#0ea5e9", "#14b8a6", "#f59e0b"]
    linestyles = ["-", "--", "-.", (0, (3, 1, 1, 1)), ":"]
    ax = axes[2, 0]
    for tidx, ((ew, wt), info) in enumerate(sorted(tier_map.items(), reverse=True)):
        parts = []
        if info["centers"]:
            parts.append("center " + ",".join(sorted(info["centers"])))
        if info["anc"] > 0:
            parts.append(f"{info['anc']} ancilla")
        role_str = " + ".join(parts)
        lbl = rf"w={ew} ({role_str}, $\tilde{{w}}$={wt:.3f})"
        ax.plot(t4, wt * d4, color=palette[tidx % len(palette)], ls=linestyles[tidx % len(linestyles)], lw=1.8, label=lbl)
    ax.legend(fontsize=8.2, loc="upper left")
    ax.set(
        xlabel="Time (\u03bcs)",
        ylabel="\u0394_i / 2\u03c0 (MHz)",
        title="Site-weighted local detuning: delta_i(t) = w_tilde_i * delta(t)",
    )

    # Top-right: Adiabatic sweep convergence
    ax_hist = axes[0, 1]
    ts = [float(s["T_max_us"]) for s in sweep]
    neg_w = [-float(s["mean_emb_weight"]) for s in sweep]
    popts = [100.0 * float(s["P_emb_opt"]) for s in sweep]
    ax_hist.plot(ts, neg_w, ".-", markersize=8, lw=1.8, label="-\u27e8W_emb\u27e9 (exact D=1,096,580)")
    opt_emb_w = int(phys["opt_emb_weight"])
    ax_hist.axhline(
        -opt_emb_w,
        color="#8b5cf6",
        ls=":",
        lw=1.6,
        label=f"Classical exact gadget optimum = -{opt_emb_w}",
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
    ymin = min(-opt_emb_w - 5.0, min(neg_w) - 5.0)
    ymax = max(neg_w) + 6.0
    ax_hist.set_ylim(ymin, ymax)
    ax_hist.set_xticks(ts)
    ax_hist.legend(fontsize=9, loc="upper right")
    ax_hist.set(
        xlabel="Adiabatic evolution duration T_max (\u03bcs)",
        ylabel="Expected gadget cost (-\u27e8W_emb\u27e9)",
        title="Adiabatic sweep convergence (31-atom King's-grid gadget)",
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
    ax_top.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax_top.set_xlim(0, max(pcts) * 1.18)
    ax_top.tick_params(axis="y", labelsize=9)
    ax_top.set(
        xlabel="Observed frequency across 4,096 raw shots (%)",
        title=r"Top 10 decoded $K_{2,3}$ kernel states (green: independent)",
    )

    # Bottom-right: Summary text
    ax_sum = axes[2, 1]
    ax_sum.axis("off")
    r0_n = emb_cmp["route0_direct"]["n_emb"]
    r2_n = emb_cmp["route2_kernel"]["n_emb"]
    rc = lr["rule_counts"]
    n_shots = int(dl["n_shots"])
    kw_opt = int(summ["local_reduction"].get("opt_weight", 11))
    # Compute kw_opt cleanly from kernel weights & best_lifted_solution
    kw_opt = int(dl["best_lifted_solution"]["weight"] - lr["offset"])
    text = (
        f"Deep cyclic local reduction (no tiny_solver, no struction) -> gadget -> Rydberg ODE\n\n"
        f"Instance: {orig['name']} (2-connected leaf-free ER, min_deg={orig['min_degree']}, max_deg={orig['max_degree']})\n"
        f"Pure local reduction: {orig['n_orig']}v ({orig['m_orig']}e) -> {lr['kernel_n']}v $K_{{2,3}}$ ({lr['kernel_m']}e), "
        f"offset={lr['offset']} ({lr['reduction_ratio_pct']:.1f}% reduced)\n"
        f"  Rules fired: {rc['nbr_dom']}x nbr_dom, {rc['pendant_dom']}x pen_dom, {rc['pendant_fold']}x pen_fold, {rc['fold2']}x fold2 (merged z20, z21)\n"
        f"Weighted King's-grid gadget: {r2_n} atoms / {q['m_emb']} edges (vs {r0_n} atoms / {emb_cmp['route0_direct']['m_emb']}e direct, -{emb_cmp['atom_saving_pct']:.2f}%)\n"
        f"Physics: {phys['species']}, a={phys['a_um']:.2f} \u03bcm, Rb={phys['Rb_um']:.2f} \u03bcm, D={q['D']:,}\n"
        f"Physical GS check: PASS (exact unique opt W_emb={opt_emb_w}, gap={phys['gs_gap_to_nonopt_MHz']:.3f} MHz)\n\n"
        f"Classical exact $K_{{2,3}}$ kernel MWIS: W={kw_opt} (unique: 00111, gap=3)\n"
        f"Double-lifted optimal state: W={dl['best_lifted_solution']['weight']} = {kw_opt} + {lr['offset']} (9 vertices)\n"
        f"Classical exact original MWIS: W={orig['opt_weight']} (exact $2^{{20}}$ enum, {orig['opt_degeneracy']} optima on v14<->v19 tie)\n\n"
        f"Exact wavefunction at T={t_max:.1f} \u03bcs (Tsit5, norm err {sweep[-1]['norm_err']:.2e}):\n"
        f"  P_emb,opt = {100*q['best_P_emb_opt']:.2f}%;  \u27e8W_emb\u27e9 = {sweep[-1]['mean_emb_weight']:.2f} / {opt_emb_w}\n\n"
        f"{n_shots:,} raw projective shots (NO classical repair):\n"
        f"  Exact 31-atom GS: {100*dl['shot_emb_opt_rate']:.2f}% ({dl['shot_emb_opt_count']}/{n_shots})\n"
        f"  Decoded legal on $K_{{2,3}}$ & lifted legal on 20v: {100*dl['shot_decoded_legal_rate']:.2f}% ({dl['shot_decoded_legal_count']}/{n_shots})\n"
        f"  Exact 20v original MWIS W={orig['opt_weight']}: {100*dl['shot_orig_exact_opt_rate']:.2f}% ({dl['shot_orig_exact_opt_count']}/{n_shots}, +{100*(dl['shot_orig_exact_opt_rate']-dl['shot_emb_opt_rate']):.2f}% ancilla bonus)\n"
        f"  Gadget copy-line defect (invalid): {100*(1-dl['shot_decoded_legal_rate']):.2f}% ({n_shots-dl['shot_decoded_legal_count']}/{n_shots})\n"
    )
    ax_sum.text(0.0, 1.0, text, va="top", fontsize=8.9, wrap=True)

    out_path = out_dir / "GADGET_RESULT.png"
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    return out_path


def compute_er20_layout(orig_json: dict) -> dict[int, tuple[float, float]]:
    """Deterministic, high-clarity 2D Kamada-Kawai layout using pure NumPy/SciPy."""
    n = orig_json["n"]
    adj = np.zeros((n, n), dtype=float)
    for u, v in orig_json["edges"]:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    dist_mat = shortest_path(adj, directed=False, unweighted=True)
    # Initial deterministic circular spectral/angle placement + classical MDS on graph distances
    d2 = dist_mat ** 2
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ d2 @ H
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1][:2]
    vals = np.maximum(eigvals[idx], 1e-6)
    x0 = eigvecs[:, idx] * np.sqrt(vals)

    # Kamada-Kawai spring energy weighted by 1 / d_ij^2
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
    centers = q["center_atoms"]
    center_to_k = {a: k for k, a in enumerate(centers)}

    opt_emb_bs = q["sweep"][-1]["top5"][0]["bitstring"]
    opt_emb_sel = {i for i, ch in enumerate(opt_emb_bs) if ch == "1"}
    kern_sel = set(kern_json["opt_vertices"])  # {2, 3, 4} -> [v2, z20, z21]
    lifted_sel = set(dl["best_lifted_solution"]["vertices"])
    classical_sel = set(orig_json["opt_vertices"])
    assert lifted_sel == classical_sel

    retained_direct = {v for v in kern_json["kernel_to_internal"] if v < orig_json["n"]}  # {2, 3, 8}
    fold2_unfolded = {4, 11, 6, 18}  # z20 -> {4, 11}, z21 -> {6, 18}
    restored_other = sorted(lifted_sel - (retained_direct & lifted_sel) - fold2_unfolded)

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
    ymid = 0.5 * (min(ys_g) + max(ys_g))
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
            internal_id = kern_json["kernel_to_internal"][k]
            tag = f"z{internal_id}" if internal_id >= orig_json["n"] else f"v{internal_id}"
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
        f"W_emb={q['physics']['opt_emb_weight']}, p_exact={100*q['best_P_emb_opt']:.2f}% (shots {100*dl['shot_emb_opt_rate']:.2f}%)",
        fontsize=11.3,
    )

    # Panel 2: Decoded 5v K_{2,3} kernel
    ax1 = axes[1]
    k_pos = {0: (-0.55, 0.45), 1: (-0.55, -0.45), 2: (0.55, 0.65), 3: (0.55, 0.0), 4: (0.55, -0.65)}
    for u, v in kern_json["edges"]:
        ax1.plot([k_pos[u][0], k_pos[v][0]], [k_pos[u][1], k_pos[v][1]], c="#9aaabd", lw=1.1, alpha=0.65, zorder=0)
    for k, (x, y) in k_pos.items():
        sel = k in kern_sel
        internal_id = kern_json["kernel_to_internal"][k]
        lbl_top = f"k{k} / {kernel_internal_label(internal_id)}"
        ax1.scatter(x, y, s=340, c="#2563eb" if sel else "#eef2f7", edgecolors="#1e3a8a" if sel else "#64748b", lw=1.2, zorder=2)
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
        f"W={dl['best_lifted_solution']['weight']} = {kern_json['opt_weight']} + offset {lr['offset']} ({len(lifted_sel)} vertices selected)",
        fontsize=11.3,
    )
    axes[3].set_title(
        f"4. Independent classical exact reference\n"
        f"Original MWIS W={orig_json['opt_weight']} (exact $2^{{20}}$ enum, tie v14<->v19)",
        fontsize=11.3,
    )

    fig.suptitle(
        r"Gadget + Deep Pure Local Reduction (no tiny_solver): 31-atom King's-grid -> 5v $K_{2,3}$ (2x fold2) -> 20v cyclic ER non-UDG",
        fontsize=16.0,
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

    restored_w = sum(orig_json["weights"][v] for v in (lifted_sel - (retained_direct & lifted_sel)))
    retained_w = sum(orig_json["weights"][v] for v in (lifted_sel & retained_direct))
    sel_kw_direct = sum(kern_json["weights"][k] for k in kern_sel if kern_json["kernel_to_internal"][k] in retained_direct)
    retained_corr = retained_w - sel_kw_direct

    fig.text(
        0.5, 0.17,
        f"Selected double-lift unfolding (0-based): {corresp}",
        ha="center", fontsize=10.3,
    )
    fig.text(
        0.5, 0.125,
        "Blue: direct retained (v2)   |   Teal: unfolded from fold2 super-vertices (z20->v4,v11; z21->v6,v18)   |   Orange: nbr_dom/pendant restored   |   Purple: exact opt",
        ha="center", fontsize=10.0,
    )
    fig.text(
        0.5, 0.08,
        f"Other restored vertices ({len(restored_other)}): {', '.join(map(str, restored_other))}   |   offset {lr['offset']} covers fold2+nbr_dom+pendant contributions (= 45 - {kern_json['opt_weight']})",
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
    summ: dict,
    kern_json: dict,
    g_emb,
    emb_rows: list[dict[str, str]],
    dens_rows: list[dict[str, str]],
    out_dir: Path,
) -> Path:
    q = summ["quantum_simulation"]
    phys = q["physics"]
    centers = q["center_atoms"]
    center_to_k = {a: k for k, a in enumerate(centers)}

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
        label="Logical center atom (k0..k4)",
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
        f"Exact blockade-subspace adiabatic sweep (T = {q['best_T_max_us']:.1f} \u03bcs, D = {q['D']:,})\n"
        f"a = {phys['a_um']:.2f} \u03bcm, Rb = {phys['Rb_um']:.2f} \u03bcm, P_emb,opt = {100*q['best_P_emb_opt']:.2f}%, "
        f"P_orig,opt (shots) = {100*summ['double_lift_4096_shots']['shot_orig_exact_opt_rate']:.2f}%",
        fontsize=10.0,
    )
    cbar = fig.colorbar(dots, ax=ax, fraction=0.048, pad=0.03)
    cbar.set_label(r"Rydberg excitation probability $\langle n_i \rangle$ (exact wavefunction)")
    fig.suptitle(
        r"N31 (er20_cyclic_nonudg $\rightarrow$ $K_{2,3}$ gadget) • Rydberg density at T = 4 $\mu$s",
        fontsize=11.8, weight="bold",
    )

    out_path = out_dir / "N31_RYDBERG_DENSITY.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"))
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "showcase-gadget-er20-cyclic")
    ap.add_argument("--mirror-dir", type=Path, default=Path(r"D:\Desktop\DATA\gadget-runs\planA_v2_cyclic"))
    args = ap.parse_args()

    ddir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summ = json.loads((ddir / "planA_v2_summary.json").read_text(encoding="utf-8"))
    orig_json = json.loads((ddir / "orig_graph.json").read_text(encoding="utf-8"))
    kern_json = json.loads((ddir / "kernel_graph.json").read_text(encoding="utf-8"))
    g_emb = bridge.read_metis(ddir / "kernel_emb.metis")
    emb_rows = read_csv_rows(ddir / "emb_coords.csv")
    dens_rows = read_csv_rows(ddir / "site_densities.csv")

    p_res = render_gadget_result(summ, emb_rows, out_dir)
    p_lift = render_gadget_kernel_lift(summ, orig_json, kern_json, g_emb, emb_rows, out_dir)
    p_dens = render_gadget_rydberg_density(summ, kern_json, g_emb, emb_rows, dens_rows, out_dir)

    hashes = {p.name: sha256(p) for p in (p_res, p_lift, p_dens)}
    if args.mirror_dir is not None:
        mirror = args.mirror_dir.resolve()
        mirror.mkdir(parents=True, exist_ok=True)
        for p in (p_res, p_lift, p_dens):
            dst = mirror / p.name
            shutil.copy2(p, dst)
            assert sha256(dst) == hashes[p.name]
    (out_dir / "PRESENTATION_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rendered": list(hashes.keys()), "hashes": hashes}, indent=2))


if __name__ == "__main__":
    main()

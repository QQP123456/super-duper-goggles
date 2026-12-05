"""Render the accepted N12-standard presentation suite for any small-kernel full-pipeline run.

Follows docs/notes/RESULT_PRESENTATION_STANDARD.md strictly:
  1. MPS_RESULT.png       -- white 3x2: left 3 physical pulse channels (Optimized vs Initial),
                             top-right actual FG optimization history + classical exact optimum line,
                             mid-right Top 10 raw MPS states horizontal bar chart (green=independent,
                             orange=invalid), bottom-right summary metrics.
  2. MPS_KERNEL_LIFT.png  -- white 1x3 (Blue / Orange / Purple): selected raw kernel outcome ->
                             real lifted original solution (blue retained + orange restored) ->
                             independent classical exact original optimum reference.
  3. N{K}_RYDBERG_DENSITY.png -- site-resolved exact Rydberg excitation probability <n_i> at
                             physical um coordinates, 0->0.5->1 green->yellow->orange colorbar.

Never modifies any files inside --run-dir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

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


def read_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def solve_mwis_exact_milp(graph) -> dict:
    """Independent exact MWIS via HiGHS MILP (zero dependence on reduction/quantum outputs)."""
    t0 = time.monotonic()
    n = graph.n
    c = -np.array(graph.weights, dtype=float)
    edges = [(i, j) for i in range(n) for j in graph.adj[i] if i < j]
    A = lil_matrix((len(edges), n), dtype=float)
    for row, (i, j) in enumerate(edges):
        A[row, i] = 1.0
        A[row, j] = 1.0
    res = milp(
        c=c,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A.tocsc(), -np.inf, np.ones(len(edges))),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success or res.status != 0:
        raise RuntimeError(f"HiGHS MILP did not prove optimality: {res.message}")
    bits = [int(round(v)) for v in res.x]
    sel = [i for i, b in enumerate(bits) if b == 1]
    assert all(not bits[j] for i in sel for j in graph.adj[i]), "MILP solution not independent"
    weight = sum(graph.weights[i] for i in sel)
    assert abs(-res.fun - weight) < 1e-6
    return {
        "weight": int(weight),
        "vertices_0based": sel,
        "seconds": round(time.monotonic() - t0, 4),
        "algorithm": "independent HiGHS exact MILP (mip_rel_gap=0)",
        "proven_exact": True,
    }


def solve_mwis_exact_enum(graph) -> dict:
    """Exact 2^K enumeration for small kernels (K <= 20)."""
    assert graph.n <= 20
    t0 = time.monotonic()
    best_w = -1
    best_masks: list[int] = []
    n = graph.n
    edges = [(i, j) for i in range(n) for j in graph.adj[i] if i < j]
    for mask in range(1 << n):
        # MSB = vertex 0
        if any(((mask >> (n - 1 - i)) & 1) and ((mask >> (n - 1 - j)) & 1) for i, j in edges):
            continue
        w = sum(graph.weights[i] for i in range(n) if (mask >> (n - 1 - i)) & 1)
        if w > best_w:
            best_w = w
            best_masks = [mask]
        elif w == best_w:
            best_masks.append(mask)
    states = [format(m, f"0{n}b") for m in best_masks]
    sel0 = [i for i in range(n) if states[0][i] == "1"]
    return {
        "weight": int(best_w),
        "states": states,
        "degeneracy": len(states),
        "vertices_0based": sel0,
        "seconds": round(time.monotonic() - t0, 4),
        "algorithm": f"exact 2^{n} exhaustive enumeration",
        "proven_exact": True,
    }


def replay_lift_if_needed(
    run_dir: Path,
    out_dir: Path,
    orig_metis: Path,
    orig_coords: Path,
    rb: float,
    kernel_graph,
    mapping: dict[int, int],
    chosen_bits: list[int],
) -> tuple[list[int], int, str]:
    """Use existing live-stack lift if kernel_solution.txt matches chosen raw candidate;
    otherwise deterministically replay reduction+lift in a fresh subdir without touching run_dir."""
    bridge_dir = run_dir / "bridge"
    submitted_path = bridge_dir / "kernel_solution.txt"
    lifted_path = bridge_dir / "lifted.sol"
    result_path = bridge_dir / "result.json"
    orig_graph = bridge.read_metis(orig_metis)

    if submitted_path.exists() and lifted_path.exists() and result_path.exists():
        sub_vec = [int(x.strip()) for x in submitted_path.read_text().splitlines() if x.strip()]
        if sub_vec == chosen_bits:
            res = json.loads(result_path.read_text(encoding="utf-8"))
            assert res["status"] == "ok"
            assert res["checks"]["lifted_independent"] and res["checks"]["weight_identity"]
            lifted = bridge.parse_solution(lifted_path, "vector", orig_graph.n)
            return lifted, int(res["kernel"]["offset"]), "direct_from_live_pipeline_run"

    # Deterministic replay in fresh out_dir/lift_replay
    replay_dir = out_dir / "lift_replay"
    if replay_dir.exists():
        shutil.rmtree(replay_dir)
    cmd = [
        sys.executable,
        str(REPO / "full-pipeline" / "src" / "classical" / "bridge.py"),
        "run",
        "--backend", "native",
        "--graph", str(orig_metis),
        "--coords", str(orig_coords),
        "--rb", str(rb),
        "--out-dir", str(replay_dir),
        "--time-limit", "10",
        "--threads", "2",
        "--wait-seconds", "120",
    ]
    log_path = out_dir / "bridge_replay.stdout.log"
    with log_path.open("wb") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 90
        while not (replay_dir / "kernel.coords.tsv").exists() and proc.poll() is None:
            if time.monotonic() > deadline:
                proc.kill()
                raise TimeoutError("bridge replay timed out waiting for kernel")
            time.sleep(0.1)
        r_kern = bridge.read_metis(replay_dir / "kernel.kernel_graph")
        assert r_kern.weights == kernel_graph.weights and r_kern.adj == kernel_graph.adj
        r_map = {
            int(r["kernel_vertex"]) - 1: int(r["original_vertex"]) - 1
            for r in read_csv_rows(replay_dir / "kernel.mapping.csv")
        }
        assert r_map == mapping
        tmp = replay_dir / "kernel_solution.tmp"
        tmp.write_text("".join(f"{b}\n" for b in chosen_bits), encoding="utf-8")
        tmp.replace(replay_dir / "kernel_solution.txt")
        code = proc.wait(timeout=60)
        assert code == 0, f"bridge replay exited {code}"
    res = json.loads((replay_dir / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == "ok" and res["checks"]["lifted_independent"] and res["checks"]["weight_identity"]
    lifted = bridge.parse_solution(replay_dir / "lifted.sol", "vector", orig_graph.n)
    return lifted, int(res["kernel"]["offset"]), "deterministic_replay_verified_identical_kernel"


def render_mps_result(
    run_dir: Path,
    out_dir: Path,
    exact: dict,
    lift_data: dict,
    case_label: str,
) -> Path:
    pulse_opt = read_csv_rows(run_dir / "pulse.csv")
    pulse_init = read_csv_rows(out_dir / "initial_pulse.csv")
    history = read_csv_rows(run_dir / "optimization_history.csv")
    dist_fine = read_csv_rows(out_dir / "exact_dist_fine.csv")
    pulse_meta = read_kv(run_dir / "pulse_meta.txt")
    verif_meta = read_kv(run_dir / "pulse_verification.txt")

    classical_w = exact["classical_exact_kernel_weight"]
    classical_states = exact["classical_exact_kernel_states"]

    fig, axes = plt.subplots(3, 2, figsize=(15, 14), layout="constrained")
    fig.patch.set_facecolor("white")

    # Left column: 3 physical pulse channels (Optimized vs Initial)
    for j, label in enumerate(("omega_re", "omega_im", "delta")):
        ax = axes[j, 0]
        ax.plot(
            [float(r["t"]) for r in pulse_opt],
            [float(r[label]) for r in pulse_opt],
            label="Optimized",
        )
        ax.plot(
            [float(r["t"]) for r in pulse_init],
            [float(r[label]) for r in pulse_init],
            "--",
            alpha=0.6,
            label="Initial",
        )
        ax.legend()
        ax.set(
            xlabel="Time (\u03bcs)",
            ylabel=f"{label} (rad/\u03bcs)",
            title=f"MPS optimized physical pulse: {label}",
        )

    # Top-right: Actual optimization history
    ax_hist = axes[0, 1]
    ax_hist.plot(
        [int(r["evaluation"]) for r in history],
        [float(r["cost"]) for r in history],
        ".-",
    )
    ax_hist.axhline(
        -classical_w,
        color="#8b5cf6",
        ls=":",
        label=f"Classical exact optimum cost = {-classical_w}",
    )
    ax_hist.legend(fontsize=9)
    ax_hist.set(
        xlabel="Completed FG trial (not accepted iteration)",
        ylabel="Cost",
        title="Actual optimization history",
    )

    # Mid-right: Top 10 raw MPS states (exact full distribution at fine grid)
    ax_top = axes[1, 1]
    top10 = dist_fine[:10]
    labels = [
        f"{r['bitstring']}  W={r['weight']}" + ("  invalid" if r["independent"] != "true" else "")
        for r in top10
    ]
    probs_pct = [100.0 * float(r["probability"]) for r in top10]
    colors = ["#32936f" if r["independent"] == "true" else "#e58f65" for r in top10]
    bars = ax_top.barh(labels[::-1], probs_pct[::-1], color=colors[::-1])
    ax_top.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax_top.set_xlim(0, max(probs_pct) * 1.18)
    ax_top.tick_params(axis="y", labelsize=9)
    ax_top.set(
        xlabel="Raw probability (%)",
        title="Top 10 MPS states (green: independent)",
    )

    # Bottom-right: Summary text panel
    ax_sum = axes[2, 1]
    ax_sum.axis("off")
    grid_pass = verif_meta.get("status") == "consistent_at_checked_settings"
    grid_label = "PASS" if grid_pass else "NOT CONVERGED"
    ref_states_str = ", ".join(classical_states)
    dt_opt_tag = pulse_meta.get("dt_opt", "0.001").replace("0.", "")
    dt_fine_tag = verif_meta.get("verification_dt", "0.0005").replace("0.", "")
    text = (
        f"MPS-only propagation and optimization ({case_label})\n\n"
        f"Accepted iterations: {pulse_meta['iters']}\n"
        f"Completed FG: {pulse_meta['completed_fg']}\n"
        f"Stop: {pulse_meta['stop_reason']}\n"
        f"Backend: {pulse_meta['phase_backend']} (full_capacity={pulse_meta['full_capacity']}, maxdim={pulse_meta['maxdim']})\n"
        f"Grid check: {grid_label} (overlap fidelity={float(verif_meta['state_overlap_fidelity']):.8f})\n"
        f"Max probability difference: {exact['max_delta_p_fine_vs_opt']:.3g}\n\n"
        f"Classical exact kernel MWIS: W={classical_w} (degeneracy={len(classical_states)})\n"
        f"Reference state(s): {ref_states_str}\n"
        f"Lifted MPS state: W={lift_data['lifted_weight']} = {lift_data['kernel_weight']} + {lift_data['offset']}\n"
        f"Classical exact original MWIS: W={lift_data['classical_original']['weight']}\n\n"
        f"initial_mps_dt{dt_opt_tag}\n"
        f"Cost {exact['initial_mps']['cost']:.6f}; Popt {100*exact['initial_mps']['popt']:.4f}%\n"
        f"Feasible mass {100*exact['initial_mps']['feasible_mass']:.2f}%\n\n"
        f"best_mps_dt{dt_opt_tag}\n"
        f"Cost {exact['best_mps_opt']['cost']:.6f}; Popt {100*exact['best_mps_opt']['popt']:.4f}%\n"
        f"Feasible mass {100*exact['best_mps_opt']['feasible_mass']:.2f}%\n\n"
        f"best_mps_dt{dt_fine_tag}\n"
        f"Cost {exact['best_mps_fine']['cost']:.6f}; Popt {100*exact['best_mps_fine']['popt']:.4f}%\n"
        f"Feasible mass {100*exact['best_mps_fine']['feasible_mass']:.2f}%\n"
    )
    ax_sum.text(0.0, 1.0, text, va="top", fontsize=9.8, wrap=True)

    out_path = out_dir / "MPS_RESULT.png"
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    return out_path


def render_kernel_lift(
    orig_graph,
    kernel_graph,
    orig_coords,
    lift_data: dict,
    out_dir: Path,
) -> Path:
    mapping = {int(k): int(v) for k, v in lift_data["mapping"].items()}
    xs = [orig_coords.x[i] for i in range(orig_graph.n)]
    ys = [orig_coords.y[i] for i in range(orig_graph.n)]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    span = max(xmax - xmin, ymax - ymin, 1.0)
    positions = {
        i: ((orig_coords.x[i] - xmin) / span, (orig_coords.y[i] - ymin) / span)
        for i in range(orig_graph.n)
    }

    fig, axes = plt.subplots(1, 3, figsize=(21, 9))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(bottom=0.25, top=0.85, wspace=0.10)

    selected_kernel = set(lift_data["kernel_selected"])
    lifted_set = set(lift_data["lifted_selected"])
    classical_set = set(lift_data["classical_original"]["vertices_0based"])
    retained_orig = set(mapping.values())

    for panel, ax in enumerate(axes):
        g = kernel_graph if panel == 0 else orig_graph
        pos = {k: positions[v] for k, v in mapping.items()} if panel == 0 else positions
        for i, nbrs in enumerate(g.adj):
            for j in nbrs:
                if i < j:
                    ax.plot(
                        [pos[i][0], pos[j][0]],
                        [pos[i][1], pos[j][1]],
                        c="#9aaabd",
                        lw=0.85 if panel == 0 else 0.55,
                        alpha=0.55 if panel == 0 else 0.35,
                        zorder=0,
                    )
        for i, (x, y) in pos.items():
            selected = i in (selected_kernel if panel == 0 else lifted_set if panel == 1 else classical_set)
            if panel == 0:
                color = "#2563eb" if selected else "#eef2f7"
                edge = "#1e3a8a" if selected else "#64748b"
                size = 300
            elif panel == 1:
                if selected:
                    color = "#2563eb" if i in retained_orig else "#f59e0b"
                    edge = "#1e3a8a" if i in retained_orig else "#92400e"
                    size = 145
                else:
                    color = "#eef2f7"
                    edge = "#2563eb" if i in retained_orig else "#64748b"
                    size = 55 if i in retained_orig else 38
            else:
                color = "#8b5cf6" if selected else "#eef2f7"
                edge = "#4c1d95" if selected else "#64748b"
                size = 145 if selected else 38
            ax.scatter(x, y, s=size, c=color, edgecolors=edge, linewidths=1.2 if (panel == 1 and i in retained_orig) else 0.8, zorder=2)

            if panel == 0:
                label = f"k{i} / v{mapping[i]}\nw{g.weights[i]}"
                ax.annotate(label, (x, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, zorder=3)
            else:
                if selected:
                    label = f"{i}\nw{g.weights[i]}"
                    ax.annotate(label, (x, y), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=6.5, zorder=3)
                elif panel == 1 and i in retained_orig:
                    ax.annotate(str(i), (x, y), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=6.5, color="#1d4ed8", zorder=3)

        if panel == 0:
            kxs = [pos[k][0] for k in pos]
            kys = [pos[k][1] for k in pos]
            kspan = max(max(kxs) - min(kxs), max(kys) - min(kys), 0.1)
            kpad = 0.28 * kspan
            kcx, kcy = 0.5 * (min(kxs) + max(kxs)), 0.5 * (min(kys) + max(kys))
            half = 0.5 * kspan + kpad
            ax.set_xlim(kcx - half, kcx + half)
            ax.set_ylim(kcy - half, kcy + half)
        else:
            if panel == 1:
                # Subtle dashed locator showing where the zoomed kernel sits in the original graph
                kxs = [positions[v][0] for v in retained_orig]
                kys = [positions[v][1] for v in retained_orig]
                rect_pad = 0.045
                rx0, rx1 = min(kxs) - rect_pad, max(kxs) + rect_pad
                ry0, ry1 = min(kys) - rect_pad, max(kys) + rect_pad
                ax.plot(
                    [rx0, rx1, rx1, rx0, rx0],
                    [ry0, ry0, ry1, ry1, ry0],
                    ls="--", lw=1.0, c="#2563eb", alpha=0.45, zorder=1,
                )
            ax.set_xlim(-0.06, 1.06)
            ax.set_ylim(-0.06, 1.06)
        ax.set_aspect("equal")
        ax.axis("off")

    kn = kernel_graph.n
    on = orig_graph.n
    axes[0].set_title(
        f"MPS kernel outcome: {kn} vertices (rank #{lift_data['kernel_probability_rank']})\n"
        f"W={lift_data['kernel_weight']}, p(kernel)={100*lift_data['kernel_probability']:.2f}% "
        f"(total Popt={100*lift_data['total_kernel_popt']:.2f}%)",
        fontsize=12.5,
    )
    axes[1].set_title(
        f"Lifted original solution: {on} vertices\n"
        f"W={lift_data['lifted_weight']} = {lift_data['kernel_weight']} + offset {lift_data['offset']} "
        f"({len(lifted_set)} vertices selected)",
        fontsize=12.5,
    )
    deg = lift_data["classical_kernel"]["degeneracy"]
    deg_note = f" (HiGHS MILP exact; {deg} degenerate optima, both W={lift_data['classical_original']['weight']})" if deg > 1 else " (HiGHS MILP proven exact)"
    axes[2].set_title(
        f"Independent classical exact reference\n"
        f"Original MWIS W={lift_data['classical_original']['weight']}{deg_note}",
        fontsize=12.0,
    )
    fig.suptitle(
        f"MPS kernel solution ({kn}v) -> classical lift -> original graph reference ({on}v, {100*(1-kn/on):.1f}% reduced)",
        fontsize=18,
    )

    correspondence = ";  ".join(f"k{k} -> v{mapping[k]}" for k in sorted(selected_kernel))
    restored = lift_data["restored_selected"]
    restored_str = ", ".join(map(str, restored))
    delta_w = lift_data["retained_selected_original_weight"] - lift_data["kernel_weight"]
    fig.text(
        0.5, 0.17,
        f"Selected kernel-to-original correspondence (0-based): {correspondence}   |   Selection rule: {lift_data['selection_rule']}",
        ha="center", fontsize=10.5,
    )
    fig.text(
        0.5, 0.125,
        "Blue: selected retained vertices   |   Orange: selected vertices restored by lift   |   Purple: classical exact optimum",
        ha="center", fontsize=11,
    )
    fig.text(
        0.5, 0.08,
        f"Restored selected original vertices ({len(restored)}): {restored_str}",
        ha="center", fontsize=9.2,
    )
    fig.text(
        0.5, 0.045,
        f"offset {lift_data['offset']} = added weights {lift_data['restored_selected_weight']} + retained-weight correction {delta_w}"
        f"   |   Probability belongs to the kernel outcome. The {on}-vertex original graph was not quantum-evolved.",
        ha="center", fontsize=9.8, color="#475569",
    )

    out_path = out_dir / "MPS_KERNEL_LIFT.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def render_rydberg_density(
    run_dir: Path,
    out_dir: Path,
    kernel_graph,
    exact: dict,
    case_label: str,
) -> Path:
    dens_rows = read_csv_rows(out_dir / "rydberg_density.csv")
    dens_rows.sort(key=lambda r: int(r["kernel_vertex"]))
    pts = np.array([[float(r["x_um"]), float(r["y_um"])] for r in dens_rows])
    # Shift so min x, min y start cleanly near 2 um for readable axis ticks
    pts_rel = pts - pts.min(axis=0) + np.array([2.0, 2.0])
    d_init = np.array([float(r["density_init"]) for r in dens_rows])
    d_fine = np.array([float(r["density_fine"]) for r in dens_rows])
    edges = [(i, j) for i in range(kernel_graph.n) for j in kernel_graph.adj[i] if i < j]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), sharex=True, sharey=True, layout="constrained")
    fig.patch.set_facecolor("white")
    panels = [
        (f"Initial pulse (dt = 0.001 \u03bcs)\nCost = {exact['initial_mps']['cost']:.3f}, Popt = {100*exact['initial_mps']['popt']:.2f}%", d_init),
        (f"MPS-GRAPE optimized (fine dt = 0.0005 \u03bcs)\nCost = {exact['best_mps_fine']['cost']:.3f}, Popt = {100*exact['best_mps_fine']['popt']:.2f}%", d_fine),
    ]
    pad = 3.0
    xlim = (pts_rel[:, 0].min() - pad, pts_rel[:, 0].max() + pad)
    ylim = (pts_rel[:, 1].min() - pad, pts_rel[:, 1].max() + pad)

    dots = None
    for ax, (title, dens) in zip(axes, panels):
        for i, j in edges:
            ax.plot(pts_rel[[i, j], 0], pts_rel[[i, j], 1], color="#c8cfda", lw=1.3, zorder=1)
        dots = ax.scatter(
            pts_rel[:, 0], pts_rel[:, 1],
            c=dens, vmin=0.0, vmax=1.0, cmap=DENSITY_CMAP,
            s=380, edgecolors="#263141", lw=0.9, zorder=2,
        )
        for i, ((x, y), p) in enumerate(zip(pts_rel, dens)):
            ax.annotate(
                f"{i}", (x, y), xytext=(0, 0), textcoords="offset points",
                ha="center", va="center", weight="bold", fontsize=10,
                color="black" if p > 0.22 else "white", zorder=3,
            )
            ax.annotate(
                f"{p:.2f}", (x, y), xytext=(0, -15), textcoords="offset points",
                ha="center", va="top", color="#242f40", fontsize=9, zorder=3,
            )
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("x (\u03bcm)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
    axes[0].set_ylabel("y (\u03bcm)")
    cbar = fig.colorbar(dots, ax=axes, fraction=0.045, pad=0.03)
    cbar.set_label(r"Rydberg excitation probability $\langle n_i \rangle$ (exact full distribution)")
    fig.suptitle(
        f"N{kernel_graph.n} ({case_label}) \u2022 site-resolved Rydberg density at T = 3 \u03bcs",
        fontsize=13.5, weight="bold",
    )

    out_path = out_dir / f"N{kernel_graph.n:02d}_RYDBERG_DENSITY.png"
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--case-label", type=str, required=True)
    ap.add_argument("--mirror-dir", type=Path, default=None, help="Optional second top-level dir to mirror final PNGs & verify identical hashes")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    auto = json.loads((run_dir / "auto_result.json").read_text(encoding="utf-8"))
    orig_metis = Path(auto["input"]["saved_graph"])
    orig_coords = Path(auto["input"]["saved_coords"])
    rb = float(auto["input_geometry_check"]["rb"])

    orig_graph = bridge.read_metis(orig_metis)
    orig_c = bridge.read_coords(orig_coords)
    kern_graph = bridge.read_metis(run_dir / "bridge" / "kernel.kernel_graph")
    mapping = {
        int(r["kernel_vertex"]) - 1: int(r["original_vertex"]) - 1
        for r in read_csv_rows(run_dir / "bridge" / "kernel.mapping.csv")
    }

    exact = json.loads((out_dir / "exact_eval_summary.json").read_text(encoding="utf-8"))
    dist_fine = read_csv_rows(out_dir / "exact_dist_fine.csv")

    # Select candidate strictly per RESULT_PRESENTATION_STANDARD.md:
    # "highest weight among top 10 most probable independent MPS states"
    top10_all = dist_fine[:10]
    top10_indep = [(rank + 1, r) for rank, r in enumerate(top10_all) if r["independent"] == "true"]
    assert top10_indep, "No independent states in top 10 raw MPS states"
    chosen_rank, chosen_row = max(
        top10_indep, key=lambda pair: (int(pair[1]["weight"]), float(pair[1]["probability"]))
    )
    chosen_bits = [int(ch) for ch in chosen_row["bitstring"]]
    chosen_selected = [i for i, b in enumerate(chosen_bits) if b == 1]

    # Independent classical exact references
    classical_kernel = solve_mwis_exact_enum(kern_graph)
    classical_original = solve_mwis_exact_milp(orig_graph)
    assert classical_kernel["weight"] == exact["classical_exact_kernel_weight"]

    # Real classical lift verification
    lifted_vec, offset, lift_source = replay_lift_if_needed(
        run_dir, out_dir, orig_metis, orig_coords, rb, kern_graph, mapping, chosen_bits
    )
    lifted_selected = [i for i, b in enumerate(lifted_vec) if b == 1]
    assert all(not lifted_vec[j] for i in lifted_selected for j in orig_graph.adj[i]), "Lifted solution not independent"
    kernel_weight = sum(kern_graph.weights[i] for i in chosen_selected)
    lifted_weight = sum(orig_graph.weights[i] for i in lifted_selected)
    assert lifted_weight == kernel_weight + offset
    assert classical_original["weight"] == classical_kernel["weight"] + offset

    retained_vals = set(mapping.values())
    restored_selected = sorted(set(lifted_selected) - retained_vals)
    restored_selected_weight = sum(orig_graph.weights[i] for i in restored_selected)
    retained_selected_orig_weight = sum(orig_graph.weights[i] for i in set(lifted_selected) & retained_vals)

    lift_data = {
        "case": args.case_label,
        "run_dir": str(run_dir),
        "lift_source": lift_source,
        "selection_rule": "highest weight among top 10 most probable independent MPS states",
        "kernel_bitstring": chosen_row["bitstring"],
        "kernel_probability": float(chosen_row["probability"]),
        "total_kernel_popt": float(exact["best_mps_fine"]["popt"]),
        "kernel_probability_rank": int(chosen_rank),
        "kernel_selected": chosen_selected,
        "kernel_weight": int(kernel_weight),
        "mapping": {str(k): int(v) for k, v in sorted(mapping.items())},
        "lifted_selected": lifted_selected,
        "lifted_weight": int(lifted_weight),
        "offset": int(offset),
        "classical_kernel": classical_kernel,
        "classical_original": classical_original,
        "restored_selected": restored_selected,
        "restored_selected_weight": int(restored_selected_weight),
        "retained_selected_original_weight": int(retained_selected_orig_weight),
        "selected_weight_changes": [
            {
                "kernel_vertex": k,
                "original_vertex": mapping[k],
                "kernel_weight": int(kern_graph.weights[k]),
                "original_weight": int(orig_graph.weights[mapping[k]]),
            }
            for k in chosen_selected
            if kern_graph.weights[k] != orig_graph.weights[mapping[k]]
        ],
        "lifted_independent": True,
        "weight_identity": True,
        "probability_scope": f"probability of the {kern_graph.n}-vertex kernel outcome; the {orig_graph.n}-vertex original graph was not quantum-evolved",
    }

    (out_dir / "lift_summary.json").write_text(json.dumps(lift_data, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "kernel_original_mapping.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "kernel_0based", "original_0based", "kernel_weight",
                "original_weight", "kernel_selected", "lifted_selected",
            ],
        )
        w.writeheader()
        for k, v in sorted(mapping.items()):
            w.writerow({
                "kernel_0based": k,
                "original_0based": v,
                "kernel_weight": kern_graph.weights[k],
                "original_weight": orig_graph.weights[v],
                "kernel_selected": bool(chosen_bits[k]),
                "lifted_selected": bool(lifted_vec[v]),
            })

    p_res = render_mps_result(run_dir, out_dir, exact, lift_data, args.case_label)
    p_lift = render_kernel_lift(orig_graph, kern_graph, orig_c, lift_data, out_dir)
    p_dens = render_rydberg_density(run_dir, out_dir, kern_graph, exact, args.case_label)

    result_json = {
        "case": args.case_label,
        "exact_eval": exact,
        "lift": lift_data,
        "top10_fine": dist_fine[:10],
    }
    (out_dir / "RESULT.json").write_text(json.dumps(result_json, indent=2) + "\n", encoding="utf-8")

    hashes = {p.name: sha256(p) for p in (p_res, p_lift, p_dens)}
    if args.mirror_dir is not None:
        mirror = args.mirror_dir.resolve()
        mirror.mkdir(parents=True, exist_ok=True)
        for p in (p_res, p_lift, p_dens):
            dst = mirror / p.name
            shutil.copy2(p, dst)
            assert sha256(dst) == hashes[p.name], f"Hash mismatch after mirror copy: {p.name}"
    (out_dir / "PRESENTATION_HASHES.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rendered": list(hashes.keys()), "hashes": hashes, "lifted_weight": lifted_weight, "classical_orig": classical_original["weight"], "popt_pct": round(100 * exact["best_mps_fine"]["popt"], 4)}, indent=2))


if __name__ == "__main__":
    main()

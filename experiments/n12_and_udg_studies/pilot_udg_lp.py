#!/usr/bin/env python
"""Pilot 2 -- add R5, the Nemhauser-Trotter half-integral LP forced-exclusion rule.

WHY THIS RULE IS DIFFERENT
--------------------------
R1-R4 in pilot_udg_deletion.py were derived by hand and then checked against brute
force.  R5 is instead a KNOWN THEOREM: solve the MWIS LP relaxation

    max sum_v x_v    s.t.  x_u + x_v <= 1 for every edge,   0 <= x_v <= 1

at an optimal HALF-INTEGRAL solution x*.  Every vertex with x*_v = 0 can be
excluded from consideration without losing an optimal independent set (this is the
Nemhauser-Trotter reduction, the same theorem that gives the classic 2k
vertex-cover kernel).  Excluding a vertex is a pure DELETION, so R5 preserves
UDG-ness, i.e. it is a zero-auxiliary-atom rule.

It is therefore a *free algorithmic oracle* for the entire class of
geometry-preserving deletions -- strictly stronger than the four hand-derived rules.

WHY IT MATTERS FOR THE DICHOTOMY
--------------------------------
If the LP-forced set already recovers most of xi_full, the "free lunch" branch of
the dichotomy is true and the hand-derived rules were simply a weak subset.  If V0
is small on the same instances, the residual V_{1/2} (the half-integral layer) is
what struction was really buying -- and no vertex deletion can ever capture it,
which is a structural explanation of the E2 gap.

SOUNDNESS IS NOT ASSUMED
------------------------
The LP solver returns *a* basic optimal solution, which is not guaranteed to be
half-integral.  So we (a) refuse the rule if the returned solution is not
half-integral within tolerance, and (b) re-run the SAME brute-force gate as
pilot_udg_deletion.py (forced + MIS(kernel) == MIS(original)) with R5 enabled.
An unsound oracle would be caught there, exactly as the reversed degree-1 rule was.

USAGE
  python exp/pilot_udg_lp.py --validate
  python exp/pilot_udg_lp.py --sweep
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pilot_udg_deletion import (  # noqa: E402
    _neigh,
    gen_lattice_udg,
    min_pair_dist,
    max_pair_dist,
    mis_bruteforce,
)

HALF_TOL = 1e-6


def lp_forced_exclude(adj, alive):
    """Return (excluded_set, half_integral_ok).  Excluded = x*_v == 0 at an optimum."""
    from scipy.optimize import linprog

    verts = sorted(alive)
    if not verts:
        return set(), True
    idx = {v: i for i, v in enumerate(verts)}
    n = len(verts)

    c = [-1.0] * n
    A, b = [], []
    for v in verts:
        for w in adj[v]:
            if w in idx and v < w:
                row = [0.0] * n
                row[idx[v]] = 1.0
                row[idx[w]] = 1.0
                A.append(row)
                b.append(1.0)

    res = linprog(
        c,
        A_ub=A if A else None,
        b_ub=b if b else None,
        bounds=[(0.0, 1.0)] * n,
        method="highs",
    )
    if not res.success or res.x is None:
        return set(), False

    x = res.x
    half_ok = all(
        min(abs(xv - 0.0), abs(xv - 0.5), abs(xv - 1.0)) <= 1e-5 for xv in x
    )
    excluded = {v for v in verts if x[idx[v]] <= 1e-7}
    return excluded, half_ok


def reduce_with_lp(adj, n, max_rounds=60, use_lp=True):
    """R1-R4 (as validated in pilot_udg_deletion) plus R5, iterated to a fixpoint."""
    alive = set(range(n))
    cur = {v: set(adj[v]) for v in range(n)}
    forced = 0
    lp_ok_rounds = 0

    for _ in range(max_rounds):
        changed = False

        # R5 -- LP forced exclusion (the oracle).  Applied first each round because
        # it is global and can clear large regions at once.
        if use_lp and len(alive) > 1:
            excl, half_ok = lp_forced_exclude(adj, alive)
            if half_ok and excl:
                for v in excl:
                    if v in alive:
                        alive.discard(v)
                changed = True
                lp_ok_rounds += 1

        # R1 isolated -> take
        for v in list(alive):
            if v not in alive:
                continue
            if not _neigh(cur, v, alive):
                forced += 1
                alive.discard(v)
                changed = True

        # R2 degree-1 -> take v
        for v in list(alive):
            if v not in alive:
                continue
            nb = _neigh(cur, v, alive)
            if len(nb) == 1:
                forced += 1
                for w in list(nb):
                    alive.discard(w)
                alive.discard(v)
                changed = True

        # R3 simplicial -> take v
        for v in list(alive):
            if v not in alive:
                continue
            nb = _neigh(cur, v, alive)
            if not nb:
                continue
            nbl = list(nb)
            if all((y in cur[x]) for x, y in itertools.combinations(nbl, 2)):
                forced += 1
                for w in nbl:
                    alive.discard(w)
                alive.discard(v)
                changed = True

        # R4 domination: N[u] subset of N[v] (u,v adjacent) -> delete v
        for u in list(alive):
            if u not in alive:
                continue
            Nu = _neigh(cur, u, alive) | {u}
            for v in list(_neigh(cur, u, alive)):
                if v not in alive:
                    continue
                if Nu <= (_neigh(cur, v, alive) | {v}):
                    alive.discard(v)
                    changed = True
                    break

        if not changed:
            break

    return len(alive), forced, lp_ok_rounds


# ------------------------------------------------------------------ gate

def validate(trials=150, seed=7):
    rng = __import__("random").Random(seed)
    bad = 0
    checked = 0
    for t in range(trials):
        if t % 2 == 0:
            n = rng.randint(4, 11)
            p = rng.uniform(0.15, 0.6)
            adj = [set() for _ in range(n)]
            for a in range(n):
                for b in range(a + 1, n):
                    if rng.random() < p:
                        adj[a].add(b)
                        adj[b].add(a)
        else:
            pts, adj = gen_lattice_udg(3, rng.uniform(0.5, 1.0), rng.uniform(1.0, 2.2),
                                       seed=rng.randrange(10 ** 6))
            n = len(adj)
            if n < 2 or n > 11:
                continue

        # tracked reduction (R5 + R1-R4) returning the surviving set
        alive = set(range(n))
        cur = {v: set(adj[v]) for v in range(n)}
        forced = 0
        for _ in range(60):
            changed = False
            if len(alive) > 1:
                excl, half_ok = lp_forced_exclude(adj, alive)
                if half_ok and excl:
                    for v in excl:
                        alive.discard(v)
                    changed = True
            for v in list(alive):
                if v not in alive:
                    continue
                if not _neigh(cur, v, alive):
                    forced += 1; alive.discard(v); changed = True
            for v in list(alive):
                if v not in alive:
                    continue
                nb = _neigh(cur, v, alive)
                if len(nb) == 1:
                    forced += 1
                    for w in list(nb): alive.discard(w)
                    alive.discard(v); changed = True
            for v in list(alive):
                if v not in alive:
                    continue
                nb = _neigh(cur, v, alive)
                if not nb:
                    continue
                nbl = list(nb)
                if all((y in cur[x]) for x, y in itertools.combinations(nbl, 2)):
                    forced += 1
                    for w in nbl: alive.discard(w)
                    alive.discard(v); changed = True
            for u in list(alive):
                if u not in alive:
                    continue
                Nu = _neigh(cur, u, alive) | {u}
                for v in list(_neigh(cur, u, alive)):
                    if v not in alive:
                        continue
                    if Nu <= (_neigh(cur, v, alive) | {v}):
                        alive.discard(v); changed = True; break
            if not changed:
                break

        keep = sorted(alive)
        idx = {v: i for i, v in enumerate(keep)}
        kadj = [set() for _ in keep]
        for v in keep:
            for w in adj[v]:
                if w in idx:
                    kadj[idx[v]].add(idx[w])
        lhs = forced + mis_bruteforce(kadj, len(keep))
        rhs = mis_bruteforce(adj, n)
        checked += 1
        if lhs != rhs:
            bad += 1
            if bad <= 3:
                print(f"  FAIL n={n} forced={forced} kernel={len(keep)} got={lhs} want={rhs}")
    print(f"[validate+LP] checked {checked} graphs, {bad} mismatch(es)")
    return bad == 0


def sweep(use_lp=True, out_json=None):
    rows = []
    print(f"{'instance':<20} {'N':>5} {'xi_R1-4':>8} {'xi_R1-5':>8} {'gain':>7} {'kernelL':>8}")
    base = {}
    if use_lp:
        # reuse the already-measured R1-R4 numbers for comparison
        p = Path(__file__).resolve().parent.parent / "data" / "pilot_sweep.json"
        if p.exists():
            for r in json.loads(p.read_text(encoding="utf-8")):
                base[(r["L"], r["rho"], r["Rb"])] = r["xi_del"]
    for L in (20, 30):
        for rho in (0.7, 0.9, 1.0):
            for Rb in (1.5, 2.0, 2.5, 3.0, 4.0):
                pts, adj = gen_lattice_udg(L, rho, Rb, seed=1234)
                n = len(pts)
                if n == 0:
                    continue
                ks, forced, lp_rounds = reduce_with_lp(adj, n, use_lp=use_lp)
                xi_new = 1.0 - ks / n
                xi_old = base.get((L, rho, Rb))
                rows.append(dict(L=L, rho=rho, Rb=Rb, N=n, xi_lp=xi_new,
                                 xi_r14=xi_old, kernel=ks, lp_rounds=lp_rounds))
                old_s = f"{xi_old:.3f}" if xi_old is not None else "   -  "
                gain = (xi_new - xi_old) if xi_old is not None else float("nan")
                print(f"L{L} rho{rho} Rb{Rb:<4} {n:>5} {old_s:>8} {xi_new:>8.3f} "
                      f"{gain:>7.3f} {ks:>8}")
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nwrote {out_json}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--out", default="mwis-reduction/data/pilot_sweep_lp.json")
    a = ap.parse_args()
    if not (a.validate or a.sweep):
        a.validate = a.sweep = True
    t0 = time.time()
    if a.validate:
        if not validate():
            print("ABORT: R5 failed the correctness gate; numbers would be untrustworthy.")
            raise SystemExit(1)
    if a.sweep:
        sweep(out_json=a.out)
    print(f"\nelapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

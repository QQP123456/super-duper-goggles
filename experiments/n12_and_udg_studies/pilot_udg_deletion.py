#!/usr/bin/env python
"""Pilot: deletion-only (UDG-preserving) reduction of MWIS on Rydberg lattice UDGs.

WHY THIS EXISTS
---------------
The whole research dichotomy hinges on xi_deletion = "how much can you reduce when
you may ONLY delete vertices" (deleting vertices keeps the induced subgraph a UDG,
so embedding cost stays exactly zero).  Currently xi_deletion is known only as a
LOWER BOUND from 4 weak rules (E2: 0.007-0.057) against xi_full ~= 0.19-0.31.
This script re-measures it with a rigorously-derived rule set and adds the
precision (lambda) sweep that the kernelization literature says is the pivot.

CORRECTNESS GATE (--validate)
-----------------------------
Every rule here is a PURE DELETION / forced-assignment.  Being deletion-only, all
of them preserve UDG-ness automatically.  But being deletion-only is not enough:
a rule must also preserve the OPTIMUM.  So before trusting any number, we
brute-force the MIS of many small random graphs (general AND lattice UDG) and
assert  chosen + MIS(kernel) == MIS(original).  Only rules that pass are used.

RULES USED (all derived, none from memory-of-a-formula)
-------------------------------------------------------
  R1 isolated           deg(v)==0                       -> take v
  R2 degree-1           N(v)={u}                        -> take u
  R3 simplicial         N(v) is a clique                -> take v
  R4 domination         N[u] subset of N[v] (u,v adj)   -> delete v

R4 proof sketch: if N[u] ⊆ N[v], take any max IS I with v ∈ I. Then u ∉ I and
N(v) ∩ I = ∅. Let I' = (I \\ {v}) ∪ {u}. All neighbours of u lie in {v} ∪ N(v)
(since N(u) ⊆ N[u] ⊆ N[v]); v ∉ I' and N(v) ∩ I = ∅, so I' is independent and
|I'| = |I|.  Hence some max IS avoids v  ->  safe to delete v.

DELIBERATELY EXCLUDED
---------------------
  * folding / struction / uncontraction: they CREATE OR MERGE vertices, which is
    exactly what breaks UDG-ness.  (E2 also found folding contributes ~nothing.)
  * "unconfined": strongest practical rule, but we are not confident of its exact
    definition from memory, and a subtly-wrong version would silently INFLATE
    xi_deletion -- the one number this pilot exists to measure honestly.  Left out
    rather than guessed; so every xi_deletion here is still a LOWER BOUND.

USAGE
  python exp/pilot_udg_deletion.py --validate
  python exp/pilot_udg_deletion.py --sweep
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

# ----------------------------------------------------------------------------- gen

def gen_lattice_udg(L: int, rho: float, Rb: float, seed: int = 0):
    """L x L lattice of spacing 1; each site occupied w.p. rho; edge iff dist <= Rb."""
    rng = random.Random(seed)
    pts = [(i, j) for i in range(L) for j in range(L) if rng.random() < rho]
    n = len(pts)
    adj = [set() for _ in range(n)]
    Rb2 = Rb * Rb
    for a in range(n):
        xa, ya = pts[a]
        for b in range(a + 1, n):
            dx = xa - pts[b][0]
            dy = ya - pts[b][1]
            if dx * dx + dy * dy <= Rb2:
                adj[a].add(b)
                adj[b].add(a)
    return pts, adj


def min_pair_dist(pts):
    if len(pts) < 2:
        return float("nan")
    best = float("inf")
    for a, b in itertools.combinations(pts, 2):
        d = math.dist(a, b)
        if d < best:
            best = d
    return best


def max_pair_dist(pts):
    if len(pts) < 2:
        return float("nan")
    best = 0.0
    for a, b in itertools.combinations(pts, 2):
        d = math.dist(a, b)
        if d > best:
            best = d
    return best


# ------------------------------------------------------------------- reduction

def _neigh(cur, v, alive):
    return cur[v] & alive


def reduce_deletion_only(adj, n, max_rounds=200):
    """Iterate R1..R4 to a fixpoint.  Returns (kernel_size, forced_taken)."""
    alive = set(range(n))
    cur = {v: set(adj[v]) for v in range(n)}
    forced = 0

    for _ in range(max_rounds):
        changed = False

        # R1 isolated -> take
        for v in list(alive):
            if v not in alive:      # may already have been taken earlier in this round
                continue
            if not _neigh(cur, v, alive):
                forced += 1
                alive.discard(v)
                changed = True

        # R2 degree-1 -> take v itself (NOT its neighbour).
        # Proof: let I be a max IS. If v in I done. If v not in I and u in I, then
        # (I \ {u}) u {v} is independent because u is v's ONLY neighbour. If neither
        # is in I then I u {v} is larger, contradicting maximality. Hence some max IS
        # contains v. (Counterexample to the reversed rule: star K_{1,3} -- its MIS is
        # the 3 leaves, and does NOT contain the centre.)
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
        alive_l = list(alive)
        for u in alive_l:
            if u not in alive:
                continue
            Nu_closed = _neigh(cur, u, alive) | {u}
            for v in _neigh(cur, u, alive):
                if v not in alive:
                    continue
                Nv_closed = _neigh(cur, v, alive) | {v}
                if Nu_closed <= Nv_closed:
                    alive.discard(v)
                    changed = True
                    break

        if not changed:
            break

    return len(alive), forced


# ------------------------------------------------------------ brute-force MIS

def mis_bruteforce(adj, n):
    """Exact MIS size for small n, via branch on lowest-index vertex."""
    nb = []
    for v in range(n):
        m = 1 << v  # closed neighbourhood: v plus its neighbours
        for w in adj[v]:
            m |= 1 << w
        nb.append(m)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def go(mask):
        if mask == 0:
            return 0
        v = (mask & -mask).bit_length() - 1
        # exclude v
        best = go(mask & ~(1 << v))
        # include v
        best = max(best, 1 + go(mask & ~nb[v]))
        return best

    return go((1 << n) - 1)


def kernel_adj(adj, n, alive_keep):
    keep = sorted(alive_keep)
    idx = {v: i for i, v in enumerate(keep)}
    kadj = [set() for _ in keep]
    for v in keep:
        for w in adj[v]:
            if w in idx:
                kadj[idx[v]].add(idx[w])
    return kadj, len(keep)


# ----------------------------------------------------------------- validate

def validate(trials=400, seed=0):
    """Assert every rule preserves the optimum, on general AND UDG small graphs."""
    rng = random.Random(seed)
    bad = 0
    checked = 0
    for t in range(trials):
        n = rng.randint(4, 13)
        if t % 2 == 0:
            # general random graph
            p = rng.uniform(0.15, 0.6)
            adj = [set() for _ in range(n)]
            for a in range(n):
                for b in range(a + 1, n):
                    if rng.random() < p:
                        adj[a].add(b)
                        adj[b].add(a)
        else:
            pts, adj = gen_lattice_udg(4, rng.uniform(0.4, 1.0), rng.uniform(1.0, 2.5), seed=rng.randrange(10**6))
            if len(pts) > 14:  # keep brute force cheap
                pts, adj = gen_lattice_udg(3, 1.0, 1.5, seed=rng.randrange(10**6))
            n = len(adj)
            if n > 14 or n < 2:
                continue

        # replicate reduction but track the surviving set
        alive, forced = _reduce_tracked(adj, n)
        kadj, kn = kernel_adj(adj, n, alive)
        lhs = forced + mis_bruteforce(kadj, kn)
        rhs = mis_bruteforce(adj, n)
        checked += 1
        if lhs != rhs:
            bad += 1
            if bad <= 3:
                print(f"  FAIL n={n} forced={forced} kernel={kn} got={lhs} want={rhs} adj={[sorted(s) for s in adj]}")

    print(f"[validate] checked {checked} graphs, {bad} mismatch(es)")
    return bad == 0


def _reduce_tracked(adj, n, max_rounds=200):
    alive = set(range(n))
    cur = {v: set(adj[v]) for v in range(n)}
    forced = 0
    for _ in range(max_rounds):
        changed = False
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
                forced += 1                       # take v (degree-1), not its neighbour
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
            for v in _neigh(cur, u, alive):
                if v not in alive:
                    continue
                if Nu <= (_neigh(cur, v, alive) | {v}):
                    alive.discard(v); changed = True; break
        if not changed:
            break
    return alive, forced


# --------------------------------------------------------------------- sweep

def sweep(out_json: Path | None = None):
    rows = []
    print(f"{'instance':<20} {'N':>5} {'edges':>6} {'xi_del':>8} {'kernel':>7} "
          f"{'a/Rb':>6} {'dmin':>6} {'dmax':>7} {'dmin/Rb':>8}")
    for L in (20, 30):
        for rho in (0.7, 0.9, 1.0):
            for Rb in (1.5, 2.0, 2.5, 3.0, 4.0):
                pts, adj = gen_lattice_udg(L, rho, Rb, seed=1234)
                n = len(pts)
                if n == 0:
                    continue
                edges = sum(len(s) for s in adj) // 2
                ks, forced = reduce_deletion_only(adj, n)
                xi = 1.0 - ks / n
                dmin = min_pair_dist(pts)
                dmax = max_pair_dist(pts)
                r = dict(L=L, rho=rho, Rb=Rb, N=n, edges=edges, xi_del=xi,
                         kernel=ks, a_over_Rb=1.0 / Rb, dmin=dmin, dmax=dmax,
                         dmin_over_Rb=dmin / Rb)
                rows.append(r)
                print(f"L{L} rho{rho} Rb{Rb:<4} {n:>5} {edges:>6} {xi:>8.3f} {ks:>7} "
                      f"{1.0/Rb:>6.3f} {dmin:>6.3f} {dmax:>7.2f} {dmin/Rb:>8.3f}")
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nwrote {out_json}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if not (a.validate or a.sweep):
        a.validate = a.sweep = True
    t0 = time.time()
    if a.validate:
        ok = validate()
        if not ok:
            print("ABORT: rule set failed the correctness gate; numbers would be untrustworthy.")
            raise SystemExit(1)
    if a.sweep:
        sweep(Path(a.out) if a.out else None)
    print(f"\nelapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

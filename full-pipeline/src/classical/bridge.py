#!/usr/bin/env python
"""UDG bridge: complete-rule reduction -> external kernel solution -> lift.

Windows now uses bin/reduce_and_lift.exe directly (no Linux/WSL needed).
--backend wsl is an explicit legacy option; auto never falls back to it on Windows.

The heavy lifting is done by the *unmodified upstream entry point*
`reduce_and_lift` (vendored copy under ``vendor/learnandreduce-udg``).  That
binary keeps the complete reduction log (weight transfers, folds, conditional
restores) in memory and can only lift inside the same process.  This script
therefore does NOT try to serialize that recovery state.  Instead it:

1. starts the Windows-native ``reduce_and_lift`` in a run directory (or WSL
   when explicitly selected),
2. waits for the atomic ``<kernel>.ready.json`` marker written right after the
   kernel graph / mapping / metadata files are complete,
3. exports the kernel graph (plus a coordinates subset) for an *external* MPS
   process, and waits for that process to drop a 0/1 vector at a known path,
4. validates the vector against the kernel graph, feeds its path to the still
   running child, and lets the child lift with its live recovery stack,
5. independently re-validates the lifted solution against the original graph
   (independence + offset/kernel weight identity).

Usage (Windows, from Git Bash or cmd):

    python bridge.py run --graph D:/path/inst.metis --out-dir D:/.../runs/r1 \
        --solution-file D:/.../runs/r1/kernel_solution.txt --wait-seconds 3600

An external solver writes one 0/1 per kernel vertex to ``--solution-file``
(atomically: write *.tmp then rename).  With an empty kernel no solution file
is needed; the child lifts immediately.

Limitations (stated on purpose):
* The recovery stack is NOT serialized.  If this controller or the child dies
  before lift, the kernel must be re-reduced from scratch.  Mapping/offset
  files are not a substitute.
* An external MPS solution is only a *feasible* solution.  It is reported with
  ``original_optimality_proven: false`` unless no such claim is made.
* Inputs are expected to be (weighted) METIS graphs; UDG verification needs the
  coordinates emitted by the generator / delivery CSV.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

BRIDGE_VERSION = "0.1.0"
HERE = Path(__file__).resolve().parent
KDTREE_AUTO_MIN_VERTICES = 1000

try:
    from geometry import SpatialIndex, scipy_available, scipy_present
except Exception:  # optional helper; bridge still works pairwise
    SpatialIndex = None

    def scipy_available():
        return False

    def scipy_present():
        return False

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INVALID_SOLUTION = 3
EXIT_WAIT_TIMEOUT = 4
EXIT_REDUCE_FAILED = 5
EXIT_LIFT_FAILED = 6
EXIT_CANCELLED = 130


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def win_to_wsl(path: Path | str) -> str:
    """Convert an absolute Windows path to its /mnt/<drive>/... WSL path."""
    s = str(path)
    if s.startswith("/"):
        return s
    s = os.path.abspath(s)
    drive, tail = os.path.splitdrive(s)
    tail = tail.replace("\\", "/")
    if drive:
        return "/mnt/" + drive[0].lower() + tail
    raise ValueError(f"cannot convert to a WSL path: {path!r}")


def wsl_exe_path() -> str:
    return win_to_wsl(HERE / "build-wsl" / "reduce_and_lift")


class Logger:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a", encoding="utf-8")
        self.closed = False

    def __call__(self, msg: str):
        line = f"[{now_iso()}] {msg}"
        print(line)
        if not self.closed:
            self.fh.write(line + "\n")
            self.fh.flush()

    def close(self):
        if not self.closed:
            self.fh.close()
            self.closed = True


# --------------------------------------------------------------------------
# METIS / coordinates / solution parsing
# --------------------------------------------------------------------------

@dataclass
class MetisGraph:
    n: int
    declared_m: int
    fmt: int
    weights: list[int] = field(default_factory=list)
    adj: list[set[int]] = field(default_factory=list)

    @property
    def m(self) -> int:
        return sum(len(a) for a in self.adj) // 2

    def to_lines(self) -> list[str]:
        lines = [f"{self.n} {self.m} 10"]
        for i in range(self.n):
            nb = " ".join(str(j + 1) for j in sorted(self.adj[i]))
            lines.append((str(self.weights[i]) + (" " + nb if nb else "")).strip())
        return lines


def read_metis(path: Path) -> MetisGraph:
    """Read a weighted METIS graph (fmt 0/1/10/11), one vertex line each."""
    raw = [ln.rstrip("\n") for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = []
    for ln in raw:
        s = ln.strip()
        if s.startswith("%") or s.startswith("#") or (not s and not lines):
            continue
        lines.append(s)
    if not lines:
        raise ValueError(f"empty METIS file: {path}")
    head = lines[0].split()
    if len(head) < 2:
        raise ValueError(f"bad METIS header: {lines[0]!r}")
    n, m = int(head[0]), int(head[1])
    fmt = int(head[2]) if len(head) > 2 else 0
    read_nw = fmt in (10, 11)
    read_ew = fmt in (1, 11)
    if len(lines) - 1 != n:
        raise ValueError(f"METIS says {n} vertices but has {len(lines) - 1} vertex lines")
    weights = [1] * n
    adj = [set() for _ in range(n)]
    edge_tokens = 0
    for i in range(n):
        toks = lines[i + 1].split()
        pos = 0
        if read_nw:
            if not toks:
                raise ValueError(f"vertex {i + 1}: missing weight")
            weights[i] = int(toks[0])
            pos = 1
        while pos < len(toks):
            nbr = int(toks[pos])
            pos += 1
            if read_ew:
                pos += 1  # edge weight, ignored
            if not (1 <= nbr <= n):
                raise ValueError(f"vertex {i + 1}: neighbour {nbr} out of range")
            if nbr - 1 == i:
                raise ValueError(f"vertex {i + 1}: self loop")
            adj[i].add(nbr - 1)
            edge_tokens += 1
    if edge_tokens != 2 * m:
        raise ValueError(f"METIS edge count mismatch: header {m}, tokens {edge_tokens}")
    bad = [(i, j) for i in range(n) for j in adj[i] if i not in adj[j]]
    if bad:
        raise ValueError(f"asymmetric adjacency, e.g. {bad[0]}")
    return MetisGraph(n=n, declared_m=m, fmt=fmt, weights=weights, adj=adj)


def write_metis_like(path: Path, g: MetisGraph) -> None:
    path.write_text("\n".join(g.to_lines()) + "\n", encoding="utf-8")


@dataclass
class Coords:
    index_base: int
    x: dict[int, float]
    y: dict[int, float]
    weight: dict[int, int]

    def ordered(self, n: int) -> list[tuple[float, float, int]]:
        return [(self.x[i], self.y[i], self.weight[i]) for i in range(n)]


def _split_fields(line: str) -> list[str]:
    if "," in line:
        return [t.strip() for t in line.split(",")]
    return line.split()


def read_coords(path: Path) -> Coords:
    """Read `idx x y weight [degree]` TSV/CSV; accepts 0- or 1-based vertex ids."""
    rows = []
    index_base = 0
    header_seen = False
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("%"):
            continue
        fields = _split_fields(s)
        if not header_seen:
            low = [f.lower() for f in fields]
            if any(f.startswith("vertex") or f in ("idx", "index", "id") for f in low):
                header_seen = True
                if "vertex" in low:
                    index_base = 1
                continue
        if len(fields) < 4:
            raise ValueError(f"{path}: expected >=4 columns, got {ln!r}")
        try:
            idx = int(fields[0])
            x = float(fields[1])
            y = float(fields[2])
            w = int(float(fields[3]))
        except ValueError as exc:
            raise ValueError(f"{path}: bad row {ln!r}") from exc
        rows.append((idx, x, y, w))
    if not rows:
        raise ValueError(f"no coordinate rows in {path}")
    if index_base == 0 and min(r[0] for r in rows) == 1:
        # No header but ids start at 1: 1-based file.
        index_base = 1
    if index_base == 1 and min(r[0] for r in rows) == 0:
        index_base = 0
    x, y, w = {}, {}, {}
    for idx, xv, yv, wv in rows:
        key = idx - index_base
        if key in x:
            raise ValueError(f"{path}: duplicate vertex id {idx}")
        x[key], y[key], w[key] = xv, yv, wv
    return Coords(index_base=index_base, x=x, y=y, weight=w)


def _verify_udg_pairwise(g: MetisGraph, coords: Coords, rb: Optional[float]) -> dict:
    """Independently re-derive UDG structure from coordinates.

    Boundary rule (must match the rest of the tool, which uses ``d <= Rb``
    for an edge):

    * an **edge** is legal when ``d <= Rb``; equality is a legal threshold edge;
    * a **non-edge** is legal only when ``d > Rb``; equality is a conflict and
      is reported as ``ambiguous_pairs`` / ``verified=false``;
    * with unknown ``Rb`` the separation must be strict:
      ``max_edge < min_nonedge`` (equality is a conflict).

    1e-9 relative slack absorbs floating-point noise in coordinates but must
    not turn a boundary violation into a proof: an edge above ``Rb`` inside
    the slack band is ambiguous and fails, and a non-edge at/below the band is
    ambiguous and fails.  Only ``d == Rb`` for an edge (or a clear ``d > Rb``
    for a non-edge) passes.
    """
    if len(coords.x) != g.n:
        raise ValueError(f"coordinate rows {len(coords.x)} != graph vertices {g.n}")
    for i in range(g.n):
        if coords.weight[i] != g.weights[i]:
            raise ValueError(
                f"vertex {i}: coordinate weight {coords.weight[i]} != METIS weight {g.weights[i]}")
    rel = 1e-9
    max_edge = -1.0
    min_nonedge = float("inf")
    bad_edges = []
    bad_nonedges = []
    ambiguous = []
    rb2 = None if rb is None else rb * rb
    for i in range(g.n):
        xi, yi = coords.x[i], coords.y[i]
        for j in range(i + 1, g.n):
            dx = xi - coords.x[j]
            dy = yi - coords.y[j]
            d2 = dx * dx + dy * dy
            is_edge = j in g.adj[i]
            if is_edge:
                max_edge = max(max_edge, d2)
                if rb2 is not None:
                    if d2 > rb2 * (1 + rel):
                        bad_edges.append((i, j, d2))
                    elif d2 > rb2:
                        # d > Rb but inside the numerical slack band: the
                        # edge is not strictly legal (edge iff d <= Rb) and
                        # must not be accepted as proof.  Exact d == Rb is
                        # handled above and remains legal.
                        ambiguous.append((i, j, d2))
            else:
                min_nonedge = min(min_nonedge, d2)
                if rb2 is not None:
                    if d2 < rb2 * (1 - rel):
                        bad_nonedges.append((i, j, d2))
                    elif d2 <= rb2 * (1 + rel):
                        # d == Rb (up to numerical noise): an edge and a
                        # non-edge at the same distance cannot both be valid.
                        ambiguous.append((i, j, d2))
    info = {
        "checked_pairs": g.n * (g.n - 1) // 2,
        "max_edge_distance": None if max_edge < 0 else max_edge ** 0.5,
        "min_nonedges_distance": None if min_nonedge == float("inf") else min_nonedge ** 0.5,
        "rb": rb,
        "method": "rb_threshold" if rb is not None else "separation_only",
        "bad_edges": len(bad_edges),
        "bad_nonedges": len(bad_nonedges),
        "ambiguous_pairs": len(ambiguous),
        "boundary_rule": "edge iff d <= Rb; non-edge iff d > Rb; equality is a conflict",
    }
    if rb is not None:
        info["verified"] = not bad_edges and not bad_nonedges and not ambiguous
    elif max_edge < 0 or min_nonedge == float("inf"):
        info["verified"] = True  # all or no edges: still a UDG for some radius
        info["note"] = "degenerate graph; separation test vacuous"
    else:
        info["verified"] = max_edge < min_nonedge
        if not info["verified"]:
            info["conflict"] = "max_edge >= min_nonedge (strict separation required)"
    return info


def _verify_udg_kdtree(g: MetisGraph, coords: Coords, rb: float,
                        rel: float = 1e-9,
                        requested_backend: str = "kdtree") -> dict:
    """Known-Rb verification with cKDTree candidate pairs + exact extrema.

    - edges are scanned once (O(m)) for max_edge and bad/ambiguous edges;
    - cKDTree query_pairs covers the Rb tolerance band for non-edge checks;
    - min_nonedge is exact: each vertex queries k=degree+2 nearest points,
      which necessarily contains its nearest non-neighbour; distances are
      recomputed from the original coordinates.
    No full pairwise scan is performed.
    """
    if g.n < 2:
        info = _verify_udg_pairwise(g, coords, rb)
        info.update(backend="pairwise_degenerate", requested_backend=requested_backend,
                    stats_complete=True)
        return info
    points = [(coords.x[i], coords.y[i]) for i in range(g.n)]
    try:
        tree = SpatialIndex(points)
        r_query = math.nextafter(math.sqrt(rb * rb * (1 + rel)), math.inf)
        pairs = tree.query_pairs(r_query)
    except Exception as exc:  # SciPy missing/broken: fall back, never claim KDTree
        info = _verify_udg_pairwise(g, coords, rb)
        info.update(backend="pairwise_fallback", requested_backend=requested_backend,
                    kdtree_available=False, kdtree_error=str(exc),
                    stats_complete=True)
        return info

    rb2 = rb * rb
    max_edge = -1.0
    min_nonedge = float("inf")
    bad_edges = []
    bad_nonedges = []
    ambiguous = []

    # Edges: exact scan, no pairwise all-pairs.
    for i in range(g.n):
        xi, yi = coords.x[i], coords.y[i]
        for j in g.adj[i]:
            if j <= i:
                continue
            dx = xi - coords.x[j]
            dy = yi - coords.y[j]
            d2 = dx * dx + dy * dy
            max_edge = max(max_edge, d2)
            if d2 > rb2 * (1 + rel):
                bad_edges.append((i, j, d2))
            elif d2 > rb2:
                ambiguous.append((i, j, d2))

    # Candidate band from the tree: only non-edges need checking.
    for i, j in pairs:
        if j in g.adj[i]:
            continue
        dx = coords.x[i] - coords.x[j]
        dy = coords.y[i] - coords.y[j]
        d2 = dx * dx + dy * dy
        if d2 < rb2 * (1 - rel):
            bad_nonedges.append((i, j, d2))
        elif d2 <= rb2 * (1 + rel):
            ambiguous.append((i, j, d2))

    # Exact min non-edge: k = degree + 2 includes self + all neighbours + at
    # least one non-neighbour.  Recompute d2 with original coordinates.
    knn_checks = 0
    for i in range(g.n):
        k = min(g.n, len(g.adj[i]) + 2)
        if k <= 1:
            continue
        for j in tree.knn(i, k):
            knn_checks += 1
            if j == i or j in g.adj[i]:
                continue
            dx = coords.x[i] - coords.x[j]
            dy = coords.y[i] - coords.y[j]
            min_nonedge = min(min_nonedge, dx * dx + dy * dy)

    info = {
        "checked_pairs": len(pairs) + knn_checks,
        "checked_pairs_mode": "kdtree_band_plus_knn_plus_edges",
        "max_edge_distance": None if max_edge < 0 else max_edge ** 0.5,
        "min_nonedges_distance": None if min_nonedge == float("inf") else min_nonedge ** 0.5,
        "rb": rb,
        "method": "rb_threshold",
        "bad_edges": len(bad_edges),
        "bad_nonedges": len(bad_nonedges),
        "ambiguous_pairs": len(ambiguous),
        "boundary_rule": "edge iff d <= Rb; non-edge iff d > Rb; equality is a conflict",
        "backend": "kdtree",
        "requested_backend": requested_backend,
        "stats_complete": True,
        "kdtree_available": True,
    }
    info["verified"] = not bad_edges and not bad_nonedges and not ambiguous
    if max_edge < 0 or min_nonedge == float("inf"):
        info["note"] = "degenerate graph; separation test vacuous"
    return info


def verify_udg(g: MetisGraph, coords: Coords, rb: Optional[float],
               backend: str = "auto") -> dict:
    """Verify UDG structure; ``backend`` is auto/pairwise/kdtree.

    ``auto`` uses KDTree only for large graphs with known Rb and available
    SciPy; unknown Rb always uses the original pairwise path (needed for exact
    max_edge/min_nonedge separation).  KDTree results carry complete extrema
    and explicit backend fields; no partial statistics are mixed.
    """
    if rb is not None and (not math.isfinite(rb) or rb <= 0):
        raise ValueError("UDG threshold must be finite and positive")
    if len(coords.x) != g.n or any(i not in coords.x or i not in coords.y or i not in coords.weight for i in range(g.n)):
        raise ValueError("coordinate rows/indices do not match graph")
    if any(not math.isfinite(coords.x[i]) or not math.isfinite(coords.y[i]) for i in range(g.n)):
        raise ValueError("coordinates must be finite")
    if any(coords.weight[i] != g.weights[i] for i in range(g.n)):
        raise ValueError("coordinate weights do not match graph")
    if backend not in ("auto", "pairwise", "kdtree"):
        raise ValueError(f"unknown spatial backend: {backend!r}")
    if rb is None:
        info = _verify_udg_pairwise(g, coords, rb)
        info.update(backend="pairwise", requested_backend=backend,
                    stats_complete=True, kdtree_available=scipy_present())
        if backend == "kdtree":
            info["note"] = "rb unknown; pairwise required for separation extrema"
        return info
    use_tree = (backend == "kdtree" or
                (backend == "auto" and g.n >= KDTREE_AUTO_MIN_VERTICES
                 and scipy_available()))
    if use_tree:
        return _verify_udg_kdtree(g, coords, rb, requested_backend=backend)
    info = _verify_udg_pairwise(g, coords, rb)
    info.update(backend="pairwise", requested_backend=backend,
                stats_complete=True, kdtree_available=scipy_present())
    return info


def read_mapping(path: Path) -> list[int]:
    """Read `<kernel>.mapping.csv` (1-based both columns) -> 0-based originals."""
    rows = []
    header = False
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        if not header:
            low = s.lower()
            if "kernel" in low or "original" in low:
                header = True
                continue
        a, b = s.replace(",", " ").split()[:2]
        rows.append(int(b) - 1)
    return rows


def verify_kernel_induced(orig: MetisGraph, kernel: MetisGraph, mapping: list[int]) -> dict:
    if len(mapping) != kernel.n:
        raise ValueError(f"mapping rows {len(mapping)} != kernel vertices {kernel.n}")
    if len(set(mapping)) != len(mapping):
        raise ValueError("mapping contains duplicate original vertices")
    if any(not (0 <= v < orig.n) for v in mapping):
        raise ValueError("mapping points outside the original graph")
    missing = 0
    extra = 0
    # every kernel edge must exist in the original graph
    for i in range(kernel.n):
        for j in kernel.adj[i]:
            if j <= i:
                continue
            if mapping[j] not in orig.adj[mapping[i]]:
                missing += 1
    # every original edge between mapped vertices must appear in the kernel
    pos = {v: i for i, v in enumerate(mapping)}
    for i in range(kernel.n):
        for oj in orig.adj[mapping[i]]:
            k = pos.get(oj)
            if k is not None and k not in kernel.adj[i]:
                extra += 1
    return {
        "mapping_size": len(mapping),
        "kernel_vertices": kernel.n,
        "kernel_edges": kernel.m,
        "edges_missing_from_original": missing,
        "induced_edges_missing_from_kernel": extra // 2,
        "verified": missing == 0 and extra == 0,
    }


def kernel_coords_rows(coords: Coords, mapping: list[int]) -> list[str]:
    lines = ["# kernel_vertex\toriginal_vertex\tx\ty\toriginal_weight"]
    for i, v in enumerate(mapping):
        lines.append(f"{i}\t{v}\t{coords.x[v]:.9f}\t{coords.y[v]:.9f}\t{coords.weight[v]}")
    return lines


def verify_kernel_coords(orig: MetisGraph, kernel: MetisGraph, mapping: list[int],
                         orig_coords: Coords, rb: Optional[float],
                         path: Path) -> dict:
    """Re-read ``kernel.coords.tsv`` and prove it is the mapped coordinate subset.

    The check is deliberately independent of how the file was written:
    row order, original-vertex mapping, inherited coordinates, original
    weights, and the UDG edge set re-derived from the kernel coordinates.
    """
    if kernel.n == 0:
        return {"verified": True, "empty_kernel": True, "vertices": 0, "edges": 0}
    if not path.is_file():
        raise ValueError(f"kernel coordinates missing: {path}")
    rows = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("%"):
            continue
        fields = _split_fields(s)
        if len(fields) < 5:
            raise ValueError(f"{path}: expected 5 columns, got {ln!r}")
        try:
            kv = int(fields[0])
            ov = int(fields[1])
            x = float(fields[2])
            y = float(fields[3])
            w = int(float(fields[4]))
        except ValueError as exc:
            raise ValueError(f"{path}: bad row {ln!r}") from exc
        rows.append((kv, ov, x, y, w))
    if len(rows) != kernel.n:
        raise ValueError(f"{path}: {len(rows)} coordinate rows != {kernel.n} kernel vertices")

    max_diff = 0.0
    weight_mismatch = 0
    for i, (kv, ov, x, y, w) in enumerate(rows):
        if kv != i:
            raise ValueError(f"{path}: row {i} has kernel_vertex {kv}, expected {i}")
        if ov != mapping[i]:
            raise ValueError(f"{path}: row {i} maps to original {ov}, expected {mapping[i]}")
        max_diff = max(max_diff, abs(x - orig_coords.x[ov]), abs(y - orig_coords.y[ov]))
        if w != orig.weights[ov]:
            weight_mismatch += 1
    info = {
        "vertices": kernel.n,
        "edges": kernel.m,
        "coordinate_max_abs_diff": max_diff,
        "weight_mismatches": weight_mismatch,
    }
    if max_diff > 1e-8 or weight_mismatch:
        info["verified"] = False
        return info
    kcoords = Coords(
        index_base=0,
        x={i: rows[i][2] for i in range(kernel.n)},
        y={i: rows[i][3] for i in range(kernel.n)},
        weight={i: kernel.weights[i] for i in range(kernel.n)},
    )
    info["udg"] = verify_udg(kernel, kcoords, rb)
    info["verified"] = bool(info["udg"]["verified"])
    return info


def parse_solution(path: Path, fmt: str, n: int, indices_base: int = 0) -> list[int]:
    tokens = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("%"):
            continue
        for tok in s.replace(",", " ").split():
            tokens.append(tok)
    if fmt == "vector":
        vec = []
        for tok in tokens:
            if tok not in ("0", "1"):
                raise ValueError(f"solution vector must contain only 0/1, got {tok!r}")
            vec.append(int(tok))
        if len(vec) != n:
            raise ValueError(f"solution vector has {len(vec)} entries, kernel needs {n}")
        return vec
    # indices -> vector
    vec = [0] * n
    seen = set()
    for tok in tokens:
        idx = int(tok)
        key = idx - indices_base
        if not (0 <= key < n):
            raise ValueError(f"index {idx} out of range for {n} kernel vertices (base {indices_base})")
        if key in seen:
            raise ValueError(f"duplicate index {idx}")
        seen.add(key)
        vec[key] = 1
    return vec


def write_vector(path: Path, vec: list[int]) -> None:
    path.write_text("\n".join(str(v) for v in vec) + "\n", encoding="utf-8")


def check_independent(adj: list[set[int]], vec: list[int]) -> list[tuple[int, int]]:
    selected = [i for i, v in enumerate(vec) if v]
    bad = []
    for i in selected:
        for j in adj[i]:
            if j > i and vec[j]:
                bad.append((i, j))
    return bad


# --------------------------------------------------------------------------
# WSL process control
# --------------------------------------------------------------------------

class Child:
    def __init__(self, cmd: list[str], cwd: Path, log_path: Path, logger: Logger,
                 env: Optional[dict] = None, encoding: str = "utf-8"):
        self.logger = logger
        self.log_path = log_path
        self.lines: list[str] = []
        self.prompt_seen = threading.Event()
        creationflags = 0
        if os.name == "nt":
            creationflags = 0x00000200  # CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding=encoding,
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
            env=env,
        )
        self.fh = open(log_path, "a", encoding="utf-8")
        self.threads = [
            threading.Thread(target=self._pump, args=(self.proc.stdout, "OUT"), daemon=True),
            threading.Thread(target=self._pump, args=(self.proc.stderr, "ERR"), daemon=True),
        ]
        for t in self.threads:
            t.start()

    def _pump(self, stream, tag: str):
        try:
            for line in stream:
                line = line.rstrip("\n")
                self.fh.write(f"{tag} {line}\n")
                self.fh.flush()
                self.lines.append(f"{tag} {line}")
                if len(self.lines) > 400:
                    del self.lines[:100]
                if "Please give the path to a solution" in line:
                    self.prompt_seen.set()
        except Exception:
            pass

    def alive(self) -> bool:
        return self.proc.poll() is None

    def feed(self, wsl_solution_path: str):
        assert self.proc.stdin is not None
        self.proc.stdin.write(wsl_solution_path + "\n")
        self.proc.stdin.flush()
        self.proc.stdin.close()

    def close_stdin(self):
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except Exception:
            pass

    def wait(self, timeout: float) -> Optional[int]:
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def terminate(self):
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            if self.wait(5) is None:
                try:
                    self.proc.kill()
                except Exception:
                    pass
                self.wait(5)
        self.close_stdin()

    def tail(self, k: int = 12) -> list[str]:
        return self.lines[-k:]


def run_wsl(wsl: list[str], args: list[str], timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(wsl + ["--exec"] + args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


# --------------------------------------------------------------------------
# run command
# --------------------------------------------------------------------------

SAFE_EXTRA_ARGS = {
    # Same-graph ablation switches and logging only.  Everything that could
    # change the UDG guarantee, the kernel path, the solution path, the weight
    # source or the budget is intentionally absent: use the dedicated flags.
    "--disable_heavy_set",
    "--disable_heavy_set3",
    "--verbose",
    "--print_reduction_info",
}


def validate_extra_args(extra) -> list[str]:
    out = []
    for token in extra or []:
        if token not in SAFE_EXTRA_ARGS:
            raise ValueError(
                f"--extra-arg {token!r} is not on the safe allow-list "
                f"{sorted(SAFE_EXTRA_ARGS)}; critical flags cannot be overridden")
        out.append(token)
    return out


def cmd_run(a) -> int:
    try:
        safe_extra = validate_extra_args(a.extra_arg)
    except ValueError as exc:
        print(f"error: {exc}")
        return EXIT_USAGE
    graph_path = Path(a.graph).resolve()
    out_dir = Path(a.out_dir).resolve()
    if not graph_path.is_file():
        print(f"error: graph not found: {graph_path}")
        return EXIT_USAGE
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"error: --out-dir must be new or empty: {out_dir}")
        return EXIT_USAGE
    out_dir.mkdir(parents=True, exist_ok=True)
    run_start = time.time()
    logger = Logger(out_dir / "bridge.log")
    result = {
        "bridge_version": BRIDGE_VERSION,
        "started": now_iso(),
        "status": "running",
        "optimality_proven": False,
        "checks": {},
    }
    # Where the external MPS is expected to drop its 0/1 vector.  A pre-existing
    # file is treated as stale unless explicitly allowed, so an old solution can
    # never be silently lifted against a fresh kernel.
    solution_path = Path(a.solution_file).resolve() if a.solution_file \
        else (out_dir / "kernel_solution.txt")
    pre_sig = None
    if solution_path.is_file():
        st = solution_path.stat()
        pre_sig = (st.st_size, st.st_mtime_ns)
        logger(f"note: solution file already exists: {solution_path} "
               f"(will require a change unless --allow-stale-solution)")
    child: Optional[Child] = None
    try:
        # ---- freeze inputs -------------------------------------------------
        shutil.copy2(graph_path, out_dir / "input.metis")
        coords_src = None
        if a.coords:
            coords_src = Path(a.coords).resolve()
        else:
            for cand in (graph_path.with_suffix(".coords.tsv"),
                         graph_path.with_suffix(".vertices.csv")):
                if cand.is_file():
                    coords_src = cand
                    break
        coords = None
        if coords_src:
            if not coords_src.is_file():
                raise SystemExit(f"error: coords file not found: {coords_src}")
            shutil.copy2(coords_src, out_dir / "input.coords.tsv")
            coords = read_coords(out_dir / "input.coords.tsv")
        orig = read_metis(out_dir / "input.metis")
        logger(f"input: {orig.n} vertices, {orig.m} edges, weights="
               f"{'yes' if orig.fmt in (10, 11) else 'no'}")

        # ---- UDG verification from coordinates ----------------------------
        udg_info = None
        if coords is not None:
            rb = a.rb
            if rb is None:
                j = graph_path.with_suffix(".json")
                if j.is_file():
                    try:
                        rb = json.loads(j.read_text(encoding="utf-8")).get("rb")
                    except Exception:
                        rb = None
            udg_info = verify_udg(orig, coords, rb, backend=getattr(a, "spatial_backend", "auto"))
            result["checks"]["input_udg"] = udg_info
            logger(f"UDG check: verified={udg_info['verified']} "
                   f"(max_edge={udg_info['max_edge_distance']}, "
                   f"min_nonedges={udg_info['min_nonedges_distance']}, rb={rb})")
            result["udg_verified"] = bool(udg_info["verified"])
            if not udg_info["verified"]:
                result["status"] = "input_not_udg"
                result["error"] = "coordinates do not induce the given edge set"
                _finish(out_dir, result, logger)
                return EXIT_USAGE
        else:
            result["udg_verified"] = False
            result["checks"]["input_udg"] = {
                "verified": False,
                "skipped": True,
                "reason": "no coordinates supplied/found",
            }
            logger("warning: no coordinates supplied/found; UDG verification skipped")

        # ---- Engine preflight: Windows native by default ------------------
        backend = a.backend
        if backend == "auto":
            backend = "native" if os.name == "nt" else "wsl"
        path_for_engine = (lambda p: str(Path(p).resolve())) if backend == "native" else win_to_wsl
        result["backend"] = backend
        wsl = [a.wsl_exe]
        if a.distro:
            wsl += ["-d", a.distro]
        if backend == "native":
            native_exe = Path(a.exe or HERE / "reduce_and_lift.exe").resolve()
            if not native_exe.is_file():
                raise ValueError(f"Windows engine missing: {native_exe}; see scripts/build_windows.py")
            engine_exe = str(native_exe)
        else:
            engine_exe = a.exe_wsl or wsl_exe_path()
            chk = run_wsl(wsl, ["test", "-x", engine_exe])
            if chk.returncode != 0:
                raise ValueError(f"WSL engine not executable: {engine_exe}")
            chk = run_wsl(wsl, ["test", "-w", win_to_wsl(out_dir)])
            if chk.returncode != 0:
                raise ValueError("WSL cannot write the output directory")

        # ---- start the reducer (recovery stack lives here) ----------------
        kernel_prefix = out_dir / "kernel"
        lifted = out_dir / "lifted.sol"
        child_args = [
            engine_exe,
            path_for_engine(out_dir / "input.metis"),
            "--preserve_udg",
            "--udg_full_sweeps",
            "--gnn_filter=never",
            f"--time_limit={a.time_limit}",
            f"--seed={a.seed}",
            f"--kernel={path_for_engine(kernel_prefix)}",
            f"--output={path_for_engine(lifted)}",
        ]
        if not a.full_sweeps:
            child_args.remove("--udg_full_sweeps")
        child_args.extend(safe_extra)
        if backend == "native":
            engine_env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
            command = child_args
        else:
            engine_env = None
            command = wsl + ["--exec", "env", f"OMP_NUM_THREADS={a.threads}"] + child_args
        logger("starting child: " + " ".join(command))
        child = Child(command, out_dir, out_dir / "child.log", logger, env=engine_env,
                      encoding="mbcs" if backend == "native" and os.name == "nt" else "utf-8")
        t0 = time.time()
        ready_path = out_dir / "kernel.ready.json"
        reduce_timeout = a.reduce_timeout or max(120.0, a.time_limit * 10 + 60)
        while True:
            if ready_path.is_file():
                break
            if not child.alive():
                code = child.proc.returncode
                msg = f"child exited with code {code} before kernel was ready"
                logger("error: " + msg)
                result.update(status="reduce_failed", error=msg, child_exit=code,
                              child_tail=child.tail())
                _finish(out_dir, result, logger)
                return EXIT_REDUCE_FAILED
            if _cancelled(out_dir, a):
                child.terminate()
                result.update(status="cancelled", error="cancelled before kernel was ready")
                _finish(out_dir, result, logger)
                return EXIT_CANCELLED
            if time.time() - t0 > reduce_timeout:
                child.terminate()
                msg = f"reduction did not finish within {reduce_timeout:.0f}s"
                logger("error: " + msg)
                result.update(status="reduce_timeout", error=msg)
                _finish(out_dir, result, logger)
                return EXIT_REDUCE_FAILED
            time.sleep(0.2)
        reduce_secs = time.time() - t0
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        logger(f"kernel ready in {reduce_secs:.2f}s: {ready}")

        # ---- read and cross-check kernel artifacts ------------------------
        kernel = read_metis(out_dir / "kernel.kernel_graph")
        metadata = json.loads((out_dir / "kernel.metadata.json").read_text(encoding="utf-8"))
        mapping = read_mapping(out_dir / "kernel.mapping.csv")
        if ready.get("kernel_vertices") != kernel.n or metadata.get("kernel_vertices") != kernel.n:
            raise RuntimeError("kernel vertex count disagrees across ready/metadata/METIS")
        if ready.get("kernel_edges") != kernel.m:
            raise RuntimeError("kernel edge count disagrees across ready/METIS")
        if ready.get("offset") != metadata.get("offset"):
            raise RuntimeError("offset disagrees between ready marker and metadata")
        offset = int(metadata["offset"])
        result["kernel"] = {
            "vertices": kernel.n,
            "edges": kernel.m,
            "offset": offset,
            "empty": kernel.n == 0,
            "graph": "kernel.kernel_graph",
            "mapping": "kernel.mapping.csv",
            "metadata": "kernel.metadata.json",
            "reduce_seconds": round(reduce_secs, 4),
        }
        induced = verify_kernel_induced(orig, kernel, mapping)
        result["checks"]["kernel_induced"] = induced
        logger(f"kernel induced-subgraph check: {induced}")
        if not induced["verified"]:
            raise RuntimeError("kernel is not the induced subgraph on the mapped vertices")

        if coords is not None:
            kernel_coords_path = out_dir / "kernel.coords.tsv"
            kernel_coords_path.write_text(
                "\n".join(kernel_coords_rows(coords, mapping)) + "\n", encoding="utf-8")
            kc = verify_kernel_coords(orig, kernel, mapping, coords, rb,
                                      kernel_coords_path)
            result["checks"]["kernel_coords"] = kc
            logger(f"kernel coordinate/UDG check: {kc}")
            if not kc["verified"]:
                raise RuntimeError("kernel coordinates do not reproduce the kernel UDG")
        else:
            result["checks"]["kernel_coords"] = {
                "verified": False,
                "skipped": True,
                "reason": "no input coordinates",
            }

        template = out_dir / "kernel_solution.template.txt"
        template.write_text(
            f"% kernel has {kernel.n} vertices; write one 0/1 per line, "
            f"same order as kernel.kernel_graph\n", encoding="utf-8")

        result["status"] = "kernel_ready"
        result["checks"]["kernel_vector_length_required"] = kernel.n

        # ---- empty kernel: nothing external to wait for -------------------
        if kernel.n == 0:
            logger("empty kernel: child lifts immediately, no external solution needed")
            child.close_stdin()
            code = child.wait(a.lift_timeout)
            if code is None:
                child.terminate()
                raise RuntimeError(f"lift did not finish within {a.lift_timeout}s")
            if code != 0:
                raise RuntimeError(f"child failed on empty-kernel lift (exit {code}): {child.tail()}")
            result["kernel_solution"] = {"source": "empty_kernel", "selected": 0,
                                         "optimality_proven": False}
            return _validate_and_finish(out_dir, result, logger, orig, kernel, offset, run_start)

        # ---- wait for the external 0/1 vector -----------------------------
        result["kernel_solution"] = {
            "path": str(solution_path),
            "format": a.solution_format,
            "source": "external",
            "optimality_proven": False,
        }
        logger(f"waiting for external kernel solution at {solution_path} "
               f"({kernel.n} entries, format={a.solution_format})")
        deadline = None if a.wait_seconds <= 0 else time.time() + a.wait_seconds
        last_sig = None
        stable_since = None
        stale_warned = False
        vec = None
        while vec is None:
            # Every guard is at the top of the loop so no path (including the
            # stale-file and on-invalid=wait paths) can bypass timeout/cancel.
            if not child.alive():
                code = child.proc.returncode
                raise RuntimeError(f"child exited (code {code}) while waiting for a solution: "
                                   f"{child.tail()}")
            if _cancelled(out_dir, a):
                child.terminate()
                result.update(status="cancelled",
                              error="cancelled while waiting for external solution")
                _finish(out_dir, result, logger)
                return EXIT_CANCELLED
            if deadline is not None and time.time() >= deadline:
                child.terminate()
                msg = (f"timed out after {a.wait_seconds}s waiting for {solution_path}")
                logger("error: " + msg)
                result.update(status="timeout_waiting_solution", error=msg)
                _finish(out_dir, result, logger)
                return EXIT_WAIT_TIMEOUT

            if solution_path.is_file():
                try:
                    st = solution_path.stat()
                    sig = (st.st_size, st.st_mtime_ns)
                except OSError:
                    sig = None
                if sig == pre_sig and not a.allow_stale_solution:
                    if not stale_warned:
                        logger("note: solution file is unchanged since launch; waiting for the "
                               "MPS to overwrite it (or pass --allow-stale-solution)")
                        stale_warned = True
                else:
                    now = time.time()
                    if sig != last_sig:
                        last_sig, stable_since = sig, now
                    elif stable_since is not None and (now - stable_since) * 1000 >= a.stable_ms:
                        invalid_msg = None
                        try:
                            candidate = parse_solution(solution_path, a.solution_format,
                                                       kernel.n, a.indices_base)
                            bad_pairs = check_independent(kernel.adj, candidate)
                            if bad_pairs:
                                invalid_msg = ("kernel solution is not independent; e.g. kernel "
                                               f"vertices {bad_pairs[0]} are adjacent")
                        except ValueError as exc:
                            invalid_msg = f"invalid kernel solution: {exc}"
                        if invalid_msg is None:
                            vec = candidate
                        else:
                            logger("error: " + invalid_msg)
                            result["checks"]["kernel_solution_valid"] = False
                            if a.on_invalid == "abort":
                                child.terminate()
                                result.update(status="invalid_solution", error=invalid_msg)
                                _finish(out_dir, result, logger)
                                return EXIT_INVALID_SOLUTION
                            # wait: ignore this exact content until the file changes
                            last_sig, stable_since = sig, None
            if vec is None:
                time.sleep(a.poll_seconds)

        # ---- validate, normalise, hand the path to the live child ---------
        normalized = out_dir / "kernel_solution.normalized.txt"
        write_vector(normalized, vec)
        result["kernel_solution"].update(
            selected=sum(vec),
            valid=True,
            normalized=str(normalized),
            sha256=sha256_file(normalized),
        )
        result["checks"]["kernel_solution_valid"] = True
        result["checks"]["kernel_solution_independent"] = True
        logger(f"external solution accepted: {sum(vec)}/{kernel.n} selected; feeding child")
        t_feed = time.time()
        child.feed(path_for_engine(normalized))
        code = child.wait(a.lift_timeout)
        if code is None:
            child.terminate()
            raise RuntimeError(f"lift did not finish within {a.lift_timeout}s")
        if code != 0:
            raise RuntimeError(f"child failed during lift (exit {code}): {child.tail()}")
        result["timings"] = dict(result.get("timings", {}),
                                 wait_for_solution_seconds=round(t_feed - (t0 + reduce_secs), 3))
        return _validate_and_finish(out_dir, result, logger, orig, kernel, offset, run_start)

    except KeyboardInterrupt:
        if child:
            child.terminate()
        result.update(status="cancelled", error="KeyboardInterrupt")
        _finish(out_dir, result, logger)
        return EXIT_CANCELLED
    except SystemExit as exc:
        print(exc)
        return EXIT_USAGE
    except Exception as exc:  # noqa: BLE001 - report, never traceback-only
        if child:
            child.terminate()
        logger(f"error: {exc}")
        result.update(status="failed", error=str(exc))
        if child:
            result["child_tail"] = child.tail()
        _finish(out_dir, result, logger)
        return EXIT_LIFT_FAILED


def _validate_and_finish(out_dir: Path, result, logger, orig, kernel, offset,
                         run_start: float) -> int:
    """Read the child's lifted vector and independently re-check it."""
    lifted_path = out_dir / "lifted.sol"
    if not lifted_path.is_file():
        raise RuntimeError("child reported success but lifted.sol is missing")
    vec = []
    for tok in lifted_path.read_text(encoding="utf-8").split():
        if tok not in ("0", "1"):
            raise RuntimeError(f"lifted.sol contains non 0/1 token {tok!r}")
        vec.append(int(tok))
    if len(vec) != orig.n:
        raise RuntimeError(f"lifted solution has {len(vec)} entries, original graph has {orig.n}")
    bad = check_independent(orig.adj, vec)
    if bad:
        raise RuntimeError(f"lifted solution is not independent; e.g. {bad[0]}")
    selected_orig = [i for i, v in enumerate(vec) if v]
    weight_original = sum(orig.weights[i] for i in selected_orig)

    norm = out_dir / "kernel_solution.normalized.txt"
    if result.get("kernel_solution", {}).get("source") == "empty_kernel":
        kvec = []
    else:
        if not norm.is_file():
            raise RuntimeError("kernel solution vector is missing")
        kvec = [int(t) for t in norm.read_text(encoding="utf-8").split()]
        if len(kvec) != kernel.n:
            raise RuntimeError(f"normalized kernel vector has {len(kvec)} entries, kernel {kernel.n}")
    selected_kernel = [i for i, v in enumerate(kvec) if v]
    weight_kernel = sum(kernel.weights[i] for i in selected_kernel)
    identity_rhs = offset + weight_kernel
    identity_ok = weight_original == identity_rhs

    result["lifted"] = {
        "path": "lifted.sol",
        "sha256": sha256_file(lifted_path),
        "selected": len(selected_orig),
        "kernel_vertices_selected": len(selected_kernel),
        "weight_original": weight_original,
        "offset_plus_kernel_weight": identity_rhs,
    }
    result["checks"]["lifted_independent"] = True
    result["checks"]["weight_identity"] = identity_ok
    result["timings"] = dict(result.get("timings", {}),
                             total_seconds=round(time.time() - run_start, 3))
    if not identity_ok:
        result.update(status="weight_identity_failed",
                      error=(f"lifted weight {weight_original} != offset {offset} + "
                             f"kernel weight {weight_kernel}"))
        _finish(out_dir, result, logger)
        return EXIT_LIFT_FAILED
    result["status"] = "ok"
    _finish(out_dir, result, logger)
    return EXIT_OK


def _cancelled(out_dir: Path, a) -> bool:
    if (out_dir / "CANCEL").is_file():
        return True
    return bool(a.cancel_file and Path(a.cancel_file).is_file())


def _finish(out_dir: Path, result: dict, logger: Logger):
    result["finished"] = now_iso()
    result["exit_status"] = result.get("status")
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger(f"status={result.get('status')} -> {out_dir / 'result.json'}")
    if result.get("status") == "ok":
        k = result.get("kernel", {})
        l = result.get("lifted", {})
        logger(f"kernel {k.get('vertices')} vertices, offset {k.get('offset')}; "
               f"lifted {l.get('selected')} original vertices, weight {l.get('weight_original')}")
        logger("optimality: NOT proven (external MPS solution is only reported as feasible)")
    logger.close()


# --------------------------------------------------------------------------
# verify command (independent re-check of a finished run)
# --------------------------------------------------------------------------

class CheckError(Exception):
    pass


def _strict_vector(path: Path, n: int, label: str) -> list[int]:
    """Fail-closed 0/1 vector reader: no filtering, no silent short reads."""
    if not path.is_file():
        raise CheckError(f"{label}: missing file {path.name}")
    toks = path.read_text(encoding="utf-8", errors="replace").split()
    if not toks:
        raise CheckError(f"{label}: file is empty")
    for tok in toks:
        if tok not in ("0", "1"):
            raise CheckError(f"{label}: illegal token {tok!r} (only 0/1 allowed)")
    if len(toks) != n:
        raise CheckError(f"{label}: {len(toks)} entries, expected {n}")
    return [int(t) for t in toks]


def cmd_verify(a) -> int:
    """Re-check a finished run; any missing/illegal artifact means verified=false."""
    run_dir = Path(a.run_dir).resolve()
    out = {"run_dir": str(run_dir), "checks": {}, "errors": [], "evidence": {},
           "verified": False}
    checks = out["checks"]

    def record(name, fn):
        try:
            value = fn()
            checks[name] = value
        except Exception as exc:  # noqa: BLE001 - each check fails independently
            checks[name] = False
            out["errors"].append(f"{name}: {exc}")

    try:
        orig = read_metis(run_dir / "input.metis")
        kernel = read_metis(run_dir / "kernel.kernel_graph")
        mapping = read_mapping(run_dir / "kernel.mapping.csv")
        metadata = json.loads((run_dir / "kernel.metadata.json").read_text(encoding="utf-8"))
        ready = json.loads((run_dir / "kernel.ready.json").read_text(encoding="utf-8"))
        offset = int(metadata["offset"])
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"run artifacts unreadable: {exc}")
        (run_dir / "verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
        return EXIT_LIFT_FAILED

    out["evidence"].update(
        original_vertices=orig.n, kernel_vertices=kernel.n, kernel_edges=kernel.m, offset=offset)

    def metadata_consistency():
        problems = []
        if ready.get("kernel_vertices") != kernel.n:
            problems.append("ready.kernel_vertices != kernel METIS vertices")
        if metadata.get("kernel_vertices") != kernel.n:
            problems.append("metadata.kernel_vertices != kernel METIS vertices")
        if ready.get("kernel_edges") != kernel.m:
            problems.append("ready.kernel_edges != kernel METIS edges")
        if ready.get("offset") != metadata.get("offset"):
            problems.append("ready.offset != metadata.offset")
        if ready.get("original_vertices") != orig.n:
            problems.append("ready.original_vertices != original graph vertices")
        if metadata.get("mapping_index_base") != 1:
            problems.append("mapping_index_base is not 1")
        if ready.get("preserve_udg") is not True:
            problems.append("run did not use --preserve_udg")
        if problems:
            raise CheckError("; ".join(problems))
        return {"verified": True}

    def input_udg():
        coords_path = run_dir / "input.coords.tsv"
        if not coords_path.is_file():
            raise CheckError("no input.coords.tsv; UDG cannot be verified")
        info = verify_udg(orig, read_coords(coords_path), a.rb, backend=getattr(a, "spatial_backend", "auto"))
        if not info.get("verified"):
            raise CheckError("coordinates do not induce the graph edge set")
        return info

    def kernel_induced():
        info = verify_kernel_induced(orig, kernel, mapping)
        if not info.get("verified"):
            raise CheckError("kernel is not the induced subgraph on the mapped vertices")
        return info

    def kernel_coords():
        if kernel.n == 0:
            return {"verified": True, "empty_kernel": True}
        coords_path = run_dir / "input.coords.tsv"
        if not coords_path.is_file():
            raise CheckError("no input.coords.tsv; kernel coordinates cannot be verified")
        info = verify_kernel_coords(orig, kernel, mapping, read_coords(coords_path),
                                    a.rb, run_dir / "kernel.coords.tsv")
        if not info.get("verified"):
            raise CheckError("kernel.coords.tsv does not reproduce the kernel UDG")
        return info

    def kernel_vector():
        if kernel.n == 0:
            return {"verified": True, "empty_kernel": True}
        vec = _strict_vector(run_dir / "kernel_solution.normalized.txt", kernel.n,
                             "kernel solution vector")
        if check_independent(kernel.adj, vec):
            raise CheckError("kernel solution is not an independent set")
        return {"verified": True, "selected": sum(vec)}

    def lifted_vector():
        vec = _strict_vector(run_dir / "lifted.sol", orig.n, "lifted solution")
        if check_independent(orig.adj, vec):
            raise CheckError("lifted solution is not an independent set in the original graph")
        return {"verified": True, "selected": sum(vec),
                "weight_original": sum(orig.weights[i] for i, v in enumerate(vec) if v)}

    def weight_identity():
        if kernel.n == 0:
            kvec = []
        else:
            kvec = _strict_vector(run_dir / "kernel_solution.normalized.txt", kernel.n,
                                  "kernel solution vector")
        lvec = _strict_vector(run_dir / "lifted.sol", orig.n, "lifted solution")
        wi = sum(orig.weights[i] for i, v in enumerate(lvec) if v)
        wk = sum(kernel.weights[i] for i, v in enumerate(kvec) if v)
        out["evidence"].update(weight_original=wi, offset_plus_kernel_weight=offset + wk)
        if wi != offset + wk:
            raise CheckError(f"lifted weight {wi} != offset {offset} + kernel weight {wk}")
        return {"verified": True, "lhs": wi, "rhs": offset + wk}

    record("metadata_consistency", metadata_consistency)
    record("input_udg", input_udg)
    record("kernel_induced", kernel_induced)
    record("kernel_coords", kernel_coords)
    record("kernel_solution", kernel_vector)
    record("lifted_solution", lifted_vector)
    record("weight_identity", weight_identity)

    def okval(v):
        if isinstance(v, bool):
            return v
        if isinstance(v, dict):
            return v.get("verified") is True
        return False

    out["verified"] = bool(checks) and not out["errors"] and all(okval(v) for v in checks.values())
    (run_dir / "verify.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return EXIT_OK if out["verified"] else EXIT_LIFT_FAILED


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="reduce, wait for an external 0/1 vector, lift")
    r.add_argument("--backend", choices=["auto", "native", "wsl"], default="auto",
                   help="auto uses the Windows executable on Windows; never starts WSL implicitly")
    r.add_argument("--exe", help="Windows native reduce_and_lift.exe (default bin/reduce_and_lift.exe)")
    r.add_argument("--graph", required=True, help="weighted METIS input graph")
    r.add_argument("--coords", help="coordinates TSV/CSV (default: <stem>.coords.tsv or .vertices.csv)")
    r.add_argument("--out-dir", required=True, help="new/empty run directory inside the project")
    r.add_argument("--solution-file", help="path the external MPS writes (default <out-dir>/kernel_solution.txt)")
    r.add_argument("--solution-format", choices=["vector", "indices"], default="vector")
    r.add_argument("--indices-base", type=int, choices=[0, 1], default=0)
    r.add_argument("--wait-seconds", type=float, default=3600,
                   help="max wait for the external solution; 0 = no limit")
    r.add_argument("--poll-seconds", type=float, default=0.5)
    r.add_argument("--stable-ms", type=int, default=500,
                   help="require the solution file to be unchanged this long before parsing")
    r.add_argument("--on-invalid", choices=["abort", "wait"], default="abort",
                   help="what to do with an invalid vector (abort kills the recovery stack)")
    r.add_argument("--allow-stale-solution", action="store_true",
                   help="accept a solution file that already existed before the run started")
    r.add_argument("--cancel-file",
                   help="extra sentinel file; creating it cancels the run (default: <out-dir>/CANCEL)")
    r.add_argument("--time-limit", type=float, default=5.0, help="reduction wall-clock budget")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--threads", type=int, default=2, help="OMP_NUM_THREADS for the child")
    r.add_argument("--rb", type=float, help="blockade radius for UDG verification (default: <stem>.json)")
    r.add_argument("--spatial-backend", choices=["auto", "pairwise", "kdtree"], default="auto",
                   help="UDG verification spatial backend (kdtree needs SciPy)")
    r.add_argument("--reduce-timeout", type=float, help="max seconds for the reduction stage")
    r.add_argument("--lift-timeout", type=float, default=120)
    r.add_argument("--full-sweeps", action="store_true", default=True)
    r.add_argument("--no-full-sweeps", dest="full_sweeps", action="store_false")
    r.add_argument("--extra-arg", action="append",
                   help="extra child flag, e.g. --extra-arg=--disable_heavy_set")
    r.add_argument("--exe-wsl", help="WSL path to reduce_and_lift (default build-wsl/reduce_and_lift)")
    r.add_argument("--wsl-exe", default=shutil.which("wsl.exe") or shutil.which("wsl") or "wsl.exe")
    r.add_argument("--distro", help="WSL distro name (default: the default distro)")
    r.set_defaults(func=cmd_run)

    v = sub.add_parser("verify", help="re-check an existing run directory")
    v.add_argument("--run-dir", required=True)
    v.add_argument("--rb", type=float)
    v.add_argument("--spatial-backend", choices=["auto", "pairwise", "kdtree"], default="auto")
    v.set_defaults(func=cmd_verify)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())

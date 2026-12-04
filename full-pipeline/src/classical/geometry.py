"""UDG input checks, coordinate search and optional spatial indexing."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path


DEFAULT_BUDGET_SECONDS = 2.0
DEFAULT_LEAF_COUNT = 6
_CHECK_EVERY_STEPS = 512

def _normalize_adj(adj, n):
    if len(adj) != n:
        raise ValueError(f"adjacency has {len(adj)} rows, expected n={n}")
    out = []
    for i, row in enumerate(adj):
        s = set(int(v) for v in row)
        if i in s:
            raise ValueError(f"self-loop at vertex {i}")
        if any(v < 0 or v >= n for v in s):
            raise ValueError(f"neighbor out of range at vertex {i}")
        out.append(s)
    return out


def validate_witness(adj, center, leaves):
    """Return True iff center is adjacent to all leaves and leaves are pairwise non-adjacent."""
    if len(leaves) != DEFAULT_LEAF_COUNT or len(set(leaves)) != len(leaves):
        return False
    if center in leaves:
        return False
    if any(v not in adj[center] for v in leaves):
        return False
    for i, u in enumerate(leaves):
        for v in leaves[i + 1:]:
            if v in adj[u]:
                return False
    return True


def find_induced_k16(adj, budget_seconds=DEFAULT_BUDGET_SECONDS,
                     leaf_count=DEFAULT_LEAF_COUNT):
    """Search for a center with `leaf_count` pairwise non-adjacent neighbors.

    Exact backtracking per neighborhood, with a wall-clock budget.  Returns a
    JSON-ready dict.  A found witness is independently validated before it is
    returned; a timeout or a complete miss is "unknown", never "UDG".
    """
    if budget_seconds is None:
        budget_seconds = DEFAULT_BUDGET_SECONDS
    budget_seconds = float(budget_seconds)
    start = time.monotonic()
    deadline = start + max(0.0, budget_seconds)
    steps = 0
    timed_out = False
    centers_considered = 0
    centers_completed = 0
    if budget_seconds <= 0:
        return {
            "status": "unknown", "witness": None,
            "reason": "budget_seconds <= 0; no search performed",
            "complete": False, "timed_out": True,
            "budget_seconds": budget_seconds,
            "elapsed_seconds": 0.0, "checked_vertices": 0,
            "centers_considered": 0, "steps": 0,
        }

    # First use the old checker's cheap neighborhood greedy search. A miss is
    # inconclusive: the exact bounded search below still runs with the same deadline.
    for center, neighbors in enumerate(adj):
        if time.monotonic() > deadline:
            break
        if len(neighbors) < leaf_count:
            continue
        remaining = set(neighbors)
        chosen = []
        while remaining and time.monotonic() <= deadline:
            u = min(remaining, key=lambda v: (len(adj[v] & remaining), v))
            chosen.append(u)
            remaining.difference_update(adj[u] | {u})
            if len(chosen) == leaf_count:
                if not validate_witness(adj, center, chosen):
                    raise AssertionError("invalid greedy K1,6 witness")
                return {
                    "status": "non_udg", "witness": {"center": center,
                        "leaves": sorted(chosen), "index_base": 0,
                        "why": "center adjacent to all leaves; leaves pairwise non-adjacent"},
                    "reason": "induced K1,6 found by greedy prepass",
                    "complete": True, "timed_out": False,
                    "budget_seconds": budget_seconds,
                    "elapsed_seconds": time.monotonic() - start,
                    "checked_vertices": center, "centers_considered": center + 1,
                    "steps": 0, "search_stage": "greedy",
                }

    def tick():
        nonlocal steps
        steps += 1
        if steps % _CHECK_EVERY_STEPS == 0 and time.monotonic() > deadline:
            raise TimeoutError

    for center in range(len(adj)):
        if time.monotonic() > deadline:
            timed_out = True
            break
        if len(adj[center]) < leaf_count:
            continue
        centers_considered += 1
        # Low-degree neighbors first tends to find a witness quickly; the
        # recursion is still exhaustive within the budget.
        candidates = sorted(adj[center], key=lambda v: (len(adj[v]), v))
        chosen = []

        def rec(cands):
            tick()
            if len(chosen) == leaf_count:
                return True
            if len(cands) + len(chosen) < leaf_count:
                return False
            for idx, u in enumerate(cands):
                chosen.append(u)
                nxt = [w for w in cands[idx + 1:] if w not in adj[u]]
                if rec(nxt):
                    return True
                chosen.pop()
            return False

        try:
            found = rec(candidates)
        except TimeoutError:
            timed_out = True
            break
        if found:
            leaves = sorted(chosen)
            if not validate_witness(adj, center, leaves):
                raise AssertionError("internal error: invalid K1,6 witness")
            return {
                "status": "non_udg",
                "witness": {
                    "center": center,
                    "leaves": leaves,
                    "center_degree": len(adj[center]),
                    "index_base": 0,
                    "why": "center adjacent to all leaves; leaves pairwise non-adjacent",
                },
                "reason": "induced K1,6 found; unit-disk graphs cannot contain it",
                "complete": True,
                "timed_out": False,
                "budget_seconds": budget_seconds,
                "elapsed_seconds": time.monotonic() - start,
                "checked_vertices": centers_completed,
                "centers_considered": centers_considered,
                "steps": steps,
            }
        centers_completed += 1

    elapsed = time.monotonic() - start
    if timed_out:
        reason = "budget exhausted before a witness or a complete scan"
    else:
        reason = ("no induced K1,6 found; necessary condition not violated, "
                  "so UDG is NOT proven")
    return {
        "status": "unknown",
        "witness": None,
        "reason": reason,
        "complete": not timed_out,
        "timed_out": timed_out,
        "budget_seconds": budget_seconds,
        "elapsed_seconds": elapsed,
        "checked_vertices": centers_completed,
        "centers_considered": centers_considered,
        "steps": steps,
    }


def analyze_graph(g, budget_seconds=DEFAULT_BUDGET_SECONDS):
    """Analyze a bridge.MetisGraph-like object (duck-typed, no bridge import).

    Required attributes: ``n`` (int) and ``adj`` (list of neighbor sets/lists).
    Returns a JSON-serializable dict with status ``non_udg`` or ``unknown``.
    """
    n = int(getattr(g, "n"))
    adj = _normalize_adj(getattr(g, "adj"), n)
    result = find_induced_k16(adj, budget_seconds=budget_seconds)
    result["input"] = {
        "n": n,
        "m": sum(len(a) for a in adj) // 2,
        "max_degree": max((len(a) for a in adj), default=0),
    }
    result["method"] = "greedy_then_bounded_exact_induced_k16"
    result["coords_used"] = False
    return result


def import_legacy_coords(path, graph):
    """Read the former MPS id;x;y format or generator's plain x,y CSV."""
    text = Path(path).read_text(encoding='utf-8-sig')
    rows = list(csv.reader(text.splitlines(), delimiter=';' if ';' in text.splitlines()[0] else ','))
    if rows[0] == ['id', 'x', 'y']:
        positions = {int(row[0]): [float(row[1]), float(row[2])] for row in rows[1:] if row}
        points = [positions[i] for i in range(graph.n)]
    elif len(rows[0]) == 2:
        points = [[float(x), float(y)] for x, y in rows if x or y]
    else:
        raise ValueError('unsupported legacy coordinates; expected id;x;y or plain x,y')
    if len(points) != graph.n:
        raise ValueError('legacy coordinate count does not match graph')
    return points


def find_layout(graph, seconds=5.0, seed=1):
    import bridge
    check = analyze_graph(graph, budget_seconds=min(1.0, seconds))
    if check['status'] == 'non_udg':
        return check
    try:
        import numpy as np
        from scipy.optimize import minimize
    except ImportError:
        return {'status': 'unknown', 'reason': 'layout search requires existing NumPy/SciPy'}
    if not 0 < graph.n <= 200:
        return {'status': 'unknown', 'reason': 'bounded layout search supports 1..200 vertices'}
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    n = graph.n
    ii, jj = np.triu_indices(n, 1)
    edge = np.array([int(j) in graph.adj[int(i)] for i, j in zip(ii, jj)])
    low, high = .94 ** 2, 1.06 ** 2
    best = None

    def objective(flat):
        nonlocal best
        if time.monotonic() - start > seconds:
            raise TimeoutError
        pos = flat.reshape(n, 2)
        delta = pos[ii] - pos[jj]
        d2 = np.sum(delta * delta, axis=1)
        residual = np.where(edge, np.maximum(d2 - low, 0), np.minimum(d2 - high, 0))
        # Avoid coincident atoms even when they are adjacent.
        collision = np.minimum(d2 - .08 ** 2, 0)
        value = float(np.sum(residual ** 2 + collision ** 2))
        if best is None or value < best[0]:
            best = (value, pos.copy())
        grad = np.zeros_like(pos)
        force = 4 * (residual + collision)[:, None] * delta
        np.add.at(grad, ii, force)
        np.add.at(grad, jj, -force)
        return value, grad.ravel()

    # The former 7-atom code used a spring layout. Use that as an initializer,
    # then enforce every edge AND every non-edge instead of trusting a drawing.
    initial = None
    try:
        import networkx as nx
        network = nx.Graph()
        network.add_nodes_from(range(n))
        network.add_edges_from((i, j) for i in range(n) for j in graph.adj[i] if j > i)
        drawing = nx.spring_layout(network, seed=seed)
        initial = np.array([drawing[i] for i in range(n)])
        lengths = [np.linalg.norm(initial[i] - initial[j]) for i, j in zip(ii, jj) if j in graph.adj[i]]
        if lengths:
            initial *= .85 / max(1e-12, float(np.mean(lengths)))
    except ImportError:
        pass

    for attempt in range(6):
        pos = initial if attempt == 0 and initial is not None else rng.normal(size=(n, 2))
        if n == 1:
            pos = np.zeros((1, 2))
        try:
            result = minimize(objective, pos.ravel(), method='L-BFGS-B', jac=True,
                              options={'maxiter': 600, 'ftol': 1e-13, 'gtol': 1e-7})
            points = result.x.reshape(n, 2)
        except TimeoutError:
            break
        coords = bridge.Coords(0, dict(enumerate(points[:, 0])), dict(enumerate(points[:, 1])),
                               dict(enumerate(graph.weights)))
        proof = bridge.verify_udg(graph, coords, 1.0, backend='pairwise')
        if proof['verified']:
            return {'status': 'verified', 'rb': 1.0, 'points': points.tolist(),
                    'check': proof, 'attempts': attempt + 1,
                    'elapsed_seconds': time.monotonic() - start,
                    'meaning': 'new normalized realization; not recovered physical coordinates'}
    return {'status': 'unknown', 'reason': 'no certified layout within search budget',
            'best_loss': None if best is None else best[0],
            'elapsed_seconds': time.monotonic() - start}


def write_coords(path, graph, points):
    rows = ['idx\tx\ty\tweight']
    rows += [f'{i}\t{x:.17g}\t{y:.17g}\t{graph.weights[i]}' for i, (x, y) in enumerate(points)]
    Path(path).write_text('\n'.join(rows) + '\n', encoding='utf-8')
    # A static preview accompanies the numeric coordinates; labels use METIS 1-base.
    xs, ys = zip(*points)
    size = max(max(xs) - min(xs), max(ys) - min(ys), 1e-12)
    display = [(40 + (x - min(xs)) * 520 / size, 40 + (y - min(ys)) * 520 / size) for x, y in points]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 640"><rect width="600" height="640" fill="#0f172a"/>']
    for i in range(graph.n):
        for j in graph.adj[i]:
            if j > i:
                x, y = display[i]; xx, yy = display[j]
                svg.append(f'<line x1="{x}" y1="{y}" x2="{xx}" y2="{yy}" stroke="#94a3b8" stroke-width="2"/>')
    for i, (x, y) in enumerate(display):
        svg.append(f'<circle cx="{x}" cy="{y}" r="12" fill="#34d399"/><text x="{x+16}" y="{y+5}" fill="white" font-size="16">{i+1}</text>')
    svg.append('<text x="25" y="615" fill="white" font-size="16">New verified layout; labels are METIS vertex numbers</text></svg>')
    Path(path).with_suffix('.svg').write_text(''.join(svg), encoding='utf-8')


def scipy_present() -> bool:
    """Cheap availability check that does not import SciPy."""
    import importlib.util
    return importlib.util.find_spec("scipy") is not None


def scipy_available() -> bool:
    try:
        from scipy.spatial import cKDTree  # noqa: F401
        return True
    except Exception:
        return False


class SpatialIndex:
    def __init__(self, points):
        from scipy.spatial import cKDTree
        self.points = list(points)
        self.tree = cKDTree(self.points)

    def query_pairs(self, radius: float):
        """Sorted (i,j) pairs with Euclidean distance <= radius."""
        pairs = self.tree.query_pairs(float(radius), output_type="ndarray")
        return sorted((int(min(i, j)), int(max(i, j))) for i, j in pairs)

    def knn(self, i: int, k: int):
        """Indices of the k nearest points to point i (includes i itself)."""
        import numpy as np
        _, idx = self.tree.query(self.points[i], k=int(k))
        return [int(x) for x in np.atleast_1d(idx)]

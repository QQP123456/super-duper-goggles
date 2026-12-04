"""Bounded search for a NEW UDG realization; success requires all-pair validation.

Rb is normalized to 1. This does not recover historical coordinates or hardware
calibration. Failure is unknown, never a proof that an embedding is impossible.
"""
import math
from pathlib import Path
import time
import csv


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
    import udg_geometry
    check = udg_geometry.analyze_graph(graph, budget_seconds=min(1.0, seconds))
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

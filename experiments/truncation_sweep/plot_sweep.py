import csv
from pathlib import Path
from statistics import median
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


out = Path(sys.argv[1])
forward = read(out / 'forward.csv')
slopes = read(out / 'directional_fd.csv')
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout='constrained')
for method, label, color in [('hard', 'ITensors hard SVD', '#2166ac'), ('smooth', 'Smooth V4', '#b35806')]:
    for axis, field, ylabel in [(axes[0], 'tv', 'Total variation from same-grid full state'),
                                 (axes[1], 'fidelity', 'Infidelity vs same-grid full state')]:
        values = []
        for rank in (2, 4, 8):
            vals = [float(r[field]) for r in forward if int(r['chi']) == rank and r['method'] == method]
            if field == 'fidelity':
                vals = [1 - v for v in vals]
            values.append([max(1e-15, v) for v in vals])
        ranks = [r + (-0.18 if method == 'hard' else 0.18) for r in (2, 4, 8)]
        axis.plot(ranks, [median(v) for v in values], 'o-', color=color, label=label)
        for rank, group in zip(ranks, values):
            axis.scatter([rank] * len(group), group, color=color, alpha=0.25, s=18)
        axis.set(xlabel='MPS bond-dimension cap', ylabel=ylabel, yscale='log', xticks=[2,4,8])
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
fig.suptitle('Fixed-pulse truncation benchmark: 3 geometries, 2 pulses, 2 time grids')
fig.savefig(out / 'forward_errors.png', dpi=180)
print(len(forward), 'forward records;', len(slopes), 'directional secants')

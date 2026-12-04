"""Analyze saved readout and optimizer history only; no evolution or optimization."""
from pathlib import Path
import csv, json, tomllib, math, statistics, hashlib
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUN = Path('D:/Desktop/DATA/GRAPE/43atoms/run-20261117-101255')
OUT = ROOT / 'reports/mps43-result-analysis-20261118'
OUT.mkdir(exist_ok=True)

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

lines = [s for s in (RUN/'input/expected.kernel_graph').read_text(encoding='utf-8').splitlines() if s.strip() and not s.startswith('%')]
n = int(lines[0].split()[0])
weights, edges = [], set()
for i, line in enumerate(lines[1:n+1]):
    values = list(map(int, line.split()))
    weights.append(values[0])
    edges.update((min(i,j-1),max(i,j-1)) for j in values[1:])
endpoints = tomllib.loads((RUN/'analysis-20261118/ENDPOINTS.toml').read_text(encoding='utf-8'))
result = {'scope':'single paused run; saved approximate MPS only; no new evolution/FG/training', 'endpoints':endpoints}
histograms = {}
for label, path in [('initial',RUN/'analysis-20261118/initial_readout/samples.csv'), ('best',RUN/'output/samples.csv')]:
    samples = rows(path)
    measured = []
    for row in samples:
        bits = list(map(int,row['bitstring']))
        weight = sum(w*b for w,b in zip(weights,bits))
        conflicts = sum(bits[i]*bits[j] for i,j in edges)
        assert weight == int(row['weight'])
        assert (conflicts == 0) == (row['independent'].lower() == 'true')
        measured.append((weight,conflicts,-weight+11*conflicts))
    costs = [r[2] for r in measured]
    histogram = Counter(r[1] for r in measured)
    histograms[label] = histogram
    se = statistics.stdev(costs)/math.sqrt(len(costs))
    result[label+'_samples'] = dict(shots=len(samples), legal=sum(r[1]==0 for r in measured),
        mean_weight=statistics.mean(r[0] for r in measured), mean_conflicts=statistics.mean(r[1] for r in measured),
        min_conflicts=min(histogram), mean_cost=statistics.mean(costs), standard_error_cost=se,
        approximate95_mean_cost_interval=[statistics.mean(costs)-1.96*se,statistics.mean(costs)+1.96*se],
        training_cost_z=(statistics.mean(costs)-endpoints[label]['cost'])/se,
        conflict_histogram=dict(sorted(histogram.items())))
history, accepted = rows(RUN/'train/history.csv'), rows(RUN/'train/accepted.csv')
durations = [float(row['seconds']) for row in history]
result['timing'] = dict(mean_fg_minutes=statistics.mean(durations)/60,
    min_fg_minutes=min(durations)/60,max_fg_minutes=max(durations)/60,
    completed_fg=len(history),accepted=len(accepted), acceptance_excluding_baseline=len(accepted)/(len(history)-1),
    hours_to_20_if_overall_cadence_unchanged=14.2858775/len(accepted)*(20-len(accepted)),
    scope='operational extrapolation only; not a time-to-solution estimate')
paths = [RUN/'train/history.csv',RUN/'train/accepted.csv',RUN/'input/expected.kernel_graph',RUN/'output/samples.csv',RUN/'analysis-20261118/ENDPOINTS.toml',RUN/'analysis-20261118/initial_readout/samples.csv']
result['input_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(OUT/'ANALYSIS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
fig, axes = plt.subplots(1,2,figsize=(13,5),layout='constrained')
for label, color in [('initial','#94a3b8'),('best','#2563eb')]:
    hist = histograms[label]
    axes[0].plot(sorted(hist),[100*hist[k]/4096 for k in sorted(hist)],'o-',color=color,label=label)
axes[0].axvline(0,color='#16a34a',ls=':',label='Legal: zero conflicts')
axes[0].set(xlabel='Occupied conflicting edges',ylabel='Sample frequency (%)',title='4096 shots per saved state; no repair')
axes[0].legend()
axes[1].plot([int(r['id']) for r in history],[float(r['cost']) for r in history],'.-',label='Completed FG')
axes[1].scatter([int(r['completed_fg']) for r in accepted],[float(r['cost']) for r in accepted],marker='*',s=90,label='Accepted update')
axes[1].axhline(-84,color='#8b5cf6',ls=':',label='Classical ground cost -84')
axes[1].set(xlabel='Completed FG (initial included)',ylabel='Cost = -weight + 11*conflicts',title='Cost falls; legality is not yet achieved')
axes[1].legend()
fig.savefig(OUT/'CONFLICTS_AND_COST.png',dpi=160)
plt.close(fig)
print(json.dumps({k:v for k,v in result.items() if k not in ('input_sha256','endpoints')},indent=2))

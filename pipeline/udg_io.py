"""Strict METIS reader: preserves blank unweighted vertex rows."""
from pathlib import Path

def read_metis(path):
    lines = [s for s in Path(path).read_text(encoding="utf-8-sig").splitlines()
             if not s.lstrip().startswith(("%", "#"))]
    while lines and not lines[0].strip(): lines.pop(0)
    if not lines: raise ValueError("Empty METIS file")
    h = lines.pop(0).split()
    if len(h) not in (2, 3): raise ValueError("Expected n m [0|10]")
    n, m = map(int, h[:2]); fmt = int(h[2]) if len(h)==3 else 0
    if n < 0 or m < 0 or fmt not in (0,10): raise ValueError("Unsupported METIS header")
    if len(lines) < n or any(s.strip() for s in lines[n:]):
        raise ValueError("METIS vertex row count mismatch")
    adj = [set() for _ in range(n)]; w = [1]*n
    for v, line in enumerate(lines[:n]):
        t = list(map(int,line.split()))
        if fmt==10:
            if not t: raise ValueError("Missing vertex weight")
            w[v], t = t[0],t[1:]
        if w[v]<=0: raise ValueError("Weights must be positive")
        for x in t:
            u=x-1
            if u<0 or u>=n or u==v or u in adj[v]: raise ValueError("Invalid or duplicate edge")
            adj[v].add(u)
    if any(v not in adj[u] for v in range(n) for u in adj[v]):
        raise ValueError("Asymmetric METIS adjacency")
    if sum(map(len,adj))!=2*m: raise ValueError("METIS edge count mismatch")
    return n,adj,w,fmt==10

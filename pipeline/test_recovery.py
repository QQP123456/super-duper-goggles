"""Regression tests: exact objective, every feasible lift, and real CLI files."""
import itertools, json, random, subprocess, sys, tempfile, unittest
from pathlib import Path
from udg_io import read_metis
from udg_reduce import reduce_reversible, lift_selection
from udg_restore import parse_solution

HERE=Path(__file__).resolve().parent

def feasible_sets(adj):
    for mask in range(1<<len(adj)):
        s={v for v in range(len(adj)) if mask>>v&1}
        if all(not (adj[v]&s) for v in s): yield s

class RecoveryTests(unittest.TestCase):
    def test_all_lifts_and_optima(self):
        rng=random.Random(28); folds=0
        for trial in range(180):
            n=rng.randint(1,9); adj=[set() for _ in range(n)]
            for u,v in itertools.combinations(range(n),2):
                if rng.random()<0.3: adj[u].add(v); adj[v].add(u)
            w=[rng.randint(1,10) for _ in range(n)]
            alive,inc,exc,stats,kw,ops,off=reduce_reversible(adj,w)
            folds+=len(ops); order=sorted(alive)
            ka=[{order.index(u) for u in adj[v]&alive} for v in order]
            best=0
            for ks in feasible_sets(ka):
                restored=set(lift_selection(order,inc,ops,ks))
                self.assertTrue(all(not(adj[v]&restored) for v in restored))
                val=off+sum(kw[order[i]] for i in ks)
                self.assertEqual(val,sum(w[v] for v in restored)); best=max(best,val)
            truth=max(sum(w[v] for v in s) for s in feasible_sets(adj))
            self.assertEqual(truth,best)
        self.assertGreater(folds,0)

    def test_parser(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'g'
            p.write_text('3 1\n2\n1\n\n')
            self.assertEqual(read_metis(p)[1],[{1},{0},set()])
            p.write_text('2 1\n2\n\n')
            with self.assertRaises(ValueError): read_metis(p)
            p.write_text('1 # selected\n0 # excluded\n')
            self.assertEqual(parse_solution(p,0,'vector',2),[0])

    def test_cli_recovery_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); original=d/'input.metis'
            original.write_text('4 3 10\n2 2\n5 1 3\n4 2 4\n3 3\n')
            def run(script,*args):
                return subprocess.run([sys.executable,str(HERE/script),*map(str,args)],capture_output=True,text=True,encoding='utf-8')
            r=run('udg_reduce.py','--metis',original,'--out',d/'red','--weight-fold')
            self.assertEqual(r.returncode,0,r.stderr)
            meta=json.loads((d/'red.reduction.json').read_text())
            sol=d/'mps.txt'; sol.write_text('0\n'*meta['n_kernel'])
            args=['--reduction',d/'red.reduction.json','--solution',sol,'--solution-format','vector','--out',d/'answer']
            r=run('udg_restore.py',*args); self.assertEqual(r.returncode,0,r.stderr)
            info=json.loads((d/'answer.solution.json').read_text())
            self.assertFalse(info['optimality_proved'])
            self.assertTrue(info['verification']['weight_matches_offset_plus_kernel'])
            original.write_text(original.read_text()+'%changed\n')
            self.assertNotEqual(run('udg_restore.py',*args).returncode,0)

if __name__=='__main__': unittest.main()

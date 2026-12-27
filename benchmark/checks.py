import bootstrap
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import json
import itertools
import numpy as np
from solver import solve, JointOracle, Oracle, price_certificates, direct_batched
from tuned_solver import Instance, direct


def enumerate_value(a):
    S, I, J = a.shape
    assert S == 2
    best = float('inf')
    for n in itertools.product(*[range(int(c)+1) for c in a.capacity]):
        if sum(n) > a.fleet:
            continue
        values = []
        for s in range(S):
            assignments = itertools.product(range(-1, I), repeat=J)
            costs = [sum(a.penalty[j] if i < 0 else a.cost[s,i,j] for j,i in enumerate(v))
                     for v in assignments if all(v.count(i) <= n[i] for i in range(I))]
            values.append(min(costs))
        risk = .5*sum(values)+min(a.radius, .5)*abs(values[0]-values[1])
        obj = sum(a.fixed[i]*(n[i]>0)+a.staging[i]*n[i] for i in range(I))+risk
        best = min(best, obj)
    return best


def run():
    records = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        cost = rng.integers(1, 10, (2,2,4)).astype(float)
        cost[rng.random(cost.shape)<.2] = np.inf
        if seed == 4:
            cost[:] = np.inf
        a = Instance('check'+str(seed), cost, np.full(4,10.), np.array([1.,2.]), np.full(2,.2),
                     np.full(2, 0 if seed == 5 else 2), 2, np.array([.5,.5]),
                     np.array([[0,1],[1,0]],float), [0,.25,.5][seed%3], {})
        expected = enumerate_value(a)
        for options in [dict(root_rounds=r, joint=j, seed_cuts=c) for r in (0,2,6)
                        for j in (False,True) for c in (False,True)]:
            result = solve(a, **options)
            assert result['status'] == 'optimal'
            assert abs(result['objective']-expected) < 1e-5
            records.append(dict(seed=seed, expected=expected, options=options, **result))
        result = direct_batched(a)
        assert abs(result['objective']-expected) < 1e-5
        old, joint = Oracle(a, cache=True), JointOracle(a)
        try:
            for n in [np.zeros(2), np.array([.25, .75]), np.array([1., 1.])]:
                if np.any(n > a.capacity):
                    continue
                vo, _, _ = old.assign(n)
                vj, _, _ = joint.assign(n)
                assert np.max(abs(vo-vj)) < 1e-6
                for s, pi, lam in price_certificates(a):
                    assert pi.sum()-lam@n <= vj[s]+1e-6
                hits = joint.cache_hits
                joint.assign(n)
                assert joint.cache_hits == hits+1
        finally:
            old.close(); joint.close()
        print('CHECK', seed, expected, flush=True)
    (ROOT/'checks.json').write_text(json.dumps(dict(passed=True, records=records,
        independent_enumeration=True, fractional_oracle_equivalence=True,
        price_cut_validity=True, cache_reuse=True), indent=2), encoding='utf-8')


if __name__ == '__main__':
    run()

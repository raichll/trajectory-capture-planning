"""Joint assignment oracle and valid capacity-price initialization.

All previous benchmark files remain unchanged. The comparison includes a
batch-built direct MILP to separate common implementation gains from BD gains.
"""
import bootstrap
import sys
import time
import math
from pathlib import Path
from collections import OrderedDict
import numpy as np
import cplex
from cplex.callbacks import Context

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'experiments-cplex-modules-2026-11-09'))
from modules import Oracle, compact_master, root_initialize, CandidateSeparator
from tuned_solver import model, variables, deployment, Oracle as BaseOracle


def add_rows(m, rows, senses, rhs):
    if rows:
        m.linear_constraints.add(lin_expr=[cplex.SparsePair(ids, vals) for ids, vals in rows],
                                 senses=''.join(senses), rhs=list(map(float, rhs)))


def graph_block(a, s):
    ii, jj = np.where(np.isfinite(a.cost[s]))
    by_target = [[] for _ in range(a.shape[2])]
    by_site = [[] for _ in range(a.shape[1])]
    for k, (i, j) in enumerate(zip(ii.tolist(), jj.tolist())):
        by_target[j].append(k)
        by_site[i].append(k)
    return ii, jj, by_target, by_site


class JointOracle:
    def __init__(self, a):
        self.a = a
        self.deadline = math.inf
        self.elapsed = dict(recourse=0., probability=0., selection=0.)
        self.cache = OrderedDict()
        self.cache_hits = 0
        self.assignment_calls = 0
        S, I, J = a.shape
        self.m = model()
        self.blocks = []
        rows, senses, rhs = [], [], []
        for s in range(S):
            ii, jj, targets, sites = graph_block(a, s)
            yy = variables(self.m, len(ii), a.cost[s, ii, jj])
            uu = variables(self.m, J, a.penalty)
            row_offset = len(rows)
            for j in range(J):
                ids = [yy[k] for k in targets[j]] + [uu[j]]
                rows.append((ids, [1.]*len(ids)))
                senses.append('E'); rhs.append(1.)
            caps = []
            for i in range(I):
                caps.append(len(rows))
                ids = [yy[k] for k in sites[i]]
                rows.append((ids, [1.]*len(ids)))
                senses.append('L'); rhs.append(0.)
            self.blocks.append((ii, jj, yy, uu, row_offset, caps))
        add_rows(self.m, rows, senses, rhs)
        self.cap_rows = [c for *_, caps in self.blocks for c in caps]
        self.prob = model()
        self.gamma = variables(self.prob, S*S)
        rows = [(self.gamma[r*S:(r+1)*S], [1.]*S) for r in range(S)]
        rows.append((self.gamma, a.distance.ravel().tolist()))
        add_rows(self.prob, rows, ['E']*S+['L'], a.qhat.tolist()+[a.radius])
        self.prob.objective.set_sense(self.prob.objective.sense.maximize)

    def assign(self, n):
        key = tuple(map(float, n))
        if key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        start = time.perf_counter()
        S, I, J = self.a.shape
        n = np.asarray(n)
        self.assignment_calls += 1
        self.m.parameters.timelimit.set(max(.01, min(120., self.deadline-time.perf_counter())))
        self.m.linear_constraints.set_rhs(list(zip(self.cap_rows, np.tile(n, S).tolist())))
        self.m.solve()
        assert self.m.solution.get_status() == 1, self.m.solution.get_status_string()
        primal = np.asarray(self.m.solution.get_values())
        dual = np.asarray(self.m.solution.get_dual_values())
        values, duals, witnesses = [], [], []
        for s, (ii, jj, yy, uu, off, _) in enumerate(self.blocks):
            pi = dual[off:off+J].copy()
            lam = -dual[off+J:off+J+I].copy()
            y = np.zeros((I, J))
            y[ii, jj] = primal[yy]
            u = primal[uu].copy()
            value = float(self.a.cost[s, ii, jj]@primal[yy] + self.a.penalty@u)
            assert np.min(lam) >= -1e-6 and np.max(pi-self.a.penalty) <= 1e-6
            assert not len(ii) or np.max(pi[jj]-lam[ii]-self.a.cost[s, ii, jj]) <= 1e-6
            assert abs(pi.sum()-lam@n-value) < 1e-5
            assert np.max(abs(y.sum(axis=0)+u-1)) < 1e-6
            assert np.max(y.sum(axis=1)-n) <= 1e-6
            assert np.min(primal) >= -1e-6
            if np.max(abs(n-np.rint(n))) < 1e-6:
                assert np.max(abs(y-np.rint(y))) < 1e-6
            values.append(value); duals.append((pi, lam)); witnesses.append((y, u))
        assert abs(sum(values)-self.m.solution.get_objective_value()) < 1e-5
        result = np.asarray(values), duals, witnesses
        self.cache[key] = result
        if len(self.cache) > 256:
            self.cache.popitem(last=False)
        self.elapsed['recourse'] += time.perf_counter()-start
        return result

    probability = BaseOracle.probability
    check_reference = BaseOracle.check_reference

    def close(self):
        self.m.end()
        self.prob.end()


def price_certificates(a, count=7):
    """Dual-feasible certificates, computed from costs without solving an LP."""
    S, I, J = a.shape
    out = []
    for s in range(S):
        cost = a.cost[s]
        pi = a.penalty.copy()
        lam = np.maximum(0., np.max(a.penalty[None, :]-cost, axis=1))
        out.append((s, pi, lam))
        best = np.min(cost, axis=0)
        gains = np.maximum(0., a.penalty-best)
        prices = np.unique(np.quantile(gains, np.linspace(0, 1, count)))
        for price in prices:
            lam = np.full(I, price)
            pi = np.minimum(a.penalty, best+price)
            out.append((s, pi, lam))
    return out


def solve(a, limit=30, root_rounds=4, joint=True, seed_cuts=True, prices=7):
    start = time.perf_counter()
    deadline = start+limit
    m, z, n, theta = compact_master(a)
    oracle = JointOracle(a) if joint else Oracle(a, cache=True)
    oracle.deadline = deadline
    try:
        certs = price_certificates(a, prices) if seed_cuts else []
        add_rows(m, [([theta[s]]+n, [1.]+lam.tolist()) for s, pi, lam in certs],
                 ['G']*len(certs), [pi.sum() for s, pi, lam in certs])
        construction = time.perf_counter()-start
        lb, rounds, root_seconds = root_initialize(m, z, n, theta, oracle, root_rounds, deadline)
        cb = CandidateSeparator(a, n, theta, oracle, strengthen=False)
        m.set_callback(cb, Context.id.candidate)
        ub = math.inf
        status = 'time_limit'
        master_seconds = 0.
        if deadline > time.perf_counter():
            m.parameters.timelimit.set(deadline-time.perf_counter())
            stamp = time.perf_counter()
            m.solve()
            master_seconds = time.perf_counter()-stamp
            if cb.error:
                raise RuntimeError(cb.error)
            lb = max(lb, m.solution.MIP.get_best_objective())
            if m.solution.is_primal_feasible():
                nn = np.asarray(m.solution.get_values(n))
                tt = np.asarray(m.solution.get_values(theta))
                w, _, _ = oracle.assign(nn)
                assert np.max(w-tt) < 1e-4
                risk, _ = oracle.probability(w)
                ub = float(a.fixed@np.asarray(m.solution.get_values(z))+a.staging@nn+risk)
                assert ub-lb >= -1e-4
                if ub-lb <= 1e-5+1e-7*max(1, abs(ub)):
                    status = 'optimal'
        return dict(status=status, objective=ub if math.isfinite(ub) else None, lower_bound=lb,
            seconds=time.perf_counter()-start, construction_seconds=construction,
            master_seconds=master_seconds, root_seconds=root_seconds, root_rounds=rounds,
            callback_calls=cb.calls, cache_hits=oracle.cache_hits, assignment_calls=oracle.assignment_calls,
            initial_cuts=len(certs), recourse_seconds=oracle.elapsed['recourse'],
            probability_seconds=oracle.elapsed['probability'])
    finally:
        oracle.close()
        m.end()


def direct_batched(a, limit=30):
    start = time.perf_counter()
    S, I, J = a.shape
    m = model()
    try:
        z, n = deployment(m, a)
        tau = variables(m, 1, [a.radius])[0]
        nu = variables(m, S, a.qhat, [-cplex.infinity]*S)
        rows, senses, rhs = [], [], []
        for s in range(S):
            ii, jj, targets, sites = graph_block(a, s)
            y = variables(m, len(ii))
            u = variables(m, J)
            for j in range(J):
                ids = [y[k] for k in targets[j]] + [u[j]]
                rows.append((ids, [1.]*len(ids))); senses.append('E'); rhs.append(1.)
            for i in range(I):
                ids = [y[k] for k in sites[i]]
                rows.append((ids+[n[i]], [1.]*len(ids)+[-1.])); senses.append('L'); rhs.append(0.)
            for r in range(S):
                ids = [nu[r], tau]+y+u
                vals = [1., float(a.distance[r,s])]+(-a.cost[s,ii,jj]).tolist()+(-a.penalty).tolist()
                rows.append((ids, vals)); senses.append('G'); rhs.append(0.)
        add_rows(m, rows, senses, rhs)
        construction = time.perf_counter()-start
        m.parameters.timelimit.set(max(.01, limit-construction))
        m.solve()
        return dict(status=m.solution.get_status_string(),
            objective=m.solution.get_objective_value() if m.solution.is_primal_feasible() else None,
            lower_bound=m.solution.MIP.get_best_objective(), seconds=time.perf_counter()-start,
            construction_seconds=construction, variables=m.variables.get_num())
    finally:
        m.end()

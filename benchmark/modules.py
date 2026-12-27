"""Exact compact-risk BD, single-tree separation and optional lazy strengthening."""
import bootstrap
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'experiments-cplex-tuning-2026-11-09'))
import time
import math
from collections import OrderedDict
import numpy as np
import cplex
from cplex.callbacks import Context
from tuned_solver import model, variables, row, deployment, Oracle as BaseOracle


class Oracle(BaseOracle):
    def __init__(self,a,cache=False):
        super().__init__(a,closest=False)
        self.selectors = [None]*a.shape[0]
        self.cache_enabled = cache
        self.cache = OrderedDict()
        self.cache_hits = 0
        self.assignment_calls = 0
        self.selector_build_seconds = 0.
        self.selectors_built = 0
        self.deadline = math.inf

    def assign(self,n):
        # Exact float keys avoid conflating nearby fractional deployments.
        key = tuple(map(float,n))
        if self.cache_enabled and key in self.cache:
            self.cache_hits += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.assignment_calls += 1
        for item in self.recourse:
            item[0].parameters.timelimit.set(max(.01,min(120.,self.deadline-time.perf_counter())))
        result = super().assign(n)
        if self.cache_enabled:
            self.cache[key] = result
            if len(self.cache)>256:
                self.cache.popitem(last=False)
        return result

    def closest(self,s,n,theta,nr,tr):
        if self.selectors[s] is None:
            stamp = time.perf_counter()
            _,I,J = self.a.shape
            edges = self.recourse[s][1]
            c = model()
            pi = variables(c,J,lb=[-cplex.infinity]*J)
            lam = variables(c,I)
            p0 = variables(c,1)[0]
            for i,j in edges:
                row(c,[pi[j],lam[i],p0],[1,-1,-self.a.cost[s,i,j]],'L',0)
            for j in range(J):
                row(c,[pi[j],p0],[1,-self.a.penalty[j]],'L',0)
            normal = row(c,[p0],[1],'E',1)
            self.selectors[s] = c,pi,lam,p0,normal,edges
            self.selectors_built += 1
            self.selector_build_seconds += time.perf_counter()-stamp
        self.selectors[s][0].parameters.timelimit.set(max(.01,min(120.,self.deadline-time.perf_counter())))
        return super().closest(s,n,theta,nr,tr)

    def close(self):
        for item in self.recourse+self.selectors:
            if item is not None:
                item[0].end()
        self.prob.end()


def compact_master(a):
    m = model()
    z,n = deployment(m,a)
    S = a.shape[0]
    theta = variables(m,S)
    tau = variables(m,1,[a.radius])[0]
    nu = variables(m,S,a.qhat,[-cplex.infinity]*S)
    for r in range(S):
        for s in range(S):
            row(m,[nu[r],tau,theta[s]],[1,a.distance[r,s],-1],'G',0)
    return m,z,n,theta


def cut_data(theta,n,s,pi,lam):
    return cplex.SparsePair([theta[s]]+n,[1.]+list(map(float,lam))),float(pi.sum())


def root_initialize(m,z,n,theta,oracle,rounds,deadline):
    stamp = time.perf_counter()
    m.variables.set_types([(i,'C') for i in z+n])
    m.set_problem_type(m.problem_type.LP)
    lower = 0.
    done = 0
    for _ in range(rounds):
        remaining = deadline-time.perf_counter()
        if remaining <= 0:
            break
        m.parameters.timelimit.set(remaining)
        m.solve()
        if m.solution.get_status()!=1:
            break
        lower = max(lower,m.solution.get_objective_value())
        nn = np.array(m.solution.get_values(n))
        tt = np.array(m.solution.get_values(theta))
        values,duals,_ = oracle.assign(nn)
        done += 1
        if np.max(values-tt)<=1e-6:
            break
        for s,(pi,lam) in enumerate(duals):
            row(m,[theta[s]]+n,[1]+list(lam),'G',pi.sum())
    m.variables.set_types([(i,'B') for i in z]+[(i,'I') for i in n])
    m.set_problem_type(m.problem_type.MILP)
    return lower,done,time.perf_counter()-stamp


class CandidateSeparator:
    def __init__(self,a,n,theta,oracle,strengthen=False):
        self.a,self.n,self.theta,self.oracle = a,n,theta,oracle
        self.strengthen = strengthen
        self.calls = 0
        self.cuts = 0
        self.extra_cuts = 0
        self.elapsed = 0.
        self.stalls = 0
        self.best_bound = -math.inf
        self.reference = None
        self.error = None

    def invoke(self,context):
        stamp = time.perf_counter()
        try:
            if time.perf_counter()>=self.oracle.deadline:
                context.abort()
                return
            if not context.is_candidate_point():
                raise RuntimeError('Unexpected unbounded candidate ray in a bounded compact master.')
            nn = np.array(context.get_candidate_point(self.n))
            tt = np.array(context.get_candidate_point(self.theta))
            values,duals,witnesses = self.oracle.assign(nn)
            self.calls += 1
            # No callback access to the active master outside the Context API.
            bound = context.get_double_info(context.info.best_bound)
            meaningful = math.isfinite(bound) and abs(bound)<1e19
            if meaningful and bound>self.best_bound+1e-5:
                self.stalls = 0
                self.best_bound = bound
            else:
                self.stalls += 1
            violated = np.flatnonzero(values-tt>1e-6)
            if not len(violated):
                return
            cuts,rhs = [],[]
            for s in violated:
                pi,lam = duals[s]
                data,b = cut_data(self.theta,self.n,int(s),pi,lam)
                cuts.append(data)
                rhs.append(b)
            if self.strengthen and self.stalls>=3:
                if self.reference is None:
                    nr = np.minimum(self.a.capacity,self.a.fleet/(2*self.a.shape[1])).astype(float)
                    vr,_,wr = self.oracle.assign(nr)
                    self.reference = nr,vr+.01*self.a.penalty.sum(),wr
                nr,tr,wr = self.reference
                self.oracle.check_reference(nr,tr,wr)
                s = int(violated[np.argmax((values-tt)[violated])])
                selected = self.oracle.closest(s,nn,tt[s],nr,tr[s])
                if selected is not None:
                    pp,ll = selected
                    data,b = cut_data(self.theta,self.n,s,pp,ll)
                    # Only submit a genuinely violated strengthening cut.
                    if pp.sum()-ll@nn-tt[s]>1e-6:
                        cuts.append(data)
                        rhs.append(b)
                        self.extra_cuts += 1
                self.reference = (
                    .5*nr+.5*nn,
                    .5*tr+.5*(values+.01*self.a.penalty.sum()),
                    [(.5*yr+.5*y,.5*ur+.5*u) for (yr,ur),(y,u) in zip(wr,witnesses)])
                self.oracle.check_reference(*self.reference)
                self.stalls = 0
            context.reject_candidate(constraints=cuts,senses='G'*len(cuts),rhs=rhs)
            self.cuts += len(cuts)
        except Exception as exc:
            self.error = repr(exc)
            context.abort()
        finally:
            self.elapsed += time.perf_counter()-stamp


def solve(a,mode='tree',cache=False,strengthen=False,limit=30,root_rounds=6):
    if mode not in ('outer','tree'):
        raise ValueError(mode)
    start = time.perf_counter()
    deadline = start+limit
    m,z,n,theta = compact_master(a)
    oracle = Oracle(a,cache)
    oracle.deadline = deadline
    try:
        lb,rounds,root_seconds = root_initialize(m,z,n,theta,oracle,root_rounds,deadline)
        cb = None
        loops = 0
        master_seconds = 0.
        ub = math.inf
        status = 'time_limit'
        if mode=='tree':
            cb = CandidateSeparator(a,n,theta,oracle,strengthen)
            m.set_callback(cb,Context.id.candidate)
            if deadline>time.perf_counter():
                m.parameters.timelimit.set(deadline-time.perf_counter())
                stamp = time.perf_counter()
                m.solve()
                master_seconds = time.perf_counter()-stamp
                loops = 1
                if cb.error:
                    raise RuntimeError('Candidate callback failed: '+cb.error)
                lb = max(lb,m.solution.MIP.get_best_objective())
                if m.solution.is_primal_feasible():
                    nn = np.array(m.solution.get_values(n))
                    tt = np.array(m.solution.get_values(theta))
                    values,_,_ = oracle.assign(nn)
                    assert np.max(values-tt)<1e-4, 'Accepted incumbent violates recourse'
                    risk,_ = oracle.probability(values)
                    ub = float(a.fixed@np.array(m.solution.get_values(z))+a.staging@nn+risk)
                    assert ub-lb>=-1e-4
                    if ub-lb<=1e-5+1e-7*max(1,abs(ub)):
                        status = 'optimal'
        else:
            for _ in range(300):
                remaining = deadline-time.perf_counter()
                if remaining<=0:
                    break
                m.parameters.timelimit.set(remaining)
                stamp = time.perf_counter()
                m.solve()
                master_seconds += time.perf_counter()-stamp
                loops += 1
                lb = max(lb,m.solution.MIP.get_best_objective())
                if not m.solution.is_primal_feasible():
                    break
                nn = np.array(m.solution.get_values(n))
                tt = np.array(m.solution.get_values(theta))
                values,duals,_ = oracle.assign(nn)
                risk,_ = oracle.probability(values)
                candidate = float(a.fixed@np.array(m.solution.get_values(z))+a.staging@nn+risk)
                ub = min(ub,candidate)
                assert ub-lb>=-1e-4
                if ub-lb<=1e-5+1e-7*max(1,abs(ub)):
                    status = 'optimal'
                    break
                for s,(pi,lam) in enumerate(duals):
                    row(m,[theta[s]]+n,[1]+list(lam),'G',pi.sum())
        return dict(status=status,objective=ub if math.isfinite(ub) else None,lower_bound=lb,
                    seconds=time.perf_counter()-start,master_seconds=master_seconds,
                    root_seconds=root_seconds,root_rounds=rounds,master_solves=loops,
                    callback_calls=cb.calls if cb else 0,callback_seconds=cb.elapsed if cb else 0,
                    extra_cuts=cb.extra_cuts if cb else 0,cache_hits=oracle.cache_hits,
                    assignment_calls=oracle.assignment_calls,selectors_built=oracle.selectors_built,
                    selector_build_seconds=oracle.selector_build_seconds,
                    **{k+'_seconds':v for k,v in oracle.elapsed.items()})
    finally:
        oracle.close()
        m.end()

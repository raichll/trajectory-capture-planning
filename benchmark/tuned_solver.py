"""CPLEX port: identical formulation and closest-cut reference updates."""
import bootstrap
import math
import time
import cplex
import numpy as np
from shared import Instance, synthetic, save_instance

METHODS = ('direct', 'ordinary', 'static', 'fixed', 'adaptive')


def model():
    m = cplex.Cplex()
    for stream in (m.set_log_stream, m.set_results_stream, m.set_warning_stream):
        stream(None)
    m.parameters.threads.set(1)
    m.parameters.randomseed.set(0)
    m.parameters.lpmethod.set(2)
    m.parameters.mip.tolerances.mipgap.set(1e-8)
    m.parameters.simplex.tolerances.feasibility.set(1e-8)
    m.parameters.simplex.tolerances.optimality.set(1e-8)
    m.parameters.timelimit.set(120)
    return m


def variables(m, count, obj=None, lb=None, types=None):
    start = m.variables.get_num()
    kw = dict(obj=list(map(float, obj)) if obj is not None else [0.]*count,
              lb=list(map(float, lb)) if lb is not None else [0.]*count)
    if types is not None:
        kw['types'] = types * count
        if types == 'B':
            kw['ub'] = [1.]*count
    m.variables.add(**kw)
    return list(range(start, start+count))


def row(m, ids, vals, sense, rhs):
    index = m.linear_constraints.get_num()
    m.linear_constraints.add(lin_expr=[cplex.SparsePair(list(map(int, ids)), list(map(float, vals)))],
                             senses=sense, rhs=[float(rhs)])
    return index


def deployment(m, a):
    I = a.shape[1]
    z = variables(m, I, a.fixed, types='B')
    n = variables(m, I, a.staging, types='I')
    for i in range(I):
        row(m, [n[i], z[i]], [1, -a.capacity[i]], 'L', 0)
    row(m, n, [1]*I, 'L', a.fleet)
    return z, n


class Oracle:
    def __init__(self, a, closest=False):
        self.a = a
        S, I, J = a.shape
        self.recourse, self.selectors = [], []
        self.elapsed = dict(recourse=0., probability=0., selection=0.)
        for s in range(S):
            edges = [tuple(map(int, e)) for e in np.argwhere(np.isfinite(a.cost[s]))]
            m = model()
            y = variables(m, len(edges), [a.cost[s,i,j] for i,j in edges])
            u = variables(m, J, a.penalty)
            for j in range(J):
                ids = [y[k] for k, (i,jj) in enumerate(edges) if jj == j] + [u[j]]
                row(m, ids, [1]*len(ids), 'E', 1)
            caps = []
            for i in range(I):
                ids = [y[k] for k, (ii,j) in enumerate(edges) if ii == i]
                caps.append(row(m, ids, [1]*len(ids), 'L', 0))
            self.recourse.append((m, edges, y, u, caps))
            if closest:
                c = model()
                pi = variables(c, J, lb=[-cplex.infinity]*J)
                lam = variables(c, I)
                p0 = variables(c, 1)[0]
                for i,j in edges:
                    row(c, [pi[j],lam[i],p0], [1,-1,-a.cost[s,i,j]], 'L', 0)
                for j in range(J):
                    row(c, [pi[j],p0], [1,-a.penalty[j]], 'L', 0)
                normal = row(c, [p0], [1], 'E', 1)
                self.selectors.append((c,pi,lam,p0,normal,edges))
        p = model()
        self.gamma = variables(p, S*S)
        for r in range(S):
            row(p, self.gamma[r*S:(r+1)*S], [1]*S, 'E', a.qhat[r])
        row(p, self.gamma, a.distance.ravel(), 'L', a.radius)
        p.objective.set_sense(p.objective.sense.maximize)
        self.prob = p

    def assign(self, n):
        stamp = time.perf_counter()
        S,I,J = self.a.shape
        values,duals,witnesses = [],[],[]
        for s,(m,edges,y,u,caps) in enumerate(self.recourse):
            m.linear_constraints.set_rhs(list(zip(caps,map(float,n))))
            m.solve()
            assert m.solution.get_status() == 1, m.solution.get_status_string()
            d = np.array(m.solution.get_dual_values())
            pi,lam = d[:J],-d[J:]
            value = m.solution.get_objective_value()
            assert min(lam) >= -1e-6
            assert max(pi-self.a.penalty) <= 1e-6
            assert all(pi[j]-lam[i] <= self.a.cost[s,i,j]+1e-6 for i,j in edges)
            assert abs(pi.sum()-lam@np.asarray(n)-value) < 1e-5
            yy = np.zeros((I,J))
            if y:
                for (i,j),v in zip(edges,m.solution.get_values(y)):
                    yy[i,j] = v
            uu = np.array(m.solution.get_values(u))
            if max(abs(np.asarray(n)-np.rint(n))) < 1e-6:
                assert np.max(abs(yy-np.rint(yy))) < 1e-6
            values.append(value)
            duals.append((pi,lam))
            witnesses.append((yy,uu))
        self.elapsed['recourse'] += time.perf_counter()-stamp
        return np.array(values),duals,witnesses

    def probability(self, values):
        stamp = time.perf_counter()
        S = self.a.shape[0]
        self.prob.objective.set_linear(list(zip(self.gamma,map(float,np.tile(values,S)))))
        self.prob.solve()
        assert self.prob.solution.get_status() == 1
        flow = np.array(self.prob.solution.get_values()).reshape(S,S)
        assert max(abs(flow.sum(axis=1)-self.a.qhat)) < 1e-6
        assert np.sum(flow*self.a.distance) <= self.a.radius+1e-6
        self.elapsed['probability'] += time.perf_counter()-stamp
        return self.prob.solution.get_objective_value(),flow.sum(axis=0)

    def closest(self,s,n,theta,nr,tr):
        stamp = time.perf_counter()
        c,pi,lam,p0,normal,edges = self.selectors[s]
        c.linear_constraints.set_coefficients([(normal,k,float(v)) for k,v in zip(lam,-(n-nr))]+[(normal,p0,float(tr-theta))])
        c.objective.set_linear(list(zip(pi,[-1.]*len(pi)))+list(zip(lam,map(float,nr)))+[(p0,float(tr))])
        c.solve()
        assert c.solution.get_status() == 1, c.solution.get_status_string()
        out = None
        scale = c.solution.get_values(p0)
        if c.solution.get_objective_value() < 1-1e-7 and scale > 1e-8:
            pp = np.array(c.solution.get_values(pi))/scale
            ll = np.array(c.solution.get_values(lam))/scale
            assert min(ll) >= -1e-5 and max(pp-self.a.penalty) < 1e-5
            assert all(pp[j]-ll[i] <= self.a.cost[s,i,j]+1e-5 for i,j in edges)
            assert tr-pp.sum()+ll@nr >= -1e-5
            assert pp.sum()-ll@n-theta > -1e-5
            out = pp,ll
        self.elapsed['selection'] += time.perf_counter()-stamp
        return out

    def check_reference(self,n,t,w):
        for s,(y,u) in enumerate(w):
            assert np.min(y) >= -1e-6 and min(u) >= -1e-6
            assert max(abs(y.sum(axis=0)+u-1)) < 1e-6
            assert max(y.sum(axis=1)-n) < 1e-6
            cost = np.sum(np.where(np.isfinite(self.a.cost[s]),self.a.cost[s],0)*y)+self.a.penalty@u
            assert t[s] >= cost-1e-6

    def close(self):
        for item in self.recourse+self.selectors:
            item[0].end()
        self.prob.end()


def direct(a, limit=120):
    stamp = time.perf_counter()
    S,I,J = a.shape
    m = model()
    z,n = deployment(m,a)
    tau = variables(m,1,[a.radius])[0]
    nu = variables(m,S,a.qhat,[-cplex.infinity]*S)
    for s in range(S):
        edges = [tuple(map(int,e)) for e in np.argwhere(np.isfinite(a.cost[s]))]
        y = variables(m,len(edges))
        u = variables(m,J)
        for j in range(J):
            ids = [y[k] for k,(i,jj) in enumerate(edges) if jj == j]+[u[j]]
            row(m,ids,[1]*len(ids),'E',1)
        for i in range(I):
            ids = [y[k] for k,(ii,j) in enumerate(edges) if ii == i]
            row(m,ids+[n[i]],[1]*len(ids)+[-1],'L',0)
        for r in range(S):
            row(m,[nu[r],tau]+y+u,[1,a.distance[r,s]]+[-a.cost[s,i,j] for i,j in edges]+list(-a.penalty),'G',0)
    m.parameters.timelimit.set(max(.01,limit-(time.perf_counter()-stamp)))
    m.solve()
    feasible = m.solution.is_primal_feasible()
    out = dict(method='direct',status=m.solution.get_status_string(),
               objective=m.solution.get_objective_value() if feasible else None,
               lower_bound=m.solution.MIP.get_best_objective(),seconds=time.perf_counter()-stamp,
               iterations=1,variables=m.variables.get_num(),constraints=m.linear_constraints.get_num())
    m.end()
    return out


def benders(a,method,limit=120,max_iter=300,options=None):
    options = dict(options or {})
    start = time.perf_counter()
    S,I,J = a.shape
    m = model()
    z,n = deployment(m,a)
    theta = variables(m,S)
    eta = variables(m,1,[1])[0]
    pool = set()
    def add_probability(q):
        key = tuple(np.round(q,10))
        if key not in pool:
            row(m,[eta]+theta,[1]+list(-q),'G',0)
            pool.add(key)
    add_probability(a.qhat)
    oracle = Oracle(a,method != 'ordinary')
    margin = options.get('margin',.01)*a.penalty.sum()
    if method != 'ordinary':
        nr = np.minimum(a.capacity,a.fleet/(2*I)).astype(float)
        vr,_,wr = oracle.assign(nr)
        tr = vr+margin
        oracle.check_reference(nr,tr,wr)
    ub,lb = math.inf,0.
    history = []
    extra,master_time = 0,0.
    status = 'iteration_limit'
    root_start = time.perf_counter()
    root_rounds = 0
    if options.get('root_rounds',0):
        m.variables.set_types([(v,'C') for v in z+n])
        m.set_problem_type(m.problem_type.LP)
        for root_rounds in range(1,options['root_rounds']+1):
            remaining = limit-(time.perf_counter()-start)
            if remaining <= 0:
                break
            m.parameters.timelimit.set(remaining)
            m.solve()
            if m.solution.get_status() != 1:
                break
            lb = max(lb,m.solution.get_objective_value())
            nn = np.array(m.solution.get_values(n))
            tt = np.array(m.solution.get_values(theta))
            values,duals,_ = oracle.assign(nn)
            _,qv = oracle.probability(values)
            _,qt = oracle.probability(tt)
            for s,(pi,lam) in enumerate(duals):
                row(m,[theta[s]]+n,[1]+list(lam),'G',pi.sum())
            add_probability(qv)
            add_probability(qt)
        m.variables.set_types([(v,'B') for v in z]+[(v,'I') for v in n])
        m.set_problem_type(m.problem_type.MILP)
    root_seconds = time.perf_counter()-root_start
    for k in range(1,max_iter+1):
        remaining = limit-(time.perf_counter()-start)
        if remaining <= 0:
            status = 'time_limit'
            break
        m.parameters.timelimit.set(remaining)
        stamp = time.perf_counter()
        m.solve()
        master_time += time.perf_counter()-stamp
        lb = max(lb,m.solution.MIP.get_best_objective())
        if not m.solution.is_primal_feasible():
            status = 'master_no_solution'
            break
        nn = np.array(m.solution.get_values(n))
        tt = np.array(m.solution.get_values(theta))
        values,duals,witnesses = oracle.assign(nn)
        worst,qv = oracle.probability(values)
        _,qt = oracle.probability(tt)
        candidate = float(a.fixed@np.array(m.solution.get_values(z))+a.staging@nn+worst)
        old = ub
        ub = min(ub,candidate)
        assert ub-lb >= -1e-4
        history.append(dict(iteration=k,upper_bound=ub,lower_bound=lb))
        if ub-lb <= 1e-5+1e-7*max(1,abs(ub)):
            status = 'optimal'
            break
        selected = set(np.argsort(-(values-tt))[:options.get('top_k',S)])
        use_closest = k >= options.get('start',1) and (k-options.get('start',1))%options.get('period',1)==0
        for s,(pi,lam) in enumerate(duals):
            row(m,[theta[s]]+n,[1]+list(lam),'G',pi.sum())
            if method != 'ordinary' and use_closest and s in selected and values[s] > tt[s]+1e-6:
                cut = oracle.closest(s,nn,tt[s],nr,tr[s])
                if cut is not None:
                    pp,ll = cut
                    row(m,[theta[s]]+n,[1]+list(ll),'G',pp.sum())
                    extra += 1
        add_probability(qv)
        add_probability(qt)
        alpha = .5 if method == 'fixed' else 0.
        if method == 'adaptive' and ub < old-1e-8:
            improvement = 1. if not math.isfinite(old) else (old-ub)/max(1,abs(old))
            alpha = .25+.5*min(1,improvement/.2)
        if alpha:
            nr = (1-alpha)*nr+alpha*nn
            tr = (1-alpha)*tr+alpha*(values+margin)
            wr = [((1-alpha)*yr+alpha*y,(1-alpha)*ur+alpha*u) for (yr,ur),(y,u) in zip(wr,witnesses)]
            oracle.check_reference(nr,tr,wr)
    out = dict(method=method,status=status,objective=ub if math.isfinite(ub) else None,
               lower_bound=lb,seconds=time.perf_counter()-start,iterations=len(history),
               master_seconds=master_time,extra_cuts=extra,history=history,
               options=options,root_seconds=root_seconds,root_rounds=root_rounds,
               **{k+'_seconds':v for k,v in oracle.elapsed.items()})
    oracle.close()
    m.end()
    return out

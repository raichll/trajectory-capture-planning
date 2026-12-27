from dataclasses import dataclass
from collections import deque
import math, time, json
import numpy as np


@dataclass

class Instance:
    name: str
    cost: np.ndarray  # signal, site, target; infinity means unavailable
    penalty: np.ndarray
    fixed: np.ndarray
    staging: np.ndarray
    capacity: np.ndarray
    fleet: int
    qhat: np.ndarray
    distance: np.ndarray
    radius: float
    meta: dict

    @property
    def shape(self):
        return self.cost.shape

def graph_distances(site, side=10):
    queue = deque([site])
    dist = {site: 0}
    parent = {site: None}
    while queue:
        x, y = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v = (x+dx, y+dy)
            if not (0 <= v[0] < side and 0 <= v[1] < side):
                continue
            if {x, v[0]} == {4, 5} and y not in (2, 7):
                continue
            if v not in dist:
                dist[v] = dist[x, y]+1
                parent[v] = (x, y)
                queue.append(v)
    return dist, parent

def synthetic(seed, sites, targets, signals, error_shift=0., radius=.15, fleet_fraction=.6):
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    vertices = [(x, y) for x in range(10) for y in range(10)]
    coords = np.array(vertices, dtype=float)
    chosen = rng.choice(100, sites, replace=False)
    origins = [vertices[int(k)] for k in chosen]
    initial = rng.uniform(.5, 8.5, (targets, 2))
    velocity = rng.uniform(-.65, .65, (targets, 2))
    signal_drift = rng.uniform(-.4, .4, (signals, 2))
    centers = np.array([np.clip(initial[:, None, :] +
                       np.arange(9)[None, :, None]*(velocity[:, None, :]+drift), 0, 9)
                        for drift in signal_drift])
    errors = .15+.025*np.arange(9)+error_shift
    cost = np.full((signals, sites, targets), np.inf)
    witnesses = []
    for i, origin in enumerate(origins):
        dist, parents = graph_distances(origin)
        lengths = np.array([dist[v] for v in vertices], dtype=float)
        for s in range(signals):
            for j in range(targets):
                best = None
                for t in range(1, 9):
                    valid = (lengths <= t) & (np.linalg.norm(coords-centers[s, j, t], axis=1)+errors[t] <= 1.25+1e-10)
                    candidates = np.where(valid)[0]
                    if not len(candidates):
                        continue
                    k = int(candidates[np.argmin(lengths[candidates]+.4*t)])
                    value = float(lengths[k]+.4*t)
                    if best is None or value < best[0]-1e-10:
                        best = value, t, k
                if best:
                    value, t, k = best
                    cost[s, i, j] = value
                    path = [vertices[k]]
                    while path[-1] != origin:
                        path.append(parents[path[-1]])
                    path.reverse()
                    path += [path[-1]]*(t+1-len(path))
                    assert len(path) == t+1
                    assert np.linalg.norm(np.array(path[-1])-centers[s, j, t])+errors[t] <= 1.25+1e-8
                    witnesses.append({"s": s, "i": i, "j": j, "cost": value, "time": t, "path": path})
    d = np.linalg.norm(signal_drift[:, None, :]-signal_drift[None, :, :], axis=2)
    d /= d.max()
    fleet = int(math.ceil(fleet_fraction*targets))
    meta = {"seed": seed, "sites": origins, "initial": initial.tolist(), "velocity": velocity.tolist(),
            "signal_drift": signal_drift.tolist(), "forecast_centers": centers.tolist(),
            "errors": errors.tolist(), "capture_radius": 1.25, "side": 10, "horizon": 8,
            "distance_weight": 1., "time_weight": .4,
            "edge_rule": "unit grid edges, except barrier x=4 to x=5 with gates y=2,7; waiting allowed",
            "path_witnesses": witnesses, "preprocessing_seconds": time.perf_counter()-started,
            "scope": "synthetic fixed forecasts, not learned predictions or operational records"}
    return Instance(f"G{sites}-{targets}-{signals}-seed{seed}", cost, np.full(targets, 25.),
                    rng.uniform(2, 4, sites), np.full(sites, .2),
                    np.full(sites, math.ceil(fleet/sites)+1), fleet,
                    np.full(signals, 1/signals), d, radius, meta)

def save_instance(a, folder):
    finite = np.isfinite(a.cost)
    data = {"name": a.name, "cost": np.where(finite, a.cost, 0).tolist(), "available": finite.tolist(),
            **{k: getattr(a, k).tolist() for k in ("penalty", "fixed", "staging", "capacity", "qhat", "distance")},
            "fleet": a.fleet, "radius": a.radius, "meta": a.meta}
    (folder/f"{a.name}.json").write_text(json.dumps(data), encoding="utf-8")
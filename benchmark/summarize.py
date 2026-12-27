import bootstrap
import argparse
import csv
import json
import statistics as st
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
TITLES = {
    'direct_original':'Original direct MILP', 'direct_batched':'Batch-built direct MILP',
    'ordinary_root6':'Ordinary BD + root cuts', 'previous_primary':'Previous cached single-tree BD',
    'proposed':'Joint-oracle BD + capacity-price cuts',
    'without_price_cuts':'Joint-oracle BD without price cuts',
    'separate_oracles':'Capacity-price BD with separate oracles',
}
BASELINES = ['direct_original','direct_batched','ordinary_root6','previous_primary']


def solved(r):
    return (r['status'] in ('optimal','integer optimal solution','integer optimal, tolerance')
            and r.get('objective') is not None and r.get('lower_bound') is not None
            and abs(r['objective']-r['lower_bound']) <= 1e-4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', action='store_true', help='Use new runs instead of the stored validation results.')
    local = parser.parse_args().local
    source = ROOT if local else ROOT.parent/'reference'
    dest = ROOT.parent/'outputs'/('local' if local else 'reference')
    dest.mkdir(parents=True, exist_ok=True)
    rows = json.loads((source/'validation_results.json').read_text())
    protocol = json.loads((source/'validation_protocol.json').read_text())
    labels = list(protocol['methods'])
    assert len(rows) == 100*3*len(labels)
    assert len({(r['case_index'],r['repeat'],r['configuration']) for r in rows}) == len(rows)
    paired, spreads = [], []
    for i in range(100):
        rr = [r for r in rows if r['case_index']==i]
        assert len(rr) == 3*len(labels)
        item = dict(case_index=i, instance=rr[0]['instance'], family=rr[0]['family'], seed=rr[0]['seed'])
        values = [r['objective'] for r in rr if solved(r)]
        assert values and max(values)-min(values) <= 1e-4
        spreads.append(max(values)-min(values))
        for label in labels:
            selected = [r for r in rr if r['configuration']==label]
            assert {r['repeat'] for r in selected} == {0,1,2}
            item[label] = st.median(r['seconds'] for r in selected)
            item[label+'_solved'] = sum(solved(r) for r in selected)
        paired.append(item)
    with (dest/'paired_timings.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader(); writer.writerows(paired)
    means = {label:st.mean(p[label] for p in paired) for label in labels}
    complete = {label:all(p[label+'_solved']==3 for p in paired) for label in labels}
    metrics = {}
    for label in labels:
        rr = [r for r in rows if r['configuration']==label]
        metrics[label] = dict(title=TITLES[label], mean_seconds=means[label],
            completed_runs=sum(solved(r) for r in rr), all_complete=complete[label],
            proposed_reduction=100*(1-means['proposed']/means[label]) if complete['proposed'] and complete[label] else None,
            proposed_wins=sum(p['proposed'] < p[label] for p in paired),
            median_paired_ratio=st.median(p['proposed']/p[label] for p in paired),
            mean_callback_calls=st.mean(r.get('callback_calls',0) for r in rr),
            mean_assignment_calls=st.mean(r.get('assignment_calls',0) for r in rr),
            mean_initial_cuts=st.mean(r.get('initial_cuts',0) for r in rr),
            mean_cache_hits=st.mean(r.get('cache_hits',0) for r in rr),
            mean_construction_seconds=st.mean(r.get('construction_seconds',0) for r in rr),
            mean_recourse_seconds=st.mean(r.get('recourse_seconds',0) for r in rr))
    best_baseline = min((x for x in BASELINES if complete[x]), key=means.get)
    best_alternative = min((x for x in labels if x!='proposed' and complete[x]), key=means.get)
    groups = {family:{label:st.mean(p[label] for p in paired if p['family']==family) for label in labels}
              for family in dict.fromkeys(p['family'] for p in paired)}
    rng = np.random.default_rng(20261110)
    draw = rng.integers(0,25,(10000,25))
    ix = np.concatenate([np.array([i for i,p in enumerate(paired) if p['family']==g])[draw] for g in groups],axis=1)
    pb = np.array([p['proposed'] for p in paired])[ix].mean(axis=1)
    intervals = {}
    for label in BASELINES:
        b = np.array([p[label] for p in paired])[ix].mean(axis=1)
        intervals[label] = np.quantile(100*(1-pb/b),[.025,.975]).tolist()
    summary = dict(cases=100, runs=len(rows), methods=metrics, groups=groups,
        all_complete=all(complete.values()), max_objective_spread=max(spreads),
        selected_configuration=protocol['selected'], selected_options=protocol['options'],
        fastest_baseline=best_baseline, fastest_alternative=best_alternative,
        reduction_vs_fastest_baseline=metrics[best_baseline]['proposed_reduction'],
        reduction_vs_fastest_alternative=metrics[best_alternative]['proposed_reduction'],
        target_30_vs_baselines=all(complete.values()) and means['proposed']<=.7*means[best_baseline],
        target_30_vs_all_alternatives=all(complete.values()) and means['proposed']<=.7*means[best_alternative],
        seed_block_bootstrap=dict(seed=20261110,replicates=10000,percentile=95,intervals=intervals))
    (dest/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

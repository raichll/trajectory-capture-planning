"""Finite development sweep; frozen new-seed validation, all outcomes retained."""
import bootstrap
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import json
import time
import hashlib
import statistics as st
import argparse
import traceback
from solver import solve, direct_batched
from modules import solve as old_solve
from tuned_solver import direct, benders, save_instance, synthetic

SETTINGS = [
    dict(name='standard', size=[24,36,4], fleet=.6, activation=4),
    dict(name='scarce_fleet', size=[32,48,4], fleet=.35, activation=4),
    dict(name='costly_activation', size=[32,48,6], fleet=.8, activation=12),
    dict(name='priority_targets', size=[40,60,6], fleet=.6, activation=4),
]
CONFIGS = {
    'joint_price_r0':dict(joint=True, seed_cuts=True, root_rounds=0),
    'joint_price_r2':dict(joint=True, seed_cuts=True, root_rounds=2),
    'joint_price_r4':dict(joint=True, seed_cuts=True, root_rounds=4),
    'joint_price_r6':dict(joint=True, seed_cuts=True, root_rounds=6),
    'joint_price_r10':dict(joint=True, seed_cuts=True, root_rounds=10),
    'joint_plain_r6':dict(joint=True, seed_cuts=False, root_rounds=6),
    'separate_price_r2':dict(joint=False, seed_cuts=True, root_rounds=2),
    'separate_price_r4':dict(joint=False, seed_cuts=True, root_rounds=4),
    'separate_price_r6':dict(joint=False, seed_cuts=True, root_rounds=6),
}


def make_case(setting, seed):
    import numpy as np
    a = synthetic(seed, *setting['size'], fleet_fraction=setting['fleet'])
    a.fixed *= setting['activation']
    if setting['name'] == 'priority_targets':
        a.penalty = np.where(np.arange(a.shape[2])%3==0, 35., 20.)
    a.name = setting['name']+'-'+a.name
    a.meta['study_setting'] = setting
    return a


def dump(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2), encoding='utf-8')


def solved(r):
    return (r['status'] in ('optimal','integer optimal solution','integer optimal, tolerance')
        and r.get('objective') is not None and r.get('lower_bound') is not None
        and abs(r['objective']-r['lower_bound']) <= 1e-4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['development','validation'])
    p.add_argument('--retune', action='store_true',
                   help='Select a configuration from local development runs instead of the archived runs.')
    args = p.parse_args()
    result_path = ROOT/(args.phase+'_runs.jsonl')
    if result_path.exists():
        p.error('Existing runs found. Use a fresh working copy to rerun this phase.')
    if args.phase == 'development':
        assert not (ROOT/'protocol.json').exists()
        dump('protocol.json', dict(settings=SETTINGS, configs=CONFIGS,
            development_seeds=list(range(8101,8106)), development_repeats=2,
            validation_seeds=list(range(9101,9126)), validation_repeats=3,
            selection='Lowest mean of per-case median times over all 20 development cases; all runs must solve.',
            case_policy='Unchanged four business settings. First five seeds from the previous 100-case study are development cases. New validation seeds fixed now; no filtering by outcomes.',
            comparison='CPLEX 22.1.1, one thread, same tolerances, same input per method. Include batch-built direct MILP.',
            target='At least 30 percent mean time reduction relative to the fastest baseline; aspirational, not enforced by selecting cases.',
            solver_sha256=hashlib.sha256((ROOT/'solver.py').read_bytes()).hexdigest()))
        methods = dict(CONFIGS)
        methods.update(direct_original='direct', direct_batched='direct_batched', previous_primary='previous')
        seeds, repeats = range(8101,8106), 2
    else:
        reference = ROOT if args.retune else ROOT.parent/'reference'
        protocol = json.loads((reference/'protocol.json').read_text())
        assert hashlib.sha256((ROOT/'solver.py').read_bytes()).hexdigest() == protocol['solver_sha256']
        dev = json.loads((reference/'development_results.json').read_text())
        means = {}
        for label in CONFIGS:
            rr = [r for r in dev if r['configuration'] == label]
            if len(rr) == 40 and all(solved(r) for r in rr):
                means[label] = st.mean(st.median(r['seconds'] for r in rr if r['case_index'] == i) for i in range(20))
        assert means
        selected = min(means, key=means.get)
        if not args.retune:
            assert selected == json.loads((reference/'validation_protocol.json').read_text())['selected']
        options = CONFIGS[selected]
        methods = dict(direct_original='direct', direct_batched='direct_batched',
                       ordinary_root6='ordinary_root6', previous_primary='previous', proposed=options)
        if options['seed_cuts']:
            methods['without_price_cuts'] = dict(options, seed_cuts=False)
        if options['joint']:
            methods['separate_oracles'] = dict(options, joint=False)
        dump('validation_protocol.json', dict(selected=selected, options=options, methods=methods,
             development_means=means, seeds=protocol['validation_seeds'], repeats=3,
             all_cases_included=True, solver_sha256=protocol['solver_sha256']))
        seeds, repeats = protocol['validation_seeds'], 3
    rows = []
    instances = ROOT/(args.phase+'_instances')
    instances.mkdir(exist_ok=True)
    labels = list(methods)
    with result_path.open('x', encoding='utf-8') as log:
        for c, (setting, seed) in enumerate((s,seed) for s in SETTINGS for seed in seeds):
            a = make_case(setting, seed)
            save_instance(a, instances)
            for repeat in range(repeats):
                shift = (c+repeat)%len(labels)
                for label in labels[shift:]+labels[:shift]:
                    start = time.perf_counter()
                    config = methods[label]
                    try:
                        if config == 'direct': r = direct(a,30)
                        elif config == 'direct_batched': r = direct_batched(a,30)
                        elif config == 'previous': r = old_solve(a,cache=True,limit=30)
                        elif config == 'ordinary_root6': r = benders(a,'ordinary',30,options=dict(root_rounds=6))
                        else: r = solve(a,limit=30,**config)
                    except Exception:
                        r = dict(status='error', objective=None, lower_bound=None,
                                 seconds=time.perf_counter()-start, error=traceback.format_exc())
                    r.update(instance=a.name, case_index=c, family=setting['name'], seed=seed,
                             repeat=repeat, configuration=label)
                    rows.append(r); log.write(json.dumps(r)+'\n'); log.flush()
            recent = [r for r in rows if r['case_index'] == c]
            values = [r['objective'] for r in recent if solved(r)]
            assert values and max(values)-min(values) <= 1e-4
            print(args.phase, c+1, a.name, 'unsolved',sum(not solved(r) for r in recent), flush=True)
            dump(args.phase+'_progress.json', dict(cases=c+1,runs=len(rows)))
    dump(args.phase+'_results.json', rows)
    dump(args.phase+'_COMPLETE.json', dict(cases=c+1, runs=len(rows)))
    means = {label: st.mean(st.median(r['seconds'] for r in rows if r['case_index']==i and r['configuration']==label)
                          for i in range(c+1)) for label in labels}
    dump(args.phase+'_means.json', means)
    print(json.dumps(means, indent=2), flush=True)


if __name__ == '__main__':
    main()

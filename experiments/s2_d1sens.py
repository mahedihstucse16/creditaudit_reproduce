"""D1 against its own thresholds: a one-at-a-time sensitivity analysis.

Each setting changes one parameter of label_determinism from its default
(max_depth 6, holdout_pure 0.95, shallow_depth 4, threshold 0.995) and keeps
the others. For every setting we measure
  detection     the share of random rules on real attributes that D1 flags
                (the rule shapes of s2_failure.py where D1 is not saturated:
                three- and four-term conjunctions, four-clause disjunctions and
                ratio rules), and
  false alarms  critical findings on the real labels of DHL-614, GC-1000 and
                WDBC-569, and detection on LAR-24K, whose label is a rule.
Seeds 0..R-1 are the evaluation seeds of Section 4.4.

Output: results_s2/d1sens_runs.csv and results_s2/d1sens.json
"""
import json, os
import numpy as np, pandas as pd
from joblib import Parallel, delayed

import credaudit as CA
import s2_data as D
from s2_eval import wilson
from s2_failure import make_rule, numeric_columns

OUT = 'results_s2'
R = int(os.environ.get('S2_REPS', 50))
DEFAULT = dict(max_depth=6, holdout_pure=0.95, shallow_depth=4, threshold=0.995)
SETTINGS = [('default', {})] + [
    (f'{k}={v}', {k: v}) for k, vals in [('holdout_pure', [0.90, 0.98]),
                                         ('max_depth', [5, 7]),
                                         ('shallow_depth', [3, 5]),
                                         ('threshold', [0.99, 0.999])] for v in vals]
KINDS = ['conj3', 'conj4', 'disj4', 'ratio']


def run_settings(Xi, y, seed):
    out = {}
    for name, ch in SETTINGS:
        kw = dict(DEFAULT, **ch)
        out[name] = CA.label_determinism(Xi, y, random_state=seed, **kw).severity == 'critical'
    return out


def rule_job(key, kind, seed):
    X, _ = D.load(key)
    need = int(kind[4:]) if kind.startswith('conj') else (3 if kind == 'ratio' else 2)
    if len(numeric_columns(X)) < need:
        return []
    y, _ = make_rule(X, kind, np.random.RandomState(seed))
    Xi = pd.DataFrame(D.impute(X.values), columns=X.columns)
    return [dict(dataset=key, kind=kind, seed=seed, setting=s, critical=v)
            for s, v in run_settings(Xi, y, seed).items()]


def real_job(key, seed):
    X, y = D.load(key)
    Xi = pd.DataFrame(D.impute(X.values), columns=X.columns)
    return [dict(dataset=key, kind='own label', seed=seed, setting=s, critical=v)
            for s, v in run_settings(Xi, y, seed).items()]


def main():
    os.makedirs(OUT, exist_ok=True)
    keys = D.available()
    jobs = [delayed(rule_job)(k, kind, s) for k in keys for kind in KINDS for s in range(R)]
    jobs += [delayed(real_job)(k, s) for k in keys for s in range(R)]
    rows = [x for res in Parallel(n_jobs=-1, verbose=0)(jobs) for x in res]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'd1sens_runs.csv'), index=False)
    S = {}
    for setting, g in df.groupby('setting', sort=False):
        rec = {}
        for kind, h in g[g.kind != 'own label'].groupby('kind', sort=False):
            p, lo, hi = wilson(int(h.critical.sum()), len(h))
            rec[kind] = dict(rate=p, lo=lo, hi=hi, k=int(h.critical.sum()), n=len(h))
        for key, h in g[g.kind == 'own label'].groupby('dataset', sort=False):
            rec['own:' + key] = dict(k=int(h.critical.sum()), n=len(h))
        S[setting] = rec
    json.dump(dict(reps=R, default=DEFAULT, kinds=KINDS, datasets=keys, summary=S),
              open(os.path.join(OUT, 'd1sens.json'), 'w'), indent=1)
    for s, rec in S.items():
        print(s, {k: (f"{v['rate']:.2f}" if 'rate' in v else f"{v['k']}/{v['n']}") for k, v in rec.items()})


if __name__ == '__main__':
    main()

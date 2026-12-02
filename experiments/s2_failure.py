"""Step 2c: where the battery fails, measured.

Every case is a leak, or a rule, that the battery was not designed for. Each is
constructed, so the ground truth is exact and a check that returns 'ok' has
made a measurable false negative. Rates carry Wilson 95% intervals.

F1  D1 against the shape of the generating rule, on real features
F2  temporal leakage: a random split of drifting data
F3  a target-derived feature at increasing strength
F4  near-duplicates: oversampled copies with jitter

Output: results_s2/failure.json and results_s2/f*_runs.csv
"""
import json, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import cr_common as C
import credaudit as CA
import s2_data as D
from s2_eval import wilson

OUT = 'results_s2'
R = int(os.environ.get('S2_REPS', 50))


def rate(flags):
    flags = list(flags)
    p, lo, hi = wilson(int(sum(flags)), len(flags))
    return dict(rate=p, lo=lo, hi=hi, k=int(sum(flags)), n=len(flags))


def numeric_columns(X):
    return [c for c in X.columns if X[c].nunique() > 10]


# ------------------------------------------------------------------ F1
def _threshold(rng, v):
    return float(np.nanquantile(v, rng.uniform(0.25, 0.75)))


def make_rule(X, kind, rng):
    """Return (label vector, description). Labels with a positive rate outside
    [0.1, 0.9] are redrawn, so no rule is trivially detected by its imbalance."""
    cols = numeric_columns(X)
    V = D.impute(X[cols].values)
    for _ in range(200):
        if kind.startswith('conj'):
            t = int(kind[4:])
            f = rng.choice(len(cols), t, replace=False)
            lab = np.ones(len(V), bool)
            for j in f:
                lab &= (V[:, j] <= _threshold(rng, V[:, j])) if rng.rand() < .5 \
                    else (V[:, j] > _threshold(rng, V[:, j]))
        elif kind.startswith('disj'):
            m = int(kind[4:])
            lab = np.zeros(len(V), bool)
            for _ in range(m):
                a, b = rng.choice(len(cols), 2, replace=False)
                lab |= (V[:, a] > np.nanquantile(V[:, a], rng.uniform(.5, .85))) & \
                       (V[:, b] > np.nanquantile(V[:, b], rng.uniform(.5, .85)))
        elif kind == 'ratio':
            a, b, c = rng.choice(len(cols), 3, replace=False)
            den = np.where(np.abs(V[:, b]) > 1e-9, V[:, b], np.nan)
            r = V[:, a] / den
            if not np.isfinite(r).all():
                continue
            lab = (r <= np.quantile(r, rng.uniform(.3, .7))) & (V[:, c] <= _threshold(rng, V[:, c]))
        elif kind == 'oblique':
            f = rng.choice(len(cols), 3, replace=False)
            Z = (V[:, f] - V[:, f].mean(0)) / (V[:, f].std(0) + 1e-12)
            w = rng.normal(size=3)
            s = Z @ w
            lab = s > np.quantile(s, rng.uniform(.3, .7))
        elif kind.startswith('noise'):
            p = float(kind[5:]) / 100
            y0, _ = make_rule(X, 'conj2', rng)
            flip = rng.rand(len(y0)) < p
            return np.where(flip, 1 - y0, y0).astype(int), kind
        else:
            raise ValueError(kind)
        if 0.1 <= lab.mean() <= 0.9:
            return lab.astype(int), kind
    raise RuntimeError(f'could not draw a non-degenerate {kind} rule')


F1_KINDS = ['conj1', 'conj2', 'conj3', 'conj4', 'disj2', 'disj3', 'disj4', 'disj6',
            'ratio', 'oblique', 'noise1', 'noise2', 'noise5']


def f1_one(key, kind, seed):
    X, _ = D.load(key)
    need = int(kind[4:]) if kind.startswith('conj') else (3 if kind in ('ratio', 'oblique') else 2)
    if len(numeric_columns(X)) < need:
        return None                    # this dataset cannot carry a rule of this shape
    rng = np.random.RandomState(seed)
    y, _ = make_rule(X, kind, rng)
    Xi = pd.DataFrame(D.impute(X.values), columns=X.columns)
    if os.environ.get('S2_D1_ORIGINAL'):          # the original criterion, for comparison
        f = CA.label_determinism(Xi, y, random_state=seed, max_depth=4, holdout_pure=2.0)
    else:
        f = CA.label_determinism(Xi, y, random_state=seed)
    return dict(dataset=key, kind=kind, seed=seed, severity=f.severity,
                accuracy=f.detail['accuracy'], depth=f.detail['depth'])


def f1_real(key, seed):
    """D1 on the dataset's own label: every real label should come back 'ok'."""
    X, y = D.load(key)
    Xi = pd.DataFrame(D.impute(X.values), columns=X.columns)
    f = CA.label_determinism(Xi, y, random_state=seed)
    return dict(dataset=key, seed=seed, severity=f.severity, accuracy=f.detail['accuracy'])


# ------------------------------------------------------------------ F2
def drifting(n, seed, drift=1.5):
    """Concept drift: the decision boundary rotates with time t in [0, 1]."""
    rng = np.random.RandomState(seed)
    t = np.sort(rng.rand(n))
    X = rng.normal(size=(n, 6))
    X[:, 0] += 1.5 * t                         # covariate shift as well
    ang = drift * t
    s = np.cos(ang) * X[:, 1] + np.sin(ang) * X[:, 2] + 0.5 * X[:, 3]
    y = (s + rng.normal(scale=.5, size=n) > np.quantile(s, .7)).astype(int)
    return np.column_stack([X, t]), y


def f2_one(seed):
    X, y = drifting(3000, seed)
    cut = int(.8 * len(y))
    out = {}
    for proto in ('random', 'temporal'):
        if proto == 'random':
            a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
        else:
            a, b, ya, yb = X[:cut], X[cut:], y[:cut], y[cut:]
        m = HistGradientBoostingClassifier(random_state=seed).fit(a, ya)
        out[proto + '_auc'] = roc_auc_score(yb, m.predict_proba(b)[:, 1])
        if proto == 'random':
            out['d2'] = CA.partition_overlap(a, b).severity == 'critical'
            out['d2b'] = CA.interpolation_overlap(a, ya, b, yb).severity == 'critical'
            out['d1'] = CA.label_determinism(pd.DataFrame(X), y, random_state=seed).severity == 'critical'
    out['inflation_auc_pp'] = 100 * (out['random_auc'] - out['temporal_auc'])
    out['any'] = out['d2'] or out['d2b'] or out['d1']
    out['seed'] = seed
    return out


# ------------------------------------------------------------------ F3
F3_STRENGTH = [0.5, 1, 2, 3, 4, 6, 8]


def f3_one(key, delta, seed):
    """Add f = delta * y + N(0, 1): a variable recorded after the outcome."""
    X, y = D.load(key)
    rng = np.random.RandomState(seed)
    Xi = pd.DataFrame(D.impute(X.values), columns=X.columns)
    Xl = Xi.copy()
    Xl['post_outcome'] = delta * y + rng.normal(size=len(y))
    a, b, ya, yb = train_test_split(Xl.values, y, test_size=.2, stratify=y, random_state=seed)
    m1 = HistGradientBoostingClassifier(random_state=seed).fit(a, ya)
    m0 = HistGradientBoostingClassifier(random_state=seed).fit(a[:, :-1], ya)
    auc1 = roc_auc_score(yb, m1.predict_proba(b)[:, 1])
    auc0 = roc_auc_score(yb, m0.predict_proba(b[:, :-1])[:, 1])
    f1 = CA.label_determinism(Xl, y, random_state=seed)
    f4 = CA.trivial_baselines(Xl, y)
    return dict(dataset=key, delta=delta, seed=seed,
                d1=f1.severity == 'critical', d1_warn=f1.severity != 'ok',
                d1_acc=f1.detail['accuracy'],
                d4_names_leak=f4.detail['rule'].startswith('post_outcome'),
                d4_acc=f4.detail['best_rule_acc'],
                auc_with=auc1, auc_without=auc0, inflation_auc_pp=100 * (auc1 - auc0))


# ------------------------------------------------------------------ F4
F4_EPS = [0.0, 1e-9, 1e-6, 1e-4, 1e-2]


def f4_one(key, eps, seed):
    """Leaky random oversampling, then jitter every copied row by eps * sd."""
    X, y = D.load(key)
    Xf = D.impute(X.values)
    rng = np.random.RandomState(seed)
    Xs, ys = C.rs_random_over(Xf, y, seed=seed)
    n0 = len(y)
    sd = Xf.std(0) + 1e-12
    Xs = Xs.copy()
    Xs[n0:] += eps * sd * rng.normal(size=Xs[n0:].shape)
    a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)  # split seed independent of the resampler's
    f2 = CA.partition_overlap(a, b)
    f2b = CA.interpolation_overlap(a, ya, b, yb)
    m = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(a, ya)
    acc = accuracy_score(yb, m.predict(b))
    return dict(dataset=key, eps=eps, seed=seed, d2=f2.severity == 'critical',
                d2_frac=f2.detail['fraction'], d2b=f2b.severity == 'critical',
                d2b_frac=f2b.detail['fraction'], leaky_acc=acc)


# ------------------------------------------------------------------ driver
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    keys = D.available()
    which = sys.argv[1:] or ['F1', 'F2', 'F3', 'F4']
    path = f'{OUT}/failure.json'
    S = json.load(open(path)) if os.path.exists(path) else {}
    S['reps'] = R
    par = Parallel(n_jobs=2)

    if 'F1' in which:
        rows = [r for r in par(delayed(f1_one)(k, kind, s) for k in keys for kind in F1_KINDS
                               for s in range(R)) if r]
        df = pd.DataFrame(rows)
        df.to_csv(f'{OUT}/f1_runs{"_original" if os.environ.get("S2_D1_ORIGINAL") else ""}.csv', index=False)
        real = pd.DataFrame(par(delayed(f1_real)(k, s) for k in keys for s in range(R)))
        key1 = 'F1_original' if os.environ.get('S2_D1_ORIGINAL') else 'F1'
        S[key1] = {kind: dict(**rate(g.severity == 'critical'), datasets=int(g.dataset.nunique()))
                   for kind, g in df.groupby('kind', sort=False)}
        if os.environ.get('S2_D1_ORIGINAL'):
            print('F1 original', {k: round(v['rate'], 2) for k, v in S[key1].items()})
            json.dump(S, open(path, 'w'), indent=1)
            raise SystemExit
        S['F1_by_dataset'] = {f'{k}|{kind}': rate(g.severity == 'critical')
                              for (k, kind), g in df.groupby(['dataset', 'kind'], sort=False)}
        S['F1_real_labels'] = {k: dict(**rate(g.severity == 'critical'),
                                       max_acc=float(g.accuracy.max()))
                               for k, g in real.groupby('dataset')}
        print('F1', {k: round(v['rate'], 2) for k, v in S['F1'].items()})

    if 'F2' in which:
        df = pd.DataFrame(par(delayed(f2_one)(s) for s in range(R)))
        df.to_csv(f'{OUT}/f2_runs.csv', index=False)
        S['F2'] = dict(any=rate(df['any']), d2=rate(df.d2), d2b=rate(df.d2b), d1=rate(df.d1),
                       random_auc=float(df.random_auc.mean()), temporal_auc=float(df.temporal_auc.mean()),
                       inflation_auc_pp=float(df.inflation_auc_pp.mean()),
                       inflation_sd=float(df.inflation_auc_pp.std(ddof=1)))
        print('F2', S['F2']['any'], round(S['F2']['inflation_auc_pp'], 1))

    if 'F3' in which:
        df = pd.DataFrame(par(delayed(f3_one)(k, d, s) for k in keys for d in F3_STRENGTH
                              for s in range(R)))
        df.to_csv(f'{OUT}/f3_runs.csv', index=False)
        S['F3'] = {str(d): dict(d1=rate(g.d1), d1_any=rate(g.d1_warn), d4_names_leak=rate(g.d4_names_leak),
                                inflation_auc_pp=float(g.inflation_auc_pp.mean()),
                                auc_with=float(g.auc_with.mean()))
                   for d, g in df.groupby('delta')}
        print('F3', {d: (round(v['d1']['rate'], 2), round(v['inflation_auc_pp'], 1)) for d, v in S['F3'].items()})

    if 'F4' in which:
        df = pd.DataFrame(par(delayed(f4_one)(k, e, s) for k in keys for e in F4_EPS
                              for s in range(R)))
        df.to_csv(f'{OUT}/f4_runs.csv', index=False)
        S['F4'] = {f'{e:g}': dict(d2=rate(g.d2), d2b=rate(g.d2b), any=rate(g.d2 | g.d2b),
                                  leaky_acc=float(g.leaky_acc.mean()))
                   for e, g in df.groupby('eps')}
        print('F4', {e: round(v['any']['rate'], 2) for e, v in S['F4'].items()})

    json.dump(S, open(path, 'w'), indent=1)

"""Leak patterns beyond full balancing before an 80/20 split (referee point M4).

On every available dataset, with R seeded replicates, each pattern is applied as a
leak (resample, then partition) and correctly (partition, then resample training only):

  P1 partial    SMOTE and random oversampling to a 1:2 minority:majority ratio
  P2 kfold      resampling the whole data before 5-fold cross-validation; flagged if any
                fold is critical (credaudit.fold_integrity / fold_interpolation)
  P3 transform  leaky SMOTE followed by a monotone non-affine transform fitted on the
                training partition (quantile to normal; log1p on non-negative columns),
                which moves interpolated rows off their segments
  P4 smote_nc   SMOTE-NC: continuous columns interpolated, binary and one-hot columns set
                to the most frequent value among the k neighbours; D2b run on all columns
                and on continuous columns only
  P5 borderline Borderline-SMOTE-1: only minority rows in danger are interpolated

Output: results_s2/patterns.json and results_s2/patterns_runs.csv
"""
import json, os
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

import cr_common as C
import credaudit as CA
import s2_data as D
from s2_eval import wilson

OUT = 'results_s2'
R = int(os.environ.get('S2_REPS', 30))


def _counts(y):
    m = C._minority(y)
    return m, int((y == m).sum()), int((y != m).sum())


def smote_ratio(X, y, seed, ratio=0.5, k=5):
    rng = np.random.RandomState(seed)
    m, nm, nM = _counts(y)
    syn = C._smote_core(X[y == m], max(0, int(ratio * nM) - nm), k, rng)
    return np.vstack([X, syn]), np.concatenate([y, np.full(len(syn), m)])


def over_ratio(X, y, seed, ratio=0.5):
    rng = np.random.RandomState(seed)
    m, nm, nM = _counts(y)
    idx = np.arange(len(y))
    extra = rng.choice(idx[y == m], size=max(0, int(ratio * nM) - nm), replace=True)
    k = np.concatenate([idx, extra])
    return X[k], y[k]


def smote_nc(X, y, seed, k=5):
    rng = np.random.RandomState(seed)
    m, nm, nM = _counts(y)
    Xm = X[y == m]
    cont = CA.continuous_columns(X)
    kk = min(k, len(Xm) - 1)
    if kk < 1 or nM <= nm:
        return X, y
    # SMOTE-NC distance: Euclidean on continuous columns plus the median continuous s.d.
    # for every categorical mismatch (Chawla et al., 2002)
    med = np.median(Xm[:, cont].std(0)) if cont.any() else 1.0
    Z = np.hstack([Xm[:, cont], Xm[:, ~cont] * med / np.sqrt(2)])
    _, ind = NearestNeighbors(n_neighbors=kk + 1).fit(Z).kneighbors(Z)
    n_new = nM - nm
    base = rng.randint(0, len(Xm), n_new)
    pick = rng.randint(1, kk + 1, n_new)
    nbr = ind[base, pick]
    gap = rng.rand(n_new, 1)
    syn = Xm[base].copy()
    syn[:, cont] = Xm[base][:, cont] + gap * (Xm[nbr][:, cont] - Xm[base][:, cont])
    # categorical: most frequent value among the k neighbours of the base row
    neigh = Xm[ind[base, 1:]][:, :, ~cont]            # n_new x k x n_cat
    syn[:, ~cont] = (neigh.mean(1) >= 0.5).astype(float) if (~cont).any() else syn[:, ~cont]
    return np.vstack([X, syn]), np.concatenate([y, np.full(n_new, m)])


def borderline_smote(X, y, seed, k=5, m_nn=10):
    rng = np.random.RandomState(seed)
    m, nm, nM = _counts(y)
    Xm = X[y == m]
    _, ind = NearestNeighbors(n_neighbors=m_nn + 1).fit(X).kneighbors(Xm)
    n_maj = (y[ind[:, 1:]] != m).sum(1)
    danger = (n_maj >= m_nn / 2) & (n_maj < m_nn)
    if danger.sum() == 0 or nM <= nm:
        return C.rs_smote(X, y, seed, k)
    kk = min(k, len(Xm) - 1)
    _, indm = NearestNeighbors(n_neighbors=kk + 1).fit(Xm).kneighbors(Xm)
    dz = np.where(danger)[0]
    n_new = nM - nm
    base = dz[rng.randint(0, len(dz), n_new)]
    nbr = indm[base, rng.randint(1, kk + 1, n_new)]
    gap = rng.rand(n_new, 1)
    syn = Xm[base] + gap * (Xm[nbr] - Xm[base])
    return np.vstack([X, syn]), np.concatenate([y, np.full(n_new, m)])


def checks(a, ya, b, yb, cont=None):
    f2 = CA.partition_overlap(a, b)
    f2b = CA.interpolation_overlap(a, ya, b, yb)
    out = dict(d2=f2.severity == 'critical', d2b=f2b.severity == 'critical')
    if cont is not None:
        g = CA.interpolation_overlap(a, ya, b, yb, columns=cont)
        out['d2b_cont'] = g.severity == 'critical'
        out['d2b_cont_applicable'] = g.detail.get('applicable', True)
    out['any'] = out['d2'] or out['d2b'] or out.get('d2b_cont', False)
    return out


def split_pair(X, y, rs, seed):
    Xf = D.impute(X)
    Xs, ys = rs(Xf, y, seed)
    leaky = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)  # split seed independent of the resampler's
    a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed + 7919)  # split seed independent of the resampler's
    a, b = D.impute(a, b)
    a, ya = rs(a, ya, seed)
    return leaky, (a, b, ya, yb)


def one(key, pattern, variant, seed):
    X, y = D.load(key)
    X = X.values.astype(float)
    rows = []
    rec = lambda proto, d: rows.append(dict(dataset=key, pattern=pattern, variant=variant, seed=seed,
                                            protocol=proto, **d))
    if pattern == 'partial':
        rs = smote_ratio if variant == 'SMOTE' else over_ratio
        (a, b, ya, yb), (c, d, yc, yd) = split_pair(X, y, rs, seed)
        rec('leaky', checks(a, ya, b, yb)); rec('correct', checks(c, yc, d, yd))
    elif pattern == 'kfold':
        rs = {'SMOTE': C.rs_smote, 'RandomOver': C.rs_random_over}[variant]
        Xf = D.impute(X)
        Xs, ys = rs(Xf, y, seed=seed)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + 7919)  # split seed independent of the resampler's
        f2, f2b = CA.fold_integrity(Xs, ys, cv), CA.fold_interpolation(Xs, ys, cv)
        rec('leaky', dict(d2=f2.severity == 'critical', d2b=f2b.severity == 'critical',
                          any=f2.severity == 'critical' or f2b.severity == 'critical'))
        flag2 = flag2b = False                     # correct: resample inside each training fold
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + 7919).split(X, y):  # split seed independent of the resampler's
            a, b = D.impute(X[tr], X[te])
            a, ya = rs(a, y[tr], seed=seed)
            flag2 |= CA.partition_overlap(a, b).severity == 'critical'
            flag2b |= CA.interpolation_overlap(a, ya, b, y[te]).severity == 'critical'
        rec('correct', dict(d2=flag2, d2b=flag2b, any=flag2 or flag2b))
    elif pattern == 'transform':
        (a, b, ya, yb), _ = split_pair(X, y, lambda X_, y_, s: C.rs_smote(X_, y_, seed=s), seed)
        if variant == 'quantile':
            qt = QuantileTransformer(n_quantiles=min(100, len(a)), output_distribution='normal',
                                     random_state=seed).fit(a)
            a2, b2 = qt.transform(a), qt.transform(b)
        else:
            nonneg = (a.min(0) >= 0) & (b.min(0) >= 0)
            a2, b2 = a.copy(), b.copy()
            a2[:, nonneg], b2[:, nonneg] = np.log1p(a[:, nonneg]), np.log1p(b[:, nonneg])
        rec('leaky_untransformed', checks(a, ya, b, yb)); rec('leaky', checks(a2, ya, b2, yb))
    elif pattern == 'smote_nc':
        cont = CA.continuous_columns(D.impute(X))
        (a, b, ya, yb), (c, d, yc, yd) = split_pair(X, y, smote_nc, seed)
        rec('leaky', checks(a, ya, b, yb, cont)); rec('correct', checks(c, yc, d, yd, cont))
    elif pattern == 'borderline':
        (a, b, ya, yb), (c, d, yc, yd) = split_pair(X, y, borderline_smote, seed)
        rec('leaky', checks(a, ya, b, yb)); rec('correct', checks(c, yc, d, yd))
    return rows


PLAN = [('partial', 'SMOTE'), ('partial', 'RandomOver'), ('kfold', 'SMOTE'), ('kfold', 'RandomOver'),
        ('transform', 'quantile'), ('transform', 'log1p'), ('smote_nc', 'SMOTE-NC'),
        ('borderline', 'Borderline-SMOTE')]

if __name__ == '__main__':
    keys = D.available()
    res = Parallel(n_jobs=2)(delayed(one)(k, p, v, s) for k in keys for p, v in PLAN for s in range(R))
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(f'{OUT}/patterns_runs.csv', index=False)
    summ = {}
    for (p, v, proto), g in df.groupby(['pattern', 'variant', 'protocol'], sort=False):
        e = {}
        for col in ('d2', 'd2b', 'd2b_cont', 'any'):
            if col in g and g[col].notna().any():
                x = g[col].dropna().astype(bool)
                r_, lo, hi = wilson(int(x.sum()), len(x))
                e[col] = dict(rate=r_, lo=lo, hi=hi, k=int(x.sum()), n=len(x))
        if 'd2b_cont_applicable' in g:
            e['cont_not_applicable'] = sorted(g[~g.d2b_cont_applicable.astype(bool)].dataset.unique().tolist())
        e['by_dataset'] = {k: float(gg['any'].mean()) for k, gg in g.groupby('dataset')}
        summ[f'{p}|{v}|{proto}'] = e
        print(f"{p:10s} {v:17s} {proto:20s} any {e['any']['k']:3d}/{e['any']['n']} "
              + ' '.join(f"{c} {e[c]['rate']:.2f}" for c in ('d2', 'd2b', 'd2b_cont') if c in e)
              + f"  {e['by_dataset']}")
    json.dump(dict(reps=R, datasets=keys, results=summ), open(f'{OUT}/patterns.json', 'w'), indent=1)

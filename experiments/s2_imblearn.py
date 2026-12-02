"""The injected-leak experiment with imbalanced-learn's resamplers (referee M4).

The main experiments implement the resamplers directly. Here the leaky and correct
protocols are repeated with imbalanced-learn, as practitioners use it: SMOTE, ADASYN,
SMOTE-NC (binary and one-hot columns declared categorical), Borderline-SMOTE, SVM-SMOTE,
K-means SMOTE and random oversampling. D2, D2b on all columns and D2b on continuous
columns only are run on each partition. A resampler that fails on a dataset (K-means
SMOTE needs clusters with enough minority rows) is recorded as failed, not dropped.
Output: results_s2/imblearn.json
"""
import json, os, warnings
import numpy as np
from sklearn.model_selection import train_test_split
import credaudit as CA
import s2_data as D
from s2_eval import wilson

warnings.filterwarnings('ignore')
R = int(os.environ.get('S2_REPS', 30))


def samplers(seed, cat_idx):
    import imblearn.over_sampling as O
    s = {'RandomOverSampler': O.RandomOverSampler(random_state=seed),
         'SMOTE': O.SMOTE(random_state=seed),
         'ADASYN': O.ADASYN(random_state=seed),
         'BorderlineSMOTE': O.BorderlineSMOTE(random_state=seed),
         'SVMSMOTE': O.SVMSMOTE(random_state=seed),
         'KMeansSMOTE': O.KMeansSMOTE(random_state=seed, cluster_balance_threshold=0.1)}
    if 0 < len(cat_idx):
        s['SMOTENC'] = O.SMOTENC(categorical_features=cat_idx, random_state=seed)
    return s


def checks(a, ya, b, yb, cont):
    return dict(d2=CA.partition_overlap(a, b).severity == 'critical',
                d2b=CA.interpolation_overlap(a, ya, b, yb).severity == 'critical',
                d2b_cont=CA.interpolation_overlap(a, ya, b, yb, columns=cont).severity == 'critical')


def run(key):
    X, y = D.load(key)
    X = X.values.astype(float)
    Xf = D.impute(X)
    cont = CA.continuous_columns(Xf)
    cat_idx = list(np.where(~cont)[0])
    if len(cat_idx) == X.shape[1]:
        cat_idx = []                                    # SMOTE-NC needs a continuous column
    rec = {}
    for seed in range(R):
        for name, rs in samplers(seed, cat_idx).items():
            try:
                Xs, ys = rs.fit_resample(Xf, y)
                a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)
                lk = checks(a, ya, b, yb, cont)
                a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed + 7919)
                a, b = D.impute(a, b)
                a, ya = samplers(seed, cat_idx)[name].fit_resample(a, ya)
                ok = checks(a, ya, b, yb, cont)
            except Exception as e:                       # noqa: BLE001
                rec.setdefault(name, {}).setdefault('failed', []).append(f'{type(e).__name__}: {str(e)[:120]}')
                continue
            for proto, d in (('leaky', lk), ('correct', ok)):
                for c, v in d.items():
                    rec.setdefault(name, {}).setdefault(proto, {}).setdefault(c, []).append(bool(v))
    # practitioners often pass one random_state to both calls: partial SMOTE (1:2) with a shared seed
    import imblearn.over_sampling as O
    m_, n_m = np.unique(y, return_counts=True)
    if n_m.min() < 0.5 * n_m.max():
        for nm_, off in (('shared seed', 0), ('independent seeds', 7919)):
            for seed in range(R):
                Xs, ys = O.SMOTE(sampling_strategy=0.5, random_state=seed).fit_resample(Xf, y)
                a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + off)
                rec.setdefault(f'partial SMOTE, {nm_}', {}).setdefault('leaky', {}).setdefault('d2b', []).append(
                    CA.interpolation_overlap(a, ya, b, yb).severity == 'critical')
    out = {}
    for name, d in rec.items():
        out[name] = {'failed': len(d.get('failed', [])), 'failure_examples': d.get('failed', [])[:2]}
        for proto in ('leaky', 'correct'):
            for c, v in d.get(proto, {}).items():
                r, lo, hi = wilson(int(sum(v)), len(v))
                out[name][f'{proto}_{c}'] = dict(rate=r, lo=lo, hi=hi, k=int(sum(v)), n=len(v))
    return out


if __name__ == '__main__':
    import imblearn
    res = {k: run(k) for k in D.available()}
    json.dump(dict(reps=R, imblearn=imblearn.__version__, results=res),
              open('results_s2/imblearn.json', 'w'), indent=1)
    for k, d in res.items():
        for name, v in d.items():
            print(k, name, {kk: round(vv['rate'], 2) for kk, vv in v.items() if isinstance(vv, dict)}, 'failed', v['failed'])

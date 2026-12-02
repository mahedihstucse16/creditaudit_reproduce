"""D2 and D2b on data with natural duplicates or mostly discrete attributes (referee M5).

For each duplicate-prone dataset and R replicates: a correct 80/20 partition without
resampling, a correct partition with SMOTE applied to the training part, and, as a
positive control, leaky random oversampling. D2 is run with its fixed 1% threshold and
duplication-aware (baseline=True); D2b on all columns and on continuous columns only.
Output: results_s2/dupfa.json
"""
import json, os
import numpy as np
from sklearn.model_selection import train_test_split
import cr_common as C
import credaudit as CA
import s2_data as D
from s2_eval import wilson

R = int(os.environ.get('S2_REPS', 50))


def run(key):
    X, y = D.load(key)
    X = X.values.astype(float)
    Xf = D.impute(X)
    cont = CA.continuous_columns(Xf)
    dup_rate = 1 - len(np.unique(Xf, axis=0)) / len(Xf)
    rec = {}
    def add(cond, name, flag):
        rec.setdefault(cond, {}).setdefault(name, []).append(bool(flag))
    for seed in range(R):
        a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed + 7919)
        a, b = D.impute(a, b)
        for cond, (A, yA) in (('correct, no resampling', (a, ya)),
                              ('correct, SMOTE on training', C.rs_smote(a, ya, seed=seed))):
            add(cond, 'D2', CA.partition_overlap(A, b).severity == 'critical')
            add(cond, 'D2 duplication-aware', CA.partition_overlap(A, b, baseline=True).severity == 'critical')
            add(cond, 'D2 source-aware', CA.partition_overlap(A, b, source=Xf).severity == 'critical')
            add(cond, 'D2b', CA.interpolation_overlap(A, yA, b, yb).severity == 'critical')
            add(cond, 'D2b continuous', CA.interpolation_overlap(A, yA, b, yb, columns=cont).severity == 'critical')
        Xs, ys = C.rs_random_over(Xf, y, seed=seed)
        a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)
        add('leaky random oversampling', 'D2', CA.partition_overlap(a, b).severity == 'critical')
        add('leaky random oversampling', 'D2 duplication-aware',
            CA.partition_overlap(a, b, baseline=True).severity == 'critical')
        add('leaky random oversampling', 'D2 source-aware', CA.partition_overlap(a, b, source=Xf).severity == 'critical')
        Xs, ys = C.rs_smote(Xf, y, seed=seed)
        a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)
        add('leaky SMOTE', 'D2b', CA.interpolation_overlap(a, ya, b, yb).severity == 'critical')
    out = dict(n=len(y), columns=int(X.shape[1]), continuous=int(cont.sum()), duplicate_rows=float(dup_rate))
    for cond, d in rec.items():
        out[cond] = {}
        for name, v in d.items():
            r, lo, hi = wilson(int(sum(v)), len(v))
            out[cond][name] = dict(rate=r, lo=lo, hi=hi, k=int(sum(v)), n=len(v))
    return out


if __name__ == '__main__':
    res = {k: run(k) for k in D.available_fa()}
    json.dump(dict(reps=R, results=res), open('results_s2/dupfa.json', 'w'), indent=1)
    print(json.dumps(res, indent=1)[:3000])

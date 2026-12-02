"""Shared versus independent seeds for the resampler and the split.

With the split seeded like the resampler, NumPy's correlated streams can send the parents
of synthetic rows to the evaluation partition, where D2b cannot use them. Measured for
full and partial (1:2) SMOTE on every available dataset, R replicates each.
Output: results_s2/seedcheck.json
"""
import json, os
import numpy as np
from sklearn.model_selection import train_test_split
import cr_common as C
import credaudit as CA
import s2_data as D
import s2_patterns as P
from s2_eval import wilson

R = int(os.environ.get('S2_REPS', 30))
out = {}
for key in D.available():
    X, y = D.load(key)
    X = D.impute(X.values.astype(float))
    for form, rs in (('full', lambda X_, y_, s: C.rs_smote(X_, y_, seed=s)), ('partial', P.smote_ratio)):
        m, nm, nM = P._counts(y)
        if form == 'partial' and nm >= 0.5 * nM:
            continue
        for name, off in (('shared', 0), ('independent', 7919)):
            rows, flagged = [], 0
            for seed in range(R):
                Xs, ys = rs(X, y, seed)
                a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + off)
                f = CA.interpolation_overlap(a, ya, b, yb)
                rows.append(f.detail['interpolated']); flagged += f.severity == 'critical'
            r_, lo, hi = wilson(int(flagged), R)
            out[f'{key}|{form}|{name}'] = dict(interpolated_total=int(sum(rows)), flagged=int(flagged), runs=R,
                                               rate=r_, lo=lo, hi=hi)
            print(key, form, name, out[f'{key}|{form}|{name}'], flush=True)
# the GC-1000 ten-replicate illustration used in the text
gc = {}
X, y = D.load('GC-1000'); X = D.impute(X.values.astype(float))
for name, off in (('shared', 0), ('independent', 7919)):
    rows = []
    for seed in range(10):
        Xs, ys = P.smote_ratio(X, y, seed)
        a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + off)
        rows.append(CA.interpolation_overlap(a, ya, b, yb).detail['interpolated'])
    gc[name] = dict(interpolated_per_run=rows, total=int(sum(rows)), runs=10)
json.dump(dict(reps=R, by_case=out, **gc), open('results_s2/seedcheck.json', 'w'), indent=1)

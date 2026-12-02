"""D2b against the precision at which partitions are stored.

A partition shared as CSV with a few decimals, or kept as float32, moves a
synthetic row off the segment between its parents by up to half a unit in the
last stored digit. This script writes leaky and correct SMOTE partitions at
reduced precision, reads them back, and runs D2b at the default tolerance and
at tau = 1e-4 and 1e-3.

Storage formats
  float64  the arrays in memory (reference)
  float32  cast to single precision and back
  csv6/4/2 every value written with 6, 4 or 2 decimals (pandas to_csv with
           float_format), then read back with pandas

Output: results_s2/precision_runs.csv and results_s2/precision.json
"""
import io, json, os
import numpy as np, pandas as pd
from joblib import Parallel, delayed

import credaudit as CA
import s2_data as D
from s2_eval import partitions, wilson

OUT = 'results_s2'
R = int(os.environ.get('S2_REPS', 20))
SAMPLERS = ['SMOTE', 'ADASYN']
FORMATS = ['float64', 'float32', 'csv6', 'csv4', 'csv2']
TAUS = [1e-6, 1e-4, 1e-3]


def store(A, fmt):
    A = np.asarray(A, dtype=np.float64)
    if fmt == 'float64':
        return A
    if fmt == 'float32':
        return A.astype(np.float32).astype(np.float64)
    d = int(fmt[3:])
    buf = io.StringIO()
    pd.DataFrame(A).to_csv(buf, index=False, float_format=f'%.{d}f')
    buf.seek(0)
    return pd.read_csv(buf).values.astype(np.float64)


def one(key, sampler, seed):
    X, y = D.load(key)
    leaky, correct = partitions(X.values, y, sampler, seed)
    out = []
    for proto, (a, ya, b, yb) in (('leaky', leaky), ('correct', correct)):
        for fmt in FORMATS:
            sa, sb = store(a, fmt), store(b, fmt)
            for tau in TAUS:
                f = CA.interpolation_overlap(sa, ya, sb, yb, tol=tau)
                g = CA.partition_overlap(sa, sb)
                out.append(dict(dataset=key, sampler=sampler, seed=seed, protocol=proto,
                                fmt=fmt, tau=tau, d2b=f.severity == 'critical',
                                d2b_frac=f.detail['fraction'],
                                d2=g.severity == 'critical', d2_frac=g.detail['fraction']))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    keys = D.available()
    jobs = [(k, s, r) for k in keys for s in SAMPLERS for r in range(R)]
    rows = [x for res in Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs) for x in res]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'precision_runs.csv'), index=False)
    S = {}
    for (proto, fmt, tau), g in df.groupby(['protocol', 'fmt', 'tau'], sort=False):
        p, lo, hi = wilson(int(g.d2b.sum()), len(g))
        S.setdefault(proto, {}).setdefault(fmt, {})[f'{tau:g}'] = dict(
            rate=p, lo=lo, hi=hi, k=int(g.d2b.sum()), n=len(g),
            d2_or_d2b=float((g.d2 | g.d2b).mean()))
    by_ds = {}
    for (proto, fmt, tau, k), g in df.groupby(['protocol', 'fmt', 'tau', 'dataset'], sort=False):
        by_ds.setdefault(proto, {}).setdefault(fmt, {}).setdefault(f'{tau:g}', {})[k] = float(g.d2b.mean())
    json.dump(dict(reps=R, samplers=SAMPLERS, datasets=keys, summary=S, by_dataset=by_ds),
              open(os.path.join(OUT, 'precision.json'), 'w'), indent=1)
    for proto in S:
        for fmt in FORMATS:
            print(proto, fmt, {t: f"{v['k']}/{v['n']}" for t, v in S[proto][fmt].items()})


if __name__ == '__main__':
    main()

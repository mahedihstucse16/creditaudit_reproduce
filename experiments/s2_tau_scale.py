"""D2b's tolerance tau and its cost at scale (referee questions).

tau   For leaky SMOTE partitions, correct SMOTE partitions and leaky random oversampling
      whose copies were jittered by eps standard deviations, the smallest relative
      residual r / |B - A| over same-class neighbour pairs is computed once per test row;
      detection and false-alarm rates then follow for every tau in TAUS.
scale D2b's wall time and peak memory on synthetic data with n training rows and d
      columns, d = 20 continuous or 20 continuous + 100 one-hot.

Output: results_s2/tau_scale.json
"""
import json, os, time, tracemalloc
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

import cr_common as C
import credaudit as CA
import s2_data as D
from s2_eval import wilson

TAUS = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
R = int(os.environ.get('S2_REPS', 20))


def min_ratio(Xtr, Xte, k=10, batch=512):
    """Per test row: min over neighbour pairs with 0<=t<=1 of r/|B-A| (inf if none)."""
    k = int(min(k, len(Xtr)))
    idx = NearestNeighbors(n_neighbors=k).fit(Xtr).kneighbors(Xte, return_distance=False)
    pi, pj = np.triu_indices(k, k=1)
    out = np.full(len(Xte), np.inf)
    for s in range(0, len(Xte), batch):
        V, P = Xte[s:s + batch], Xtr[idx[s:s + batch]]
        A, B = P[:, pi], P[:, pj]
        AB = B - A
        L2 = np.einsum('mqd,mqd->mq', AB, AB)
        ok = L2 > 0
        VA = V[:, None, :] - A
        t = np.einsum('mqd,mqd->mq', VA, AB) / np.where(ok, L2, 1.0)
        resid = VA - t[..., None] * AB
        r = np.sqrt(np.einsum('mqd,mqd->mq', resid, resid)) / np.sqrt(np.where(ok, L2, 1.0))
        r = np.where(ok & (t >= 0) & (t <= 1), r, np.inf)
        out[s:s + batch] = r.min(1)
    return out


def ratios(a, ya, b, yb):
    copied = np.isin(CA._row_hashes(b), CA._row_hashes(a))
    out = np.full(len(b), np.inf)
    for c in np.unique(yb):
        m = (yb == c) & ~copied
        if m.sum() and (ya == c).sum() >= 2:
            out[m] = min_ratio(a[ya == c], b[m])
    return out


def tau_runs():
    rec = {}
    for key in D.available():
        X, y = D.load(key)
        X = X.values.astype(float)
        sd = D.impute(X).std(0) + 1e-12
        for seed in range(R):
            Xf = D.impute(X)
            # leaky SMOTE
            Xs, ys = C.rs_smote(Xf, y, seed=seed)
            a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)
            rec.setdefault('leaky SMOTE', []).append(ratios(a, ya, b, yb))
            # correct SMOTE
            a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed + 7919)
            a, b = D.impute(a, b)
            a, ya = C.rs_smote(a, ya, seed=seed)
            rec.setdefault('correct SMOTE', []).append(ratios(a, ya, b, yb))
            # leaky random oversampling with jittered copies
            for eps in (1e-6, 1e-4):
                rng = np.random.RandomState(seed)
                Xo, yo = C.rs_random_over(Xf, y, seed=seed)
                Xo = Xo.copy(); Xo[len(y):] += eps * sd * rng.normal(size=Xo[len(y):].shape)
                a, b, ya, yb = train_test_split(Xo, yo, test_size=.2, stratify=yo, random_state=seed + 7919)
                rec.setdefault(f'leaky jitter {eps:g}', []).append(ratios(a, ya, b, yb))
    res = {}
    for cond, runs in rec.items():
        res[cond] = {}
        for tau in TAUS:
            flagged = sum((r <= tau).mean() > 0.01 for r in runs)
            rr, lo, hi = wilson(int(flagged), len(runs))
            res[cond][f'{tau:g}'] = dict(rate=rr, lo=lo, hi=hi, k=int(flagged), n=len(runs))
        print(cond, {t: round(v['rate'], 2) for t, v in res[cond].items()})
    return res


def _scale_case(n, kind):
    """Child process: time D2b on one synthetic case and report peak resident memory."""
    import resource
    rng = np.random.RandomState(5)
    Xc = rng.normal(size=(n, 20))
    if 'one-hot' in kind:
        cats = rng.randint(0, 10, size=(n, 10))
        Xc = np.hstack([Xc, np.eye(10)[cats].reshape(n, 100)])
    y = (rng.rand(n) < 0.2).astype(int)
    nte = n // 4
    Xte = Xc[:nte] + 0.01 * rng.normal(size=(nte, Xc.shape[1]))
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    t0 = time.perf_counter()
    CA.interpolation_overlap(Xc, y, Xte, y[:nte])
    dt = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps(dict(n_train=n, n_test=nte, columns=int(Xc.shape[1]), kind=kind, seconds=dt,
                          peak_mb=peak, data_mb=base)))


def scale():
    import subprocess, sys
    out = []
    for n in (10_000, 50_000, 100_000):
        for kind in ('20 continuous', '20 continuous + 100 one-hot'):
            p = subprocess.run([sys.executable, __file__, '--case', str(n), kind], capture_output=True, text=True)
            try:
                out.append(json.loads(p.stdout.strip().splitlines()[-1]))
            except Exception:
                out.append(dict(n_train=n, kind=kind, failed=True, returncode=p.returncode, err=p.stderr[-300:]))
            print(out[-1], flush=True)
    return out


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--case':
        _scale_case(int(sys.argv[2]), sys.argv[3]); raise SystemExit
    path = 'results_s2/tau_scale.json'
    res = json.load(open(path)) if os.path.exists(path) else {}
    if '--scale-only' not in sys.argv:
        res.update(taus=TAUS, reps=R, tau=tau_runs())
        json.dump(res, open(path, 'w'), indent=1)
    res['scale'] = scale()
    json.dump(res, open(path, 'w'), indent=1)

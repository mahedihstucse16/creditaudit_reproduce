"""Step 2a: does the battery generalise beyond credit scoring?

For every available dataset, every resampler and every replicate, two partitions
are built from the same seed:

  leaky    resample the whole dataset, then split 80/20
  correct  split 80/20, then resample the training partition only

The battery (D2 exact copies, D2b interpolation, D5 kappa identity on a table
of six models) is run on both. A leaky partition that raises no critical
finding is a miss; a correct partition that raises one is a false alarm. The
six models fitted for the D5 table also give the accuracy inflation, so
detection and inflation are measured on identical partitions.

Output: results_s2/g1_runs.csv (one row per dataset x sampler x protocol x
replicate) and results_s2/g1_summary.json (rates with Wilson 95% intervals).
"""
import json, os, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

import cr_common as C
import credaudit as CA
import s2_data as D

OUT = 'results_s2'
R = int(os.environ.get('S2_REPS', 30))
SAMPLERS = ['RandomOver', 'SMOTE', 'ADASYN', 'SMOTETomek', 'RandomUnder']


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float('nan'),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def models(seed):
    return {
        'LR':     make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        'DT':     DecisionTreeClassifier(max_depth=5, random_state=seed),
        'kNN':    make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        'GNB':    make_pipeline(StandardScaler(), GaussianNB()),
        'RF':     RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed),
        'HistGB': HistGradientBoostingClassifier(random_state=seed),
    }


def partitions(X, y, sampler, seed):
    rs = C.SAMPLERS[sampler]
    # leaky: everything fitted on the full data, as the leaky pipeline would
    Xf = D.impute(X)
    Xs, ys = rs(Xf, y, seed=seed)
    a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)  # split seed independent of the resampler's
    leaky = (a, ya, b, yb)
    # correct: split, impute from training, resample training only
    a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed + 7919)  # split seed independent of the resampler's
    a, b = D.impute(a, b)
    a, ya = rs(a, ya, seed=seed)
    return leaky, (a, ya, b, yb)


def battery(a, ya, b, yb, seed, pi_reported):
    rec = {}
    t0 = time.perf_counter(); f2 = CA.partition_overlap(a, b); rec['t_d2'] = time.perf_counter() - t0
    t0 = time.perf_counter(); f2b = CA.interpolation_overlap(a, ya, b, yb); rec['t_d2b'] = time.perf_counter() - t0
    rec.update(d2=f2.severity == 'critical', d2_frac=f2.detail['fraction'],
               d2b=f2b.severity == 'critical', d2b_frac=f2b.detail['fraction'])
    table, perf = [], {}
    for name, m in models(seed).items():
        m.fit(a, ya)
        p = m.predict(b)
        acc, kap = accuracy_score(yb, p), cohen_kappa_score(yb, p)
        table.append((name, round(acc, 2), round(kap, 2)))
        perf[name] = acc
        if name == 'RF':
            rec['rf_auc'] = roc_auc_score(yb, m.predict_proba(b)[:, 1])
    t0 = time.perf_counter(); f5 = CA.kappa_consistency(table); rec['t_d5'] = time.perf_counter() - t0
    # power-aware form: told the class ratio the paper reports for its data
    f5p = CA.kappa_consistency(table, pi=pi_reported)
    rec.update(d5p=f5p.severity == 'critical', d5p_inconclusive=f5p.detail['inconclusive'],
               d5p_informative=f5p.detail['informative'], table=json.dumps(table))
    rec.update(d5=f5.severity == 'critical', d5_fit=f5.detail['fit'],
               pi_test=float(np.mean(yb)), rf_acc=perf['RF'],
               best_acc=max(perf.values()))
    rec['any'] = rec['d2'] or rec['d2b'] or rec['d5']
    rec['any_p'] = rec['d2'] or rec['d2b'] or rec['d5p']
    return rec


def one(key, sampler, seed):
    X, y = D.load(key)
    X = X.values
    leaky, correct = partitions(X, y, sampler, seed)
    out = []
    for proto, (a, ya, b, yb) in (('leaky', leaky), ('correct', correct)):
        r = battery(a, ya, b, yb, seed, pi_reported=float(np.mean(y)))
        r.update(dataset=key, domain=D.REGISTRY[key][2], sampler=sampler,
                 protocol=proto, seed=seed, n_test=len(yb))
        out.append(r)
    return out


def summarise(df):
    S = {}
    for (ds, sm, pr), g in df.groupby(['dataset', 'sampler', 'protocol']):
        n = len(g)
        row = dict(n=n)
        for c in ('d2', 'd2b', 'd5', 'd5p', 'any', 'any_p'):
            k = int(g[c].sum())
            row[c] = dict(zip(('rate', 'lo', 'hi'), wilson(k, n)), k=k)
        row['d2_frac'] = float(g['d2_frac'].mean())
        row['d2b_frac'] = float(g['d2b_frac'].mean())
        row['pi_test'] = float(g['pi_test'].mean())
        row['d5p_inconclusive'] = float(g['d5p_inconclusive'].mean())
        row['rf_acc'] = float(g['rf_acc'].mean())
        row['rf_auc'] = float(g['rf_auc'].mean())
        S.setdefault(ds, {}).setdefault(sm, {})[pr] = row
    # inflation, paired by seed
    infl = {}
    for (ds, sm), g in df.groupby(['dataset', 'sampler']):
        L = g[g.protocol == 'leaky'].set_index('seed')
        Cc = g[g.protocol == 'correct'].set_index('seed')
        dacc = (L['rf_acc'] - Cc['rf_acc']).dropna() * 100
        dauc = (L['rf_auc'] - Cc['rf_auc']).dropna() * 100
        infl.setdefault(ds, {})[sm] = dict(
            acc_pp=float(dacc.mean()), acc_sd=float(dacc.std(ddof=1)),
            auc_pp=float(dauc.mean()), auc_sd=float(dauc.std(ddof=1)), n=int(len(dacc)))
    return S, infl


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    keys = sys.argv[1:] or D.available()
    jobs = [(k, s, r) for k in keys for s in SAMPLERS for r in range(R)]
    t0 = time.time()
    res = Parallel(n_jobs=2, verbose=0)(delayed(one)(*j) for j in jobs)
    rows = [r for pair in res for r in pair]
    df = pd.DataFrame(rows)
    path = f'{OUT}/g1_runs.csv'
    if os.path.exists(path) and sys.argv[1:]:
        old = pd.read_csv(path)
        df = pd.concat([old[~old.dataset.isin(keys)], df], ignore_index=True)
    df.to_csv(path, index=False)
    S, infl = summarise(df)
    json.dump(dict(reps=R, samplers=SAMPLERS, detection=S, inflation=infl),
              open(f'{OUT}/g1_summary.json', 'w'), indent=1)
    print(f'{len(jobs)} jobs, {len(df)} partitions, {time.time() - t0:.0f}s')
    for ds in S:
        for sm in SAMPLERS:
            Lk, Ck = S[ds][sm]['leaky'], S[ds][sm]['correct']
            print(f"{ds:9s} {sm:11s} leak: D2 {Lk['d2']['rate']:.2f} D2b {Lk['d2b']['rate']:.2f} "
                  f"D5 {Lk['d5']['rate']:.2f}/{Lk['d5p']['rate']:.2f} any {Lk['any']['rate']:.2f}/{Lk['any_p']['rate']:.2f} | correct any "
                  f"{Ck['any']['rate']:.2f}/{Ck['any_p']['rate']:.2f} (pi {Ck['pi_test']:.2f}) | infl {infl[ds][sm]['acc_pp']:+.1f}pp")

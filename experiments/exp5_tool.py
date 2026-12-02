"""E5: evaluation of the credaudit detectors.

(a) verifies Proposition 2 numerically
(b) sensitivity/specificity of D5 on simulated published tables
(c) D2 detection curve under controlled leakage injection
(d) runtime scaling
(e) applies the whole battery to the three study datasets
"""
import json, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import cr_common as C
import credaudit as CA

RS = 42
rng = np.random.RandomState(RS)
res = {}

# ---------------------------------------------------------- (a) Proposition 2
err = []
for _ in range(20000):
    pi, q, a = rng.uniform(.05, .95), rng.uniform(.05, .95), rng.uniform(.3, .99)
    n = 4000
    npos = int(round(pi * n))
    # construct a confusion matrix with the required accuracy and predicted rate
    tp = int(round(max(0, min(npos, (a * n + (2 * q - 1) * n / 2 + npos - n / 2 - n / 2) / 1))))
    # simpler: search for a confusion matrix matching (pi, q, a)
    # tp + tn = a n ; tp + fp = q n ; tp + fn = pi n
    tpc = (a + q + pi - 1) / 2
    if not (max(0, q + pi - 1) <= tpc <= min(q, pi)):
        continue
    tp = tpc * n; fp = q * n - tp; fn = pi * n - tp; tn = n - tp - fp - fn
    if min(tp, fp, fn, tn) < 0:
        continue
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kap = (po - pe) / (1 - pe)
    pred = CA.kappa_deviation(po, pi, q)
    err.append(abs((kap - (2 * po - 1)) - pred))
res['prop2'] = dict(n=len(err), max_abs_error=float(np.max(err)),
                    mean_abs_error=float(np.mean(err)))

# ---------------------------------------------------------- (b) D5 ROC
def simulate_table(pi, n_rows=11, n=200, seed=0):
    """Simulate a published results table scored on a partition with rate pi."""
    r = np.random.RandomState(seed)
    rows = []
    for i in range(n_rows):
        a = r.uniform(0.55, 0.93)
        q = np.clip(r.normal(pi, 0.10), 0.05, 0.95)
        tpc = (a + q + pi - 1) / 2
        if not (max(0, q + pi - 1) <= tpc <= min(q, pi)):
            q = pi
            tpc = (a + q + pi - 1) / 2
        tp, fp = tpc * n, q * n - tpc * n
        fn, tn = pi * n - tpc * n, n - q * n - (pi * n - tpc * n)
        if min(tp, fp, fn, tn) < 0:
            continue
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        kap = (po - pe) / (1 - pe)
        rows.append((f'm{i}', round(po, 2), round(kap, 2)))   # 2-dp rounding
    return rows

TRIALS = 400
det = {}
for pi in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
    flags = []
    for s in range(TRIALS):
        t = simulate_table(pi, seed=1000 * int(pi * 100) + s)
        f = CA.kappa_consistency(t)
        flags.append(f.severity == 'critical')
    det[f'{pi:.2f}'] = float(np.mean(flags))
res['d5_detection'] = det
res['d5_sensitivity'] = det['0.50']
res['d5_fpr_at_070'] = det['0.70']

# ---------------------------------------------------------- (c) D2 injection
inj = {}
X, y = C.load_gc()
Xv = X.values
for rate in (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
    a, b, ya, yb = train_test_split(Xv, y, test_size=.2, stratify=y, random_state=RS)
    k = int(round(rate * len(yb)))
    if k:
        idx = rng.choice(len(ya), k, replace=False)
        tgt = rng.choice(len(yb), k, replace=False)
        b = b.copy(); yb = yb.copy()
        b[tgt] = a[idx]; yb[tgt] = ya[idx]
    f = CA.partition_overlap(a, b)
    m = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=RS).fit(a, ya)
    inj[f'{rate:.2f}'] = dict(detected=f.detail['fraction'],
                              accuracy=float(accuracy_score(yb, m.predict(b))),
                              severity=f.severity)
res['d2_injection'] = inj

# ---------------------------------------------------------- (d) runtime
rt = {}
big = np.repeat(C.load_lar(subsample=None)[0].values, 3, axis=0)
for n in (1000, 5000, 10000, 24000, 72000):
    A = big[:n]
    t0 = time.time(); CA._row_hashes(A); rt[str(n)] = round(time.time() - t0, 4)
res['d2_runtime'] = rt
t0 = time.time(); CA.label_determinism(*C.load_lar(subsample=None))
res['d1_runtime_24k'] = round(time.time() - t0, 2)

# ---------------------------------------------------------- (e) self-application
report = {}
for dk, (_, loader) in C.DATASETS.items():
    Xd, yd = loader()
    fs = CA.audit(Xd, yd, cv=StratifiedKFold(5, shuffle=True, random_state=RS),
                  verbose=False)
    report[dk] = {f.check: dict(severity=f.severity, summary=f.summary) for f in fs}
res['self_audit'] = report

# D3 on a correct vs an incorrect pipeline
class FakeSMOTE:
    def fit_resample(self, X, y): return X, y
good = Pipeline([('smote', FakeSMOTE()), ('sc', StandardScaler()),
                 ('clf', LogisticRegression())])
bad = LogisticRegression()
res['d3'] = dict(
    good=CA.pipeline_order(good).severity,
    good_msg=CA.pipeline_order(good).summary,
    loose=CA.pipeline_order(FakeSMOTE()).severity,
    loose_msg=CA.pipeline_order(FakeSMOTE()).summary,
    none=CA.pipeline_order(bad).severity)

# D6 on the two designs used in this paper
res['d6'] = dict(
    ten=CA.power_attainable(10, 108).detail,
    thirty=CA.power_attainable(30, 108).detail)

# D7 on the three schemas
schemas = {
    'DHL-614': list(pd.read_csv(f'{C.UP}/train_u6lujuX_CVtuZ9i.csv')
                    .drop(columns=['Loan_ID', 'Loan_Status']).columns),
    'GC-1000': list(pd.read_csv(f'{C.UP}/credit.csv').drop(columns=['default']).columns),
    'LAR-24K': list(pd.read_csv(f'{C.UP}/loan_data.csv').drop(columns=['Approval']).columns),
}
f7 = CA.schema_overlap(schemas)
res['d7'] = dict(severity=f7.severity, summary=f7.summary)

json.dump(res, open('res_tool.json', 'w'), indent=1)
print('Prop 2 max |error| = %.2e over %d configs' % (res['prop2']['max_abs_error'],
                                                    res['prop2']['n']))
print('D5 detection rate by true positive rate:', det)
print('D2 injection:', {k: (round(v['detected'], 3), round(v['accuracy'], 3))
                        for k, v in inj.items()})
print('D2 runtime:', rt, ' D1 24k:', res['d1_runtime_24k'], 's')
print('D3:', res['d3'])
print('D6 ten:', res['d6']['ten']['holm_min'], 'thirty:', res['d6']['thirty']['holm_min'],
      'folds required:', res['d6']['ten']['folds_required'])
for k, v in report.items():
    print(k, {c: s['severity'] for c, s in v.items()})

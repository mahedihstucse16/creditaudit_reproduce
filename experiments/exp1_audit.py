"""E1: deterministic-rule recovery, resample-before-split leakage, trivial baselines."""
import json, numpy as np, pandas as pd
from scipy.stats import chi2_contingency, binomtest
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import cr_common as C

out = {}
RS = 42

# ---------------------------------------------------- A. rule recovery (full 24k)
raw = pd.read_csv(f'{C.UP}/loan_data.csv')
y = (raw.Approval == 'Approved').astype(int).values
lti = (raw.Loan_Amount / raw.Income).values
rule = ((raw.Employment_Status == 'employed').values & (raw.Credit_Score >= 551).values
        & (raw.DTI_Ratio <= 50).values & (lti < 0.6)).astype(int)
out['rule'] = {
    'n': int(len(y)),
    'accuracy': float(accuracy_score(y, rule)),
    'mismatches': int((rule != y).sum()),
    'min_cs_approved': int(raw.loc[y == 1, 'Credit_Score'].min()),
    'max_dti_approved': float(raw.loc[y == 1, 'DTI_Ratio'].max()),
    'max_lti_approved': float(lti[y == 1].max()),
    'unemployed_n': int((raw.Employment_Status == 'unemployed').sum()),
    'unemployed_approved': int(y[(raw.Employment_Status == 'unemployed').values].sum()),
    'approval_rate': float(y.mean()),
}
ct = pd.crosstab(raw.Text, y)
out['rule']['text_templates'] = int(raw.Text.nunique())
out['rule']['text_chi2_p'] = float(chi2_contingency(ct)[1])

Xf, yf = C.load_lar(subsample=None)
Xtr, Xte, ytr, yte = train_test_split(Xf.values, yf, test_size=.2, stratify=yf,
                                      random_state=RS)
for d in (2, 3, 4, 5):
    t = DecisionTreeClassifier(max_depth=d, random_state=RS).fit(Xtr, ytr)
    out['rule'][f'tree_depth{d}_acc'] = float(t.score(Xte, yte))

# the generating rule contains a ratio, which an axis-aligned split cannot express;
# repeat with the loan-to-income ratio supplied as a feature
Xf2 = Xf.copy()
Xf2['LTI'] = Xf2['Loan_Amount'] / Xf2['Income']
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xf2.values, yf, test_size=.2, stratify=yf,
                                          random_state=RS)
for d in (3, 4, 5):
    t = DecisionTreeClassifier(max_depth=d, random_state=RS).fit(Xtr2, ytr2)
    out['rule'][f'tree_withLTI_depth{d}_acc'] = float(t.score(Xte2, yte2))

# ---------------------------------------------------- B. leakage demonstration
# Repeated over N_SPLITS independent partitions: a single split gives an estimate with a
# standard deviation of several percentage points on datasets this small.
N_SPLITS = 15
lk = {}
for key, (_, loader) in C.DATASETS.items():
    X, yy = loader()
    Xv = X.values
    corr_a, corr_u, leak_a, leak_u, infl, dups = [], [], [], [], [], []
    for s in range(N_SPLITS):
        # correct: split first, oversample the training fold only
        a, b, ya, yb = train_test_split(Xv, yy, test_size=.2, stratify=yy, random_state=s)
        ab, yab = C.rs_random_over(a, ya, s)
        m = RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=RS).fit(ab, yab)
        ca = accuracy_score(yb, m.predict(b))
        cu = roc_auc_score(yb, m.predict_proba(b)[:, 1])
        # leaky: oversample everything, then split
        Xa, ya_ = C.rs_random_over(Xv, yy, s)
        c, d_, yc, yd = train_test_split(Xa, ya_, test_size=.2, stratify=ya_, random_state=s)
        m2 = RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=RS).fit(c, yc)
        la = accuracy_score(yd, m2.predict(d_))
        lu = roc_auc_score(yd, m2.predict_proba(d_)[:, 1])
        tr_set = set(map(tuple, np.round(c, 6)))
        dup = sum(tuple(r) in tr_set for r in np.round(d_, 6))
        corr_a.append(ca); corr_u.append(cu); leak_a.append(la); leak_u.append(lu)
        infl.append(100 * (la - ca)); dups.append(dup / len(yd))
    f = lambda v: float(np.mean(v))
    lk[key] = dict(n_splits=N_SPLITS,
                   correct_acc=f(corr_a), correct_auc=f(corr_u),
                   leaky_acc=f(leak_a), leaky_auc=f(leak_u),
                   inflation_pp=f(infl), inflation_sd=float(np.std(infl)),
                   inflation_min=float(np.min(infl)), inflation_max=float(np.max(infl)),
                   dup_frac=f(dups))
out['leakage'] = lk

# ---------------------------------------------------- C. trivial baselines
tb = {}
dhl = pd.read_csv(f'{C.UP}/train_u6lujuX_CVtuZ9i.csv')
y_d = (dhl.Loan_Status == 'Y').astype(int)
ch = dhl.Credit_History.fillna(1.0)
tb['DHL-614'] = dict(majority=float(y_d.mean()),
                     single_rule=float(accuracy_score(y_d, (ch == 1).astype(int))),
                     rule_desc='approve iff Credit_History = 1')
gc = pd.read_csv(f'{C.UP}/credit.csv')
y_g = (gc['default'] == 1).astype(int)
best, bestc = 0, None
for lev in gc.checking_balance.unique():
    p = (gc.checking_balance == lev).astype(int)
    for pred in (p, 1 - p):
        a = accuracy_score(y_g, pred)
        if a > best:
            best, bestc = a, lev
tb['GC-1000'] = dict(majority=float(y_g.mean()), single_rule=float(best),
                     rule_desc=f'good iff checking_balance != "{bestc}"')
tb['LAR-24K'] = dict(majority=float(1 - y.mean()), single_rule=1.0,
                     rule_desc='the four-term generating rule')
out['baselines'] = tb

# ---------------------------------------------------- D. schema overlap
cols = {
    'DHL-614': set(pd.read_csv(f'{C.UP}/train_u6lujuX_CVtuZ9i.csv')
                   .drop(columns=['Loan_ID', 'Loan_Status']).columns),
    'GC-1000': set(pd.read_csv(f'{C.UP}/credit.csv').drop(columns=['default']).columns),
    'LAR-24K': set(pd.read_csv(f'{C.UP}/loan_data.csv').drop(columns=['Approval']).columns),
}
ov = {}
ks = list(cols)
for i in range(len(ks)):
    for j in range(i + 1, len(ks)):
        ov[f'{ks[i]} vs {ks[j]}'] = sorted(cols[ks[i]] & cols[ks[j]])
out['schema_overlap'] = {k: v for k, v in ov.items()}
out['schema_sizes'] = {k: len(v) for k, v in cols.items()}

# ---------------------------------------------------- E. the 71.5% null result
out['null_transfer'] = {
    'gc_majority': float(max(y_g.mean(), 1 - y_g.mean())),
    'binom_p_at_0.715': float(binomtest(715, 1000, float(max(y_g.mean(), 1 - y_g.mean()))).pvalue),
}

json.dump(out, open('res_audit.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:4000])

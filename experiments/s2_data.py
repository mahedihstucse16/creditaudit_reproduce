"""Dataset layer for the Step 2 experiments.

Differs from cr_common's loaders in one respect that matters for a leakage paper:
nothing is fitted on the full data. Numeric missing values are left as NaN and
imputed inside each partition with that partition's training median, and a
missing categorical becomes its own level, which uses no statistic at all.
One-hot encoding is a fixed mapping from levels to columns and carries no
label information, so it is done once.

A dataset whose file is absent is skipped, not faked: REGISTRY lists every
dataset the study can use, available() the ones present in this run.
"""
import os
import numpy as np
import pandas as pd

UP = os.environ.get('CREDIT_DATA_DIR', '/mnt/user-data/uploads')
EXTRA = os.environ.get('S2_DATA_DIR', '/home/claude/data_s2')


# the same DHL file is published on Kaggle under both names
ALIASES = {'train_u6lujuX_CVtuZ9i.csv': ('loan_sanction_train.csv',)}


def _find(fname):
    for d in (EXTRA, UP, '/mnt/user-data/attachments/a2f30f18-bb76-53bf-90dd-a20f05b1f7e7'):
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            names = (fname,) + ALIASES.get(fname, ())
            if any(f == n or f.endswith('-' + n) for n in names):     # attachments carry a hash prefix
                return os.path.join(d, f)
    return None


def _encode(df, target, positive):
    y = (df[target] == positive).astype(int).values
    X = df.drop(columns=[target]).copy()
    num = list(X.select_dtypes(include=[np.number, 'bool']).columns)
    cat = [c for c in X.columns if c not in num]
    for c in num:
        X[c] = X[c].astype(float)
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), 'missing').astype(str)
    X = pd.get_dummies(X, columns=cat, drop_first=True)
    return X.astype(float), y


# ------------------------------------------------------------------ credit
def dhl():
    df = pd.read_csv(_find('train_u6lujuX_CVtuZ9i.csv')).drop(columns=['Loan_ID'])
    return _encode(df, 'Loan_Status', 'Y')


def gc():
    return _encode(pd.read_csv(_find('credit.csv')), 'default', 1)


def lar(n=6000, seed=42):
    df = pd.read_csv(_find('loan_data.csv')).drop(columns=['Text'])
    X, y = _encode(df, 'Approval', 'Approved')
    rng = np.random.RandomState(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], int(round(n * (y == c).mean())),
                                     replace=False) for c in (0, 1)])
    rng.shuffle(idx)
    return X.iloc[idx].reset_index(drop=True), y[idx]


# ----------------------------------------------------- medicine and business
def wdbc():
    """Breast Cancer Wisconsin (Diagnostic). Ships with scikit-learn.
    Positive class: malignant, the minority (212 of 569)."""
    from sklearn.datasets import load_breast_cancer
    d = load_breast_cancer(as_frame=True)
    return d.data.astype(float), (d.target.values == 0).astype(int)


def heart():
    """UCI Heart Failure Clinical Records. Positive: death during follow-up."""
    df = pd.read_csv(_find('heart_failure_clinical_records_dataset.csv'))
    df = df.rename(columns={c: 'DEATH_EVENT' for c in df.columns if c.lower() == 'death_event'})
    return _encode(df, 'DEATH_EVENT', 1)


def shoppers():
    """UCI Online Shoppers Purchasing Intention. Positive: session ends in purchase."""
    df = pd.read_csv(_find('online_shoppers_intention.csv'))
    df = df.rename(columns={c: c[0].upper() + c[1:] for c in df.columns if c.lower() in ('revenue', 'weekend')})
    df['Revenue'] = df['Revenue'].astype(str).str.lower().eq('true')
    df['Weekend'] = df['Weekend'].astype(str).str.lower().eq('true').astype(int)
    return _encode(df, 'Revenue', True)


def stroke():
    """Kaggle Stroke Prediction (fedesoriano). Positive: stroke."""
    df = pd.read_csv(_find('healthcare-dataset-stroke-data.csv')).drop(columns=['id'])
    df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
    return _encode(df, 'stroke', 1)


def telco():
    """Kaggle Telco Customer Churn (IBM sample). Positive: churned."""
    df = pd.read_csv(_find('WA_Fn-UseC_-Telco-Customer-Churn.csv')).drop(columns=['customerID'])
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    return _encode(df, 'Churn', 'Yes')


# ----------------------------------------------- duplicate-prone data (referee M5)
def adult():
    """UCI Adult (id 2). Positive: income above 50K. Many discrete attributes."""
    df = pd.read_csv(_find('adult.csv'))
    df['income'] = df['income'].astype(str).str.strip().str.rstrip('.')
    return _encode(df, 'income', '>50K')


def bank():
    """UCI Bank Marketing (id 222). Positive: term deposit subscribed."""
    df = pd.read_csv(_find('bank_marketing.csv'))
    return _encode(df, 'y', 'yes')


def votes():
    """UCI Congressional Voting Records (id 105). Sixteen yes/no votes, so rows repeat."""
    df = pd.read_csv(_find('votes.csv'))
    tgt = [c for c in df.columns if c.lower() == 'class'][0]
    df = df.rename(columns={tgt: 'Class'})
    return _encode(df, 'Class', 'republican')


def _categorical_only(key, max_levels=12):
    """The dataset restricted to attributes with at most max_levels distinct values: the
    discrete, duplicate-rich data on which a fixed duplication threshold is most at risk."""
    loader = {'DHL-614': dhl, 'GC-1000': gc}[key]
    X, y = loader()
    raw_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= max_levels]
    return X[raw_cols], y


FA_ONLY = {   # used only to measure D2 and D2b false alarms on data with natural duplicates
    'ADULT': (adult, 'adult.csv', 'census', 'income'),
    'BANK': (bank, 'bank_marketing.csv', 'marketing', 'term deposit'),
    'VOTES': (votes, 'votes.csv', 'politics', 'party, all-categorical'),
    'DHL-CAT': (lambda: _categorical_only('DHL-614'), 'train_u6lujuX_CVtuZ9i.csv', 'credit', 'DHL-614, discrete attributes only'),
    'GC-CAT': (lambda: _categorical_only('GC-1000'), 'credit.csv', 'credit', 'GC-1000, discrete attributes only'),
}


def available_fa():
    return [k for k, (_, f, _, _) in FA_ONLY.items() if _find(f)]


REGISTRY = {
    # key: (loader, file needed, domain, short description)
    'DHL-614':  (dhl,      'train_u6lujuX_CVtuZ9i.csv', 'credit',   'loan approval'),
    'GC-1000':  (gc,       'credit.csv',                'credit',   'credit quality'),
    'LAR-24K':  (lar,      'loan_data.csv',             'credit',   'synthetic loan approval, 6,000-row subsample'),
    'WDBC-569': (wdbc,     None,                        'medicine', 'breast cancer diagnosis'),
    'HF-299':   (heart,    'heart_failure_clinical_records_dataset.csv', 'medicine', 'heart-failure mortality'),
    'STROKE':   (stroke,   'healthcare-dataset-stroke-data.csv', 'medicine', 'stroke'),
    'OSPI':     (shoppers, 'online_shoppers_intention.csv', 'business', 'online purchase'),
    'TELCO':    (telco,    'WA_Fn-UseC_-Telco-Customer-Churn.csv', 'business', 'customer churn'),
}


def available():
    return [k for k, (_, f, _, _) in REGISTRY.items() if f is None or _find(f)]


def load(key):
    X, y = (REGISTRY.get(key) or FA_ONLY[key])[0]()
    return X, y


def impute(train, *others):
    """Training-partition medians, applied to every partition. Columns that are
    entirely missing in training fall back to zero."""
    med = np.nanmedian(np.where(np.isfinite(train), train, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    out = []
    for A in (train,) + others:
        A = A.copy()
        r, c = np.where(~np.isfinite(A))
        A[r, c] = med[c]
        out.append(A)
    return out if others else out[0]


if __name__ == '__main__':
    for k in REGISTRY:
        if k in available():
            X, y = load(k)
            miss = float(np.isnan(X.values).mean())
            print(f'{k:9s} n={len(y):6d} d={X.shape[1]:3d} pos={y.mean():.3f} missing={miss:.4f}')
        else:
            print(f'{k:9s} -- file not supplied, skipped')

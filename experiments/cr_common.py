"""Shared utilities for the credit-risk reproducibility study."""
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             matthews_corrcoef, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix)

import os
# Data directory. Override with CREDIT_DATA_DIR so the same code runs
# unchanged in Colab, in the artifact capsule, and in the authors' sandbox.
UP = os.environ.get('CREDIT_DATA_DIR', '/mnt/user-data/uploads')
RS = 42


# ---------------------------------------------------------------- loaders
def _prep(df, target_col, pos_label):
    y = (df[target_col] == pos_label).astype(int).values
    X = df.drop(columns=[target_col])
    num = X.select_dtypes(include=[np.number]).columns
    cat = [c for c in X.columns if c not in num]
    for c in num:
        X[c] = X[c].fillna(X[c].median())
    for c in cat:
        X[c] = X[c].astype(str).fillna('missing')
        if X[c].isna().any():
            X[c] = X[c].fillna('missing')
    X = pd.get_dummies(X, columns=list(cat), drop_first=True).astype(float)
    return X, y


def load_dhl():
    """Dream Housing Finance / Loan Prediction. Target: loan approved."""
    df = pd.read_csv(f'{UP}/train_u6lujuX_CVtuZ9i.csv').drop(columns=['Loan_ID'])
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].fillna(df[c].mode()[0])
    X, y = _prep(df, 'Loan_Status', 'Y')
    return X, y


def load_gc():
    """UCI Statlog German Credit. Target: 1 = good credit (positive)."""
    df = pd.read_csv(f'{UP}/credit.csv')
    X, y = _prep(df, 'default', 1)
    return X, y


def load_lar(subsample=None, drop_text=True):
    """Synthetic 24k loan-approval dataset. Target: Approved."""
    df = pd.read_csv(f'{UP}/loan_data.csv')
    if drop_text:
        df = df.drop(columns=['Text'])
    X, y = _prep(df, 'Approval', 'Approved')
    if subsample is not None and subsample < len(y):
        rng = np.random.RandomState(RS)
        idx = np.concatenate([
            rng.choice(np.where(y == c)[0],
                       size=int(round(subsample * (y == c).mean())), replace=False)
            for c in (0, 1)])
        rng.shuffle(idx)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
    return X, y


DATASETS = {
    'DHL-614':  ('Dream Housing (n=614)',  lambda: load_dhl()),
    'GC-1000':  ('German Credit (n=1000)', lambda: load_gc()),
    'LAR-24K':  ('Synthetic LAR (n=6000)', lambda: load_lar(subsample=6000)),
}


# ------------------------------------------------------------- resamplers
def _minority(y):
    return 0 if (y == 0).sum() < (y == 1).sum() else 1


def rs_none(X, y, seed=RS):
    return X, y


def rs_random_over(X, y, seed=RS):
    rng = np.random.RandomState(seed)
    m = _minority(y); idx = np.arange(len(y))
    n = (y != m).sum() - (y == m).sum()
    extra = rng.choice(idx[y == m], size=n, replace=True)
    k = np.concatenate([idx, extra])
    return X[k], y[k]


def rs_random_under(X, y, seed=RS):
    rng = np.random.RandomState(seed)
    m = _minority(y); idx = np.arange(len(y))
    keep_maj = rng.choice(idx[y != m], size=(y == m).sum(), replace=False)
    k = np.concatenate([idx[y == m], keep_maj]); rng.shuffle(k)
    return X[k], y[k]


def _smote_core(Xm, n_new, k, rng):
    kk = min(k, len(Xm) - 1)
    if kk < 1 or n_new <= 0:
        return np.empty((0, Xm.shape[1]))
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xm)
    _, ind = nn.kneighbors(Xm)
    base = rng.randint(0, len(Xm), n_new)
    nbr = ind[base, rng.randint(1, kk + 1, n_new)]
    gap = rng.rand(n_new, 1)
    return Xm[base] + gap * (Xm[nbr] - Xm[base])


def rs_smote(X, y, seed=RS, k=5):
    rng = np.random.RandomState(seed)
    m = _minority(y)
    Xm = X[y == m]
    n_new = (y != m).sum() - (y == m).sum()
    syn = _smote_core(Xm, n_new, k, rng)
    return np.vstack([X, syn]), np.concatenate([y, np.full(len(syn), m)])


def rs_adasyn(X, y, seed=RS, k=5):
    """Density-weighted oversampling (ADASYN)."""
    rng = np.random.RandomState(seed)
    m = _minority(y)
    Xm, XM = X[y == m], X[y != m]
    G = len(XM) - len(Xm)
    kk = min(k, len(X) - 1)
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(X)
    _, ind = nn.kneighbors(Xm)
    r = np.array([(y[ii[1:]] != m).mean() for ii in ind])
    if r.sum() == 0:
        return rs_smote(X, y, seed, k)
    g = np.round(r / r.sum() * G).astype(int)
    kk2 = min(k, len(Xm) - 1)
    if kk2 < 1:
        return X, y
    nnm = NearestNeighbors(n_neighbors=kk2 + 1).fit(Xm)
    _, indm = nnm.kneighbors(Xm)
    out = []
    for i, gi in enumerate(g):
        if gi <= 0:
            continue
        nbr = indm[i, rng.randint(1, kk2 + 1, gi)]
        gap = rng.rand(gi, 1)
        out.append(Xm[i] + gap * (Xm[nbr] - Xm[i]))
    syn = np.vstack(out) if out else np.empty((0, X.shape[1]))
    return np.vstack([X, syn]), np.concatenate([y, np.full(len(syn), m)])


def rs_nearmiss(X, y, seed=RS, k=3):
    """NearMiss-1: keep majority points closest to the minority class."""
    m = _minority(y)
    idx = np.arange(len(y))
    maj, mino = idx[y != m], idx[y == m]
    kk = min(k, len(mino))
    nn = NearestNeighbors(n_neighbors=kk).fit(X[mino])
    d, _ = nn.kneighbors(X[maj])
    keep = maj[np.argsort(d.mean(1))[:len(mino)]]
    k_all = np.concatenate([mino, keep])
    return X[k_all], y[k_all]


def rs_smote_tomek(X, y, seed=RS, k=5):
    """SMOTE followed by removal of Tomek links (mutual nearest neighbours of
    opposite class). Vectorised, so memory stays linear in the sample size."""
    Xs, ys = rs_smote(X, y, seed, k)
    nn = NearestNeighbors(n_neighbors=2).fit(Xs)
    _, ind = nn.kneighbors(Xs)
    nb = ind[:, 1]
    tomek = (nb[nb] == np.arange(len(ys))) & (ys != ys[nb])
    return Xs[~tomek], ys[~tomek]


SAMPLERS = {
    'None (class-weighted)': rs_none,
    'RandomOver':            rs_random_over,
    'RandomUnder':           rs_random_under,
    'SMOTE':                 rs_smote,
    'ADASYN':                rs_adasyn,
    'NearMiss':              rs_nearmiss,
    'SMOTETomek':            rs_smote_tomek,
}


# ---------------------------------------------------------------- metrics
def gmean(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return float(np.sqrt(sens * spec))


def all_metrics(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return dict(
        roc_auc=roc_auc_score(y, prob),
        pr_auc=average_precision_score(y, prob),
        f1=f1_score(y, pred, zero_division=0),
        gmean=gmean(y, pred),
        mcc=matthews_corrcoef(y, pred) if len(np.unique(pred)) > 1 else 0.0,
        bal_acc=balanced_accuracy_score(y, pred),
        brier=brier_score_loss(y, prob),
    )

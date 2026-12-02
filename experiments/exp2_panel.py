"""E2: 13 classifiers x 3 datasets, repeated stratified 5-fold CV, 7 metrics.
Leak-free: every transform is fitted inside the training fold only.
Results are appended to res_panel.csv so the run can resume."""
import os, sys, time, numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.base import clone
import cr_common as C, cr_models as M

OUT = 'res_panel.csv'
done = set()
if os.path.exists(OUT):
    d = pd.read_csv(OUT)
    done = set(zip(d.dataset, d.model))

rows = []
for dkey, (dname, loader) in C.DATASETS.items():
    X, y = loader()
    Xv = X.values
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=C.RS)
    folds = list(cv.split(Xv, y))
    for mname, proto in M.build_models().items():
        if (dkey, mname) in done:
            continue
        t0 = time.time()
        recs = []
        for fi, (tr, te) in enumerate(folds):
            m = clone(proto).fit(Xv[tr], y[tr])
            prob = m.predict_proba(Xv[te])[:, 1]
            r = C.all_metrics(y[te], prob)
            r.update(dataset=dkey, model=mname, fold=fi)
            recs.append(r)
        df = pd.DataFrame(recs)
        df.to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
        print(f'{dkey:9s} {mname:11s} auc={df.roc_auc.mean():.4f} '
              f'({time.time()-t0:.0f}s)', flush=True)
print('done')

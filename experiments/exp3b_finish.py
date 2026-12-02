"""Completes the 8 LAR cells that were killed mid-run."""
import time, numpy as np, pandas as pd, itertools
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
import cr_common as C
from exp3_zoo import zoo

OUT = 'res_resampling.csv'
RS = C.RS


def smote_tomek_light(X, y, seed=RS, k=5):
    Xs, ys = C.rs_smote(X, y, seed, k)
    nn = NearestNeighbors(n_neighbors=2, n_jobs=1).fit(Xs)
    _, ind = nn.kneighbors(Xs, return_distance=True)
    nb = ind[:, 1]
    mutual = nb[nb] == np.arange(len(ys))
    tomek = mutual & (ys != ys[nb])
    keep = ~tomek
    return Xs[keep], ys[keep]


SAMP = dict(C.SAMPLERS)
SAMP['SMOTETomek'] = smote_tomek_light

have = set(zip(*pd.read_csv(OUT)[['dataset', 'model', 'sampler']].values.T.tolist()))
want = set(itertools.product(C.DATASETS, ['LR', 'kNN', 'GNB', 'DT', 'RF', 'HistGB'],
                             C.SAMPLERS))
todo = sorted(want - have)
print('todo:', len(todo))

cache = {}
for dkey, mname, sname in todo:
    if dkey not in cache:
        X, y = C.DATASETS[dkey][1]()
        cache[dkey] = (X.values, y,
                       list(RepeatedStratifiedKFold(n_splits=5, n_repeats=6,
                                                    random_state=RS).split(X.values, y)))
    Xv, y, folds = cache[dkey]
    base = (sname == 'None (class-weighted)')
    proto = zoo(balanced=base)[mname]
    samp = SAMP[sname]
    t0 = time.time(); recs = []
    for fi, (tr, te) in enumerate(folds):
        Xt, yt = samp(Xv[tr], y[tr], RS + fi)
        m = clone(proto).fit(Xt, yt)
        prob = m.predict_proba(Xv[te])[:, 1]
        r = C.all_metrics(y[te], prob)
        r.update(dataset=dkey, model=mname, sampler=sname, fold=fi, n_train=len(yt))
        recs.append(r)
    pd.DataFrame(recs).to_csv(OUT, mode='a', header=False, index=False)
    print(f'{dkey} {mname:7s} {sname:22s} auc={np.mean([r["roc_auc"] for r in recs]):.4f}'
          f' ({time.time()-t0:.0f}s)', flush=True)
print('done')

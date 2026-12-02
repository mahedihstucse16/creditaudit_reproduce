"""E3: resampling factorial. 6 classifiers x 7 conditions x 3 datasets, 30 folds.
Baseline = class-weighted learner, no resampling. Every other condition =
unweighted learner + sampler fitted INSIDE the training fold only."""
import os, time, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.base import clone
from exp3_zoo import zoo
import cr_common as C
OUT = 'res_resampling.csv'
if __name__ == '__main__':
    done = set()
    if os.path.exists(OUT):
        d = pd.read_csv(OUT); done = set(zip(d.dataset, d.model, d.sampler))
    for dkey, (_, loader) in C.DATASETS.items():
        X, y = loader(); Xv = X.values
        folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=6,
                                             random_state=C.RS).split(Xv, y))
        for sname, samp in C.SAMPLERS.items():
            base = (sname == 'None (class-weighted)')
            for mname, proto in zoo(balanced=base).items():
                if (dkey, mname, sname) in done: continue
                t0 = time.time(); recs = []
                for fi, (tr, te) in enumerate(folds):
                    Xt, yt = samp(Xv[tr], y[tr], C.RS + fi)
                    m = clone(proto).fit(Xt, yt)
                    r = C.all_metrics(y[te], m.predict_proba(Xv[te])[:, 1])
                    r.update(dataset=dkey, model=mname, sampler=sname, fold=fi, n_train=len(yt))
                    recs.append(r)
                pd.DataFrame(recs).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
                print(f'{dkey:9s} {mname:7s} {sname:22s} ({time.time()-t0:.0f}s)', flush=True)
    print('done')

"""The vectorised D2b must agree with the reference loop row for row."""
import sys, time, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments'))
import cr_common as C, credaudit as CA
from sklearn.model_selection import train_test_split

def case(X, y, sampler, seed):
    Xs, ys = sampler(X, y, seed=seed)
    a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed)
    return a, ya, b, yb

total, t_ref, t_fast = 0, 0.0, 0.0
for name, loader in [('GC', C.load_gc), ('DHL', C.load_dhl)]:
    X, y = loader(); X = X.values
    for sname in ('SMOTE', 'ADASYN', 'SMOTETomek', 'RandomOver'):
        for seed in range(3):
            a, ya, b, yb = case(X, y, C.SAMPLERS[sname], seed)
            for c in np.unique(yb):
                A, B = a[ya == c], b[yb == c]
                t0 = time.time(); r = CA._interpolated_mask(A, B); t_ref += time.time() - t0
                t0 = time.time(); f = CA._interpolated_mask_fast(A, B); t_fast += time.time() - t0
                assert np.array_equal(r, f), (name, sname, seed, c, int((r != f).sum()))
                total += len(B)
print(f'OK: {total} rows, identical; reference {t_ref:.1f}s, vectorised {t_fast:.1f}s '
      f'({t_ref / max(t_fast, 1e-9):.0f}x)')

"""Unit tests for the battery. Run with: python -m pytest tests  (or python tests/test_checks.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments'))
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
try:
    from credaudit import core as CA       # the package (src/credaudit/core.py)
except ImportError:
    import credaudit as CA                 # the flat module, inside the project tree


# ------------------------------------------------------------------ D3s
LEAK = {
    'smote then split': '''
X_res, y_res = SMOTE().fit_resample(X, y)
X_tr, X_te, y_tr, y_te = train_test_split(X_res, y_res)''',
    'utils.resample upsampling': '''
up = resample(minor, replace=True, n_samples=len(major))
df2 = pd.concat([major, up])
train_test_split(df2.drop('t', axis=1), df2['t'])''',
    'cross-validation over resampled training data': '''
a, b, c, d = train_test_split(X, y)
a2, c2 = RandomOverSampler().fit_resample(a, c)
cross_val_score(RandomForestClassifier(), a2, c2)''',
    'rebalanced test partition': '''
a, b, c, d = train_test_split(X, y)
b2, d2 = SMOTE().fit_resample(b, d)''',
    'helper function': '''
def bal(p, q):
    return SMOTE().fit_resample(p, q)
X2, y2 = bal(X, y)
train_test_split(X2, y2)''',
    'label-fitted selection before CV': '''
Xs = SelectKBest(f_classif, k=5).fit_transform(X, y)
cross_val_score(LogisticRegression(), Xs, y)''',
}
CLEAN = {
    'split then resample': '''
a, b, c, d = train_test_split(X, y)
a2, c2 = SMOTE().fit_resample(a, c)
m.fit(a2, c2); m.score(b, d)''',
    'imblearn pipeline in CV': '''
p = Pipeline([('s', SMOTE()), ('m', LogisticRegression())])
cross_val_score(p, X, y)''',
    'bootstrap CI on the test set': '''
a, b, c, d = train_test_split(X, y)
for i in range(100):
    yy, pp = resample(d, preds, replace=True, random_state=i)''',
    'label encoder on all data': '''
y = LabelEncoder().fit_transform(y)
train_test_split(X, y)''',
}


def test_d3s_leaks():
    for name, src in LEAK.items():
        assert CA.pipeline_order_source(src).severity == 'critical', name


def test_d3s_clean():
    for name, src in CLEAN.items():
        assert CA.pipeline_order_source(src).severity == 'ok', name


def test_d3s_unsupervised_prefit_is_warn():
    src = 'X = StandardScaler().fit_transform(X)\ntrain_test_split(X, y)'
    assert CA.pipeline_order_source(src).severity == 'warn'


# ------------------------------------------------------------------ D5
def test_kappa_identity_exact_on_balanced():
    for a in (0.6, 0.75, 0.9):
        assert abs(CA.kappa_deviation(a, 0.5, 0.3)) < 1e-12


def test_d5_power_aware_abstains_on_accurate_models():
    # accurate classifier on a 37:63 partition: the identity holds within rounding anyway
    rows = [(f'm{i}', a, round(2 * a - 1 + CA.kappa_deviation(a, 0.37, 0.37), 2))
            for i, a in enumerate((0.96, 0.97, 0.95, 0.98, 0.97, 0.96))]
    assert CA.kappa_consistency(rows).severity == 'critical'           # the naive test is fooled
    f = CA.kappa_consistency(rows, pi=0.37)
    assert f.severity == 'ok' and f.detail['inconclusive']             # the power-aware one is not


def test_d5_power_aware_detects_balanced_partition():
    rows = [(f'm{i}', a, round(2 * a - 1, 2)) for i, a in enumerate((0.72, 0.78, 0.81, 0.69, 0.75))]
    assert CA.kappa_consistency(rows, pi=0.70).severity == 'critical'


# ------------------------------------------------------------------ D2 / D2b
def _data(seed=0, n=400):
    r = np.random.RandomState(seed)
    X = r.normal(size=(n, 5)); y = (X[:, 0] + r.normal(size=n) > 1).astype(int)
    return X, y


def test_d2_finds_copies_d2b_does_not():
    X, y = _data()
    a, b = X[:300], np.vstack([X[300:], X[:20]])
    ya, yb = y[:300], np.concatenate([y[300:], y[:20]])
    assert CA.partition_overlap(a, b).severity == 'critical'
    assert CA.interpolation_overlap(a, ya, b, yb).detail['interpolated'] == 0


def test_d2b_finds_interpolations():
    X, y = _data()
    a, ya = X[:300], y[:300]
    pos = np.where(ya == 1)[0]
    r = np.random.RandomState(1)
    syn = [a[i] + r.rand() * (a[j] - a[i]) for i, j in r.choice(pos, (20, 2))]
    b = np.vstack([X[300:], syn]); yb = np.concatenate([y[300:], np.ones(20, int)])
    assert CA.partition_overlap(a, b).severity == 'ok'
    assert CA.interpolation_overlap(a, ya, b, yb).severity == 'critical'


def test_fast_d2b_matches_reference():
    X, y = _data(3)
    a, b = X[:300], X[300:]
    assert np.array_equal(CA._interpolated_mask(a, b), CA._interpolated_mask_fast(a, b))


# ------------------------------------------------------------------ D1, D6
def test_d1_recovers_conjunction():
    r = np.random.RandomState(0)
    X = pd.DataFrame(r.uniform(size=(2000, 4)), columns=list('abcd'))
    y = ((X.a > .4) & (X.b < .7)).astype(int).values
    f = CA.label_determinism(X, y)
    assert f.severity == 'critical' and f.detail['rules']


def test_d1_quiet_on_noisy_label():
    X, y = _data(5, 2000)
    assert CA.label_determinism(pd.DataFrame(X), y).severity != 'critical'


def test_d6_unattainable_design():
    assert CA.power_attainable(10, 108).severity == 'critical'
    assert CA.power_attainable(30, 108).severity == 'ok'



def test_d5s_separates_balanced_partition_from_balanced_predictions():
    # correct partition (pi = 0.7) scored by models trained on rebalanced data
    clean = [('a', .73, .70, .80), ('b', .76, .80, .70), ('c', .70, .62, .89), ('d', .78, .85, .62)]
    assert CA.scored_rate_check(clean, pi=.7).severity == 'ok'
    # the same models scored on a balanced partition
    leaky = [('a', .75, .70, .80), ('b', .75, .80, .70), ('c', .76, .62, .89), ('d', .74, .85, .62)]
    assert CA.scored_rate_check(leaky, pi=.7).severity == 'critical'


def test_d7_normalises_names():
    f = CA.schema_overlap({'a': ['CreditHistory'], 'b': ['credit_history']})
    assert f.severity == 'ok'
    assert CA.schema_overlap({'a': ['CreditHistory'], 'b': ['credit_history']}, normalise=False).severity == 'critical'


def test_d2_duplication_aware():
    rng = np.random.RandomState(0)
    X = rng.randint(0, 2, (1000, 4)).astype(float)          # 16 distinct rows only
    assert CA.partition_overlap(X[:800], X[800:]).severity == 'critical'
    assert CA.partition_overlap(X[:800], X[800:], baseline=True).severity != 'critical'


def test_d2b_continuous_columns_not_applicable_when_too_few():
    rng = np.random.RandomState(1)
    X = np.hstack([rng.normal(size=(200, 1)), rng.randint(0, 2, (200, 5))]).astype(float)
    y = rng.randint(0, 2, 200)
    f = CA.interpolation_overlap(X[:150], y[:150], X[150:], y[150:], columns=CA.continuous_columns(X))
    assert f.detail.get('applicable') is False


def test_d2_source_aware_cancels_natural_repeats():
    import cr_common as C
    rng = np.random.RandomState(0)
    X = rng.randint(0, 2, (1000, 4)).astype(float)
    y = (rng.rand(1000) < .2).astype(int)
    assert CA.partition_overlap(X[:800], X[800:], source=X).severity == 'ok'
    Xs, ys = C.rs_random_over(X, y, seed=0)
    p = rng.permutation(len(Xs)); Xs = Xs[p]; c = int(.8 * len(Xs))
    assert CA.partition_overlap(Xs[:c], Xs[c:], source=X).severity == 'critical'

if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in tests:
        t()
    print(f'{len(tests)} tests passed')

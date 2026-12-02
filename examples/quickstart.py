"""Five-minute tour of the battery on a public dataset that ships with scikit-learn.

    pip install .
    python examples/quickstart.py
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
import credaudit as ca

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
y = 1 - y.values                                   # positive class: malignant

print('1. The dataset: is the label a rule? what does a trivial rule reach?')
print('  ', ca.label_determinism(X, y))
print('  ', ca.trivial_baselines(X, y))

print('2. A leak: random oversampling of the whole dataset, then a split')
rng = np.random.RandomState(0)
minor = np.where(y == 1)[0]
extra = rng.choice(minor, (y == 0).sum() - len(minor))
Xl, yl = np.vstack([X.values, X.values[extra]]), np.concatenate([y, y[extra]])
a, b, ya, yb = train_test_split(Xl, yl, test_size=.2, stratify=yl, random_state=0)
print('  ', ca.partition_overlap(a, b))

print('3. The same leak, as code a reviewer might read')
src = """
from imblearn.over_sampling import RandomOverSampler
X_res, y_res = RandomOverSampler().fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
"""
print('  ', ca.pipeline_order_source(src))

print('4. A results table: accuracy and kappa, as a paper prints them')
table = [('LR', 0.81, 0.62), ('RF', 0.86, 0.72), ('SVM', 0.83, 0.66), ('kNN', 0.79, 0.58)]
print('  ', ca.kappa_consistency(table, pi=0.70))

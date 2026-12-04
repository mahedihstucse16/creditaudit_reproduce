import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['default'])
target = df['default']

print(df.describe())

from imblearn.over_sampling import ADASYN
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, stratify=target)
X_train_res, y_train_res = ADASYN(random_state=42).fit_resample(X_train, y_train)
clf = RandomForestClassifier().fit(X_train_res, y_train_res)
print(roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1]))

import matplotlib.pyplot as plt
plt.show()

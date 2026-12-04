import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['target'])
y = df['target']

print(df['target'].value_counts(normalize=True))

from imblearn.combine import SMOTETomek
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
X_train, y_train = SMOTETomek().fit_resample(X_train, y_train)
X_test, y_test = SMOTETomek().fit_resample(X_test, y_test)
clf = LogisticRegression(max_iter=500).fit(X_train, y_train)
print(clf.score(X_test, y_test))

import matplotlib.pyplot as plt
plt.show()

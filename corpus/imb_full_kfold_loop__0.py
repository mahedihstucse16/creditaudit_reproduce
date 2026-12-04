import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['Class'])
y = df['Class']

print(df.shape)

df.head()

from imblearn.over_sampling import RandomOverSampler
X, y = RandomOverSampler().fit_resample(X, y)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
aucs = []
for tr, te in skf.split(X, y):
    m = RandomForestClassifier().fit(X.iloc[tr], y.iloc[tr])
    aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
print(np.mean(aucs))

import matplotlib.pyplot as plt
plt.show()

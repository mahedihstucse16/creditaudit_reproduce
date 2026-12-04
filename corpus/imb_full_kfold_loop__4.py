import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['target'])
labels = df['target']

print(df['target'].value_counts(normalize=True))

import seaborn as sns
sns.countplot(x='target', data=df)

from imblearn.over_sampling import SMOTE
X_data, labels = SMOTE().fit_resample(X_data, labels)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
aucs = []
for tr, te in skf.split(X_data, labels):
    m = RandomForestClassifier().fit(X_data.iloc[tr], labels.iloc[tr])
    aucs.append(roc_auc_score(labels.iloc[te], m.predict_proba(X_data.iloc[te])[:, 1]))
print(np.mean(aucs))

import matplotlib.pyplot as plt
plt.show()

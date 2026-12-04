import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['default'])
labels = df['default']

import seaborn as sns
sns.countplot(x='default', data=df)

print(df['default'].value_counts(normalize=True))

from imblearn.combine import SMOTETomek
X_train, X_test, y_train, y_test = train_test_split(X_data, labels, stratify=labels, random_state=7)
X_tr_bal, y_tr_bal = SMOTETomek().fit_resample(X_train, y_train)
cv_scores = cross_val_score(RandomForestClassifier(n_estimators=200), X_tr_bal, y_tr_bal, cv=10)
print('CV accuracy', cv_scores.mean())

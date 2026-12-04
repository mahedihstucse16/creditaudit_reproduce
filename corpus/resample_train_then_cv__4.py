import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['Class'])
y = df['Class']

print(df['Class'].value_counts(normalize=True))

from imblearn.over_sampling import BorderlineSMOTE
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=7)
X_tr_bal, y_tr_bal = BorderlineSMOTE().fit_resample(X_train, y_train)
cv_scores = cross_val_score(RandomForestClassifier(n_estimators=200), X_tr_bal, y_tr_bal, cv=10)
print('CV accuracy', cv_scores.mean())

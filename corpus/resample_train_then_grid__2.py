import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['Class'])
y = df['Class']

import seaborn as sns
sns.countplot(x='Class', data=df)

from imblearn.combine import SMOTETomek
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
X_os, y_os = SMOTETomek(random_state=1).fit_resample(X_train, y_train)
grid = GridSearchCV(RandomForestClassifier(), {'max_depth': [3, 5, None]}, cv=5)
grid.fit(X_os, y_os)
print(grid.best_score_)

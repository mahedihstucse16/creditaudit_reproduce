import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['default'])
labels = df['default']

df.info()

# check for missing values
print(df.isnull().sum())

from imblearn.over_sampling import SMOTE
X_train, X_test, y_train, y_test = train_test_split(X_data, labels, test_size=0.3)
X_os, y_os = SMOTE(random_state=1).fit_resample(X_train, y_train)
grid = GridSearchCV(RandomForestClassifier(), {'max_depth': [3, 5, None]}, cv=5)
grid.fit(X_os, y_os)
print(grid.best_score_)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['label'])
y = df['label']

# check for missing values
print(df.isnull().sum())

print(df.describe())

from imblearn.over_sampling import BorderlineSMOTE
X_res, y_res = BorderlineSMOTE(random_state=42).fit_resample(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)
clf = RandomForestClassifier().fit(X_train, y_train)
print(classification_report(y_test, clf.predict(X_test)))

import matplotlib.pyplot as plt
plt.show()

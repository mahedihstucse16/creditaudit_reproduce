import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['default'])
target = df['default']

df.info()

from imblearn.over_sampling import SMOTE
features_res, target_res = SMOTE(random_state=42).fit_resample(features, target)
X_train, X_test, y_train, y_test = train_test_split(features_res, target_res, test_size=0.2, random_state=42)
clf = RandomForestClassifier().fit(X_train, y_train)
print(classification_report(y_test, clf.predict(X_test)))

import matplotlib.pyplot as plt
plt.show()

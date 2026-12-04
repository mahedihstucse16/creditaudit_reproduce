import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['default'])
labels = df['default']

print(df.shape)

# check for missing values
print(df.isnull().sum())

from sklearn.utils import resample
X_train, X_test, y_train, y_test = train_test_split(X_data, labels, test_size=0.3)
clf = RandomForestClassifier().fit(X_train, y_train)
p = clf.predict_proba(X_test)[:, 1]
boot = []
for i in range(1000):
    yy, pp = resample(np.asarray(y_test), p, replace=True, random_state=i)
    boot.append(roc_auc_score(yy, pp))
print(np.percentile(boot, [2.5, 97.5]))

import matplotlib.pyplot as plt
plt.show()

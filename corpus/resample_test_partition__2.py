import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['default'])
data_y = df['default']

from imblearn.over_sampling import BorderlineSMOTE
X_train, X_test, y_train, y_test = train_test_split(data_x, data_y, test_size=0.2)
X_train, y_train = BorderlineSMOTE().fit_resample(X_train, y_train)
X_test, y_test = BorderlineSMOTE().fit_resample(X_test, y_test)
clf = LogisticRegression(max_iter=500).fit(X_train, y_train)
print(clf.score(X_test, y_test))

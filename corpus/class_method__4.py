import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['target'])
y = df['target']

from imblearn.over_sampling import RandomOverSampler
class Balancer:
    def run(self, a, b):
        return RandomOverSampler().fit_resample(a, b)

X_r, y_r = Balancer().run(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_r, y_r)

import matplotlib.pyplot as plt
plt.show()

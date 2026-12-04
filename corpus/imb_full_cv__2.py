import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['Class'])
data_y = df['Class']

from imblearn.over_sampling import BorderlineSMOTE
sampler = BorderlineSMOTE()
data_x_bal, data_y_bal = sampler.fit_resample(data_x, data_y)
scores = cross_val_score(LogisticRegression(max_iter=1000), data_x_bal, data_y_bal, cv=5, scoring='roc_auc')
print(scores.mean())

import matplotlib.pyplot as plt
plt.show()

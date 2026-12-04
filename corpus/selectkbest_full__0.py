import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['default'])
data_y = df['default']

print(df.shape)

from sklearn.feature_selection import SelectKBest, f_classif
data_x_sel = SelectKBest(f_classif, k=10).fit_transform(data_x, data_y)
print(cross_val_score(LogisticRegression(max_iter=1000), data_x_sel, data_y, cv=5).mean())

import matplotlib.pyplot as plt
plt.show()

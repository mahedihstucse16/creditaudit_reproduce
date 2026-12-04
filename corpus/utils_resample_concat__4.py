import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['target'])
y = df['target']

from sklearn.utils import resample
df_major = df[df['target'] == 0]
df_minor = df[df['target'] == 1]
df_minor_up = resample(df_minor, replace=True, n_samples=len(df_major), random_state=123)
df_up = pd.concat([df_major, df_minor_up])
X = df_up.drop('target', axis=1)
y = df_up['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

import matplotlib.pyplot as plt
plt.show()

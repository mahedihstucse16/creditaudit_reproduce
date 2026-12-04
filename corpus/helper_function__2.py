import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['target'])
y = df['target']

import seaborn as sns
sns.countplot(x='target', data=df)

from imblearn.over_sampling import RandomOverSampler
def balance(a, b):
    s = RandomOverSampler(random_state=0)
    a2, b2 = s.fit_resample(a, b)
    return a2, b2

X_b, y_b = balance(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_b, y_b)

import matplotlib.pyplot as plt
plt.show()

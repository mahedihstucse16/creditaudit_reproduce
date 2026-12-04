import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['default'])
y = df['default']

print(df.describe())

# check for missing values
print(df.isnull().sum())

print(df['default'].value_counts(normalize=True))

from sklearn.preprocessing import TargetEncoder
enc = TargetEncoder()
X_enc = enc.fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_enc, y, random_state=3)

import matplotlib.pyplot as plt
plt.show()

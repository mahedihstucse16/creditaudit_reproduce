import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['Class'])
y = df['Class']

# check for missing values
print(df.isnull().sum())

df.info()

import seaborn as sns
sns.countplot(x='Class', data=df)

from imblearn.over_sampling import ADASYN
X_r, y_r = ADASYN().fit_resample(X, y)
pd.concat([X_r, y_r], axis=1).to_csv('balanced.csv', index=False)
bal = pd.read_csv('balanced.csv')
X_train, X_test, y_train, y_test = train_test_split(bal.drop(columns='Class'), bal['Class'])

import matplotlib.pyplot as plt
plt.show()

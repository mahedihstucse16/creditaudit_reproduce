import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['target'])
labels = df['target']

print(df.shape)

df.head()

from imblearn.combine import SMOTETomek
X_data_r, labels_r = SMOTETomek().fit_resample(X_data, labels)
pd.concat([X_data_r, labels_r], axis=1).to_csv('balanced.csv', index=False)
bal = pd.read_csv('balanced.csv')
X_train, X_test, y_train, y_test = train_test_split(bal.drop(columns='target'), bal['target'])

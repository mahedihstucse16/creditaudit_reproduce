import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['label'])
target = df['label']

# check for missing values
print(df.isnull().sum())

from imblearn.over_sampling import SMOTE
sampler = SMOTE()
features_bal, target_bal = sampler.fit_resample(features, target)
scores = cross_val_score(LogisticRegression(max_iter=1000), features_bal, target_bal, cv=5, scoring='roc_auc')
print(scores.mean())

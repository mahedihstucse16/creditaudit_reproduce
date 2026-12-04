import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['default'])
labels = df['default']

# check for missing values
print(df.isnull().sum())

idx = np.arange(len(labels))
minor = idx[np.asarray(labels) == 1]
idx = np.concatenate([idx, np.repeat(minor, 3)])
X_data_dup, labels_dup = X_data.iloc[idx], labels.iloc[idx]
X_train, X_test, y_train, y_test = train_test_split(X_data_dup, labels_dup)

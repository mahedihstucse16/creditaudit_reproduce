import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['label'])
target = df['label']

idx = np.arange(len(target))
minor = idx[np.asarray(target) == 1]
idx = np.concatenate([idx, np.repeat(minor, 3)])
features_dup, target_dup = features.iloc[idx], target.iloc[idx]
X_train, X_test, y_train, y_test = train_test_split(features_dup, target_dup)

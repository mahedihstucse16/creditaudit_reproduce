import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['label'])
target = df['label']

print(df['label'].value_counts(normalize=True))

from sklearn.decomposition import PCA
features_p = PCA(n_components=5).fit_transform(features)
print(cross_val_score(RandomForestClassifier(), features_p, target, cv=5))

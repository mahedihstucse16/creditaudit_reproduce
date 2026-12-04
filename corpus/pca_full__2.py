import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['label'])
y = df['label']

print(df.shape)

from sklearn.decomposition import PCA
X_p = PCA(n_components=5).fit_transform(X)
print(cross_val_score(RandomForestClassifier(), X_p, y, cv=5))

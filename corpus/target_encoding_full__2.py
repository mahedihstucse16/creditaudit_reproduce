import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['target'])
labels = df['target']

df.info()

print(df['target'].value_counts(normalize=True))

from sklearn.preprocessing import TargetEncoder
enc = TargetEncoder()
X_data_enc = enc.fit_transform(X_data, labels)
X_train, X_test, y_train, y_test = train_test_split(X_data_enc, labels, random_state=3)

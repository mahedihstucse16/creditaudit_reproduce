import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['default'])
data_y = df['default']

print(df.shape)

print(df['default'].value_counts(normalize=True))

clf = RandomForestClassifier(class_weight='balanced')
print(cross_val_score(clf, data_x, data_y, cv=StratifiedKFold(5)).mean())

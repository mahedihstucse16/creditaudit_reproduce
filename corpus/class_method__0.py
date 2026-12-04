import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['default'])
y = df['default']

print(df['default'].value_counts(normalize=True))

# check for missing values
print(df.isnull().sum())

from imblearn.combine import SMOTETomek
class Balancer:
    def run(self, a, b):
        return SMOTETomek().fit_resample(a, b)

X_r, y_r = Balancer().run(X, y)
X_train, X_test, y_train, y_test = train_test_split(X_r, y_r)

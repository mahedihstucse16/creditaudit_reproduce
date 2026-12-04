import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['default'])
target = df['default']

from imblearn.combine import SMOTETomek
def balance(a, b):
    s = SMOTETomek(random_state=0)
    a2, b2 = s.fit_resample(a, b)
    return a2, b2

features_b, target_b = balance(features, target)
X_train, X_test, y_train, y_test = train_test_split(features_b, target_b)

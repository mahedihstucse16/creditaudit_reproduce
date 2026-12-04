import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['target'])
labels = df['target']

# check for missing values
print(df.isnull().sum())

df.head()

print(df.describe())

from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import make_pipeline
X_train, X_test, y_train, y_test = train_test_split(X_data, labels, test_size=0.25)
pipe = make_pipeline(BorderlineSMOTE(), LogisticRegression(max_iter=1000))
grid = GridSearchCV(pipe, {'logisticregression__C': [0.1, 1, 10]}, cv=5)
grid.fit(X_train, y_train)
print(grid.score(X_test, y_test))

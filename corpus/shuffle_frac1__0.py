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

import seaborn as sns
sns.countplot(x='default', data=df)

df = df.sample(frac=1, random_state=0).reset_index(drop=True)
X = df.drop(columns='default'); y = df['default']
X_train, X_test, y_train, y_test = train_test_split(X, y)

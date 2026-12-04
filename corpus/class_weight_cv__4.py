import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['Class'])
target = df['Class']

import seaborn as sns
sns.countplot(x='Class', data=df)

df.head()

# check for missing values
print(df.isnull().sum())

clf = RandomForestClassifier(class_weight='balanced')
print(cross_val_score(clf, features, target, cv=StratifiedKFold(5)).mean())

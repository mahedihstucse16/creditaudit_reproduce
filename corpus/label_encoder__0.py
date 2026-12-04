import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['target'])
target = df['target']

print(df['target'].value_counts(normalize=True))

import seaborn as sns
sns.countplot(x='target', data=df)

print(df.describe())

from sklearn.preprocessing import LabelEncoder
target = LabelEncoder().fit_transform(target)
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2)

import matplotlib.pyplot as plt
plt.show()

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['target'])
y = df['target']

# check for missing values
print(df.isnull().sum())

print(df['target'].value_counts(normalize=True))

df.info()

minority = df[df['target'] == 1]
majority = df[df['target'] == 0]
minority_os = minority.sample(n=len(majority), replace=True, random_state=1)
balanced = pd.concat([majority, minority_os]).reset_index(drop=True)
X_train, X_test, y_train, y_test = train_test_split(balanced.drop(columns='target'), balanced['target'])

import matplotlib.pyplot as plt
plt.show()

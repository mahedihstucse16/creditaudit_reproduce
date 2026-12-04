import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['label'])
y = df['label']

import seaborn as sns
sns.countplot(x='label', data=df)

df.head()

df.info()

minority = df[df['label'] == 1]
majority = df[df['label'] == 0]
minority_os = minority.sample(n=len(majority), replace=True, random_state=1)
balanced = pd.concat([majority, minority_os]).reset_index(drop=True)
X_train, X_test, y_train, y_test = train_test_split(balanced.drop(columns='label'), balanced['label'])

import matplotlib.pyplot as plt
plt.show()

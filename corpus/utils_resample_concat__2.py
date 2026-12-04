import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['label'])
target = df['label']

import seaborn as sns
sns.countplot(x='label', data=df)

df.info()

print(df.shape)

from sklearn.utils import resample
df_major = df[df['label'] == 0]
df_minor = df[df['label'] == 1]
df_minor_up = resample(df_minor, replace=True, n_samples=len(df_major), random_state=123)
df_up = pd.concat([df_major, df_minor_up])
features = df_up.drop('label', axis=1)
target = df_up['label']
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.25)

import matplotlib.pyplot as plt
plt.show()

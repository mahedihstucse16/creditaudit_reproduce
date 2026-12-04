import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['target'])
y = df['target']

df.head()

print(df['target'].value_counts(normalize=True))

pos = df[df['target'] == 1]
df_big = pd.concat([df] + [pos] * 4, ignore_index=True)
X_train, X_test, y_train, y_test = train_test_split(df_big.drop(columns='target'), df_big['target'])

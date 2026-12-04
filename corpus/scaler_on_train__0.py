import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['target'])
labels = df['target']

print(df['target'].value_counts(normalize=True))

df.head()

from sklearn.preprocessing import StandardScaler
X_train, X_test, y_train, y_test = train_test_split(X_data, labels, test_size=0.2)
sc = StandardScaler()
sc.fit(X_train)
X_train = sc.transform(X_train)
X_test = sc.transform(X_test)
clf = LogisticRegression().fit(X_train, y_train)

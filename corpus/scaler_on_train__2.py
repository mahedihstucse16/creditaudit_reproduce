import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['default'])
data_y = df['default']

import seaborn as sns
sns.countplot(x='default', data=df)

from sklearn.preprocessing import StandardScaler
X_train, X_test, y_train, y_test = train_test_split(data_x, data_y, test_size=0.2)
sc = StandardScaler()
sc.fit(X_train)
X_train = sc.transform(X_train)
X_test = sc.transform(X_test)
clf = LogisticRegression().fit(X_train, y_train)

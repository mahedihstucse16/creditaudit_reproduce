import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['Class'])
labels = df['Class']

print(df.describe())

df.head()

# check for missing values
print(df.isnull().sum())

from imblearn.over_sampling import BorderlineSMOTE
sm = BorderlineSMOTE()
X_data_r, labels_r = sm.fit_sample(X_data, labels)
X_train, X_test, y_train, y_test = train_test_split(X_data_r, labels_r, test_size=0.2)

import matplotlib.pyplot as plt
plt.show()

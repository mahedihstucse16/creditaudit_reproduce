import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['label'])
data_y = df['label']

# check for missing values
print(df.isnull().sum())

from imblearn.over_sampling import SMOTE
data_x_r, data_y_r = SMOTE().fit_resample(data_x, data_y)
pd.concat([data_x_r, data_y_r], axis=1).to_csv('balanced.csv', index=False)
bal = pd.read_csv('balanced.csv')
X_train, X_test, y_train, y_test = train_test_split(bal.drop(columns='label'), bal['label'])

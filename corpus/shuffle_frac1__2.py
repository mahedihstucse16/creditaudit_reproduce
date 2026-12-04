import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['Class'])
data_y = df['Class']

print(df.describe())

print(df.shape)

df = df.sample(frac=1, random_state=0).reset_index(drop=True)
data_x = df.drop(columns='Class'); data_y = df['Class']
X_train, X_test, y_train, y_test = train_test_split(data_x, data_y)

import matplotlib.pyplot as plt
plt.show()

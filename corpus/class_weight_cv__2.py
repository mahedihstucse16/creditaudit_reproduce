import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X = df.drop(columns=['target'])
y = df['target']

clf = RandomForestClassifier(class_weight='balanced')
print(cross_val_score(clf, X, y, cv=StratifiedKFold(5)).mean())

import matplotlib.pyplot as plt
plt.show()

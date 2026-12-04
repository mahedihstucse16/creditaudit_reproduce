import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['target'])
data_y = df['target']

print(df.describe())

# check for missing values
print(df.isnull().sum())

from sklearn.decomposition import PCA
data_x_p = PCA(n_components=5).fit_transform(data_x)
print(cross_val_score(RandomForestClassifier(), data_x_p, data_y, cv=5))

import matplotlib.pyplot as plt
plt.show()

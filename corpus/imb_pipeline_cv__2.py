import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['target'])
labels = df['target']

print(df.shape)

# check for missing values
print(df.isnull().sum())

from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline
pipe = ImbPipeline([('sampler', ADASYN()), ('clf', RandomForestClassifier())])
print(cross_val_score(pipe, X_data, labels, cv=5, scoring='roc_auc').mean())

import matplotlib.pyplot as plt
plt.show()

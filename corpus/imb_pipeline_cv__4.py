import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['Class'])
data_y = df['Class']

df.head()

df.info()

from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
pipe = ImbPipeline([('sampler', SMOTETomek()), ('clf', RandomForestClassifier())])
print(cross_val_score(pipe, data_x, data_y, cv=5, scoring='roc_auc').mean())

import matplotlib.pyplot as plt
plt.show()

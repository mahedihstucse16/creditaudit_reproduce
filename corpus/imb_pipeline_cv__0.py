import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
features = df.drop(columns=['label'])
target = df['label']

df.info()

print(df.describe())

print(df.shape)

from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
pipe = ImbPipeline([('sampler', BorderlineSMOTE()), ('clf', RandomForestClassifier())])
print(cross_val_score(pipe, features, target, cv=5, scoring='roc_auc').mean())

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
data_x = df.drop(columns=['default'])
data_y = df['default']

df.head()

print(df.shape)

from imblearn.over_sampling import SMOTE
class Balancer:
    def run(self, a, b):
        return SMOTE().fit_resample(a, b)

data_x_r, data_y_r = Balancer().run(data_x, data_y)
X_train, X_test, y_train, y_test = train_test_split(data_x_r, data_y_r)

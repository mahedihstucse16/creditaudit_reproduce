import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


df = pd.read_csv('data.csv')
X_data = df.drop(columns=['label'])
labels = df['label']

df.info()

from sklearn.preprocessing import StandardScaler
X_data = StandardScaler().fit_transform(X_data)
X_train, X_test, y_train, y_test = train_test_split(X_data, labels, test_size=0.2)

"""E3: resampling factorial. 6 classifiers x 7 conditions x 3 datasets.
Baseline condition = class-weighted learner, no resampling.
Every other condition = unweighted learner + sampler fitted INSIDE the training fold.
"""
import os, time, numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
import cr_common as C

OUT = 'res_resampling.csv'
RS = C.RS


def zoo(balanced):
    cw = 'balanced' if balanced else None
    sc = lambda e: Pipeline([('sc', StandardScaler()), ('clf', e)])
    return {
        'LR': sc(LogisticRegression(max_iter=2000, class_weight=cw, random_state=RS)),
        'kNN': sc(KNeighborsClassifier(n_neighbors=5)),
        'GNB': sc(GaussianNB()),
        'DT': DecisionTreeClassifier(class_weight=cw, random_state=RS),
        'RF': RandomForestClassifier(n_estimators=150, class_weight=cw, n_jobs=1,
                                     random_state=RS),
        'HistGB': HistGradientBoostingClassifier(random_state=RS),
    }

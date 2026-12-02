"""Classifier panel. All models wrapped in a scaling pipeline where required."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, StackingClassifier)
from sklearn.neural_network import MLPClassifier

RS = 42


def _sc(est):
    return Pipeline([('sc', StandardScaler()), ('clf', est)])


def build_models(balanced=True):
    cw = 'balanced' if balanced else None
    return {
        'LR':       _sc(LogisticRegression(max_iter=2000, class_weight=cw, random_state=RS)),
        'LDA':      _sc(LinearDiscriminantAnalysis()),
        'GNB':      _sc(GaussianNB()),
        'kNN':      _sc(KNeighborsClassifier(n_neighbors=5)),
        'SVM-RBF':  _sc(SVC(probability=True, class_weight=cw, random_state=RS)),
        'DT':       DecisionTreeClassifier(class_weight=cw, random_state=RS),
        'RF':       RandomForestClassifier(n_estimators=300, class_weight=cw,
                                           n_jobs=1, random_state=RS),
        'ExtraTrees': ExtraTreesClassifier(n_estimators=300, class_weight=cw,
                                           n_jobs=1, random_state=RS),
        'AdaBoost': AdaBoostClassifier(random_state=RS),
        'GBM':      GradientBoostingClassifier(random_state=RS),
        'HistGB':   HistGradientBoostingClassifier(random_state=RS),
        'MLP':      _sc(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600,
                                      random_state=RS)),
        'Stacking': StackingClassifier(
            estimators=[('rf', RandomForestClassifier(n_estimators=150, class_weight=cw,
                                                      n_jobs=1, random_state=RS)),
                        ('hgb', HistGradientBoostingClassifier(random_state=RS)),
                        ('svm', _sc(SVC(probability=True, class_weight=cw, random_state=RS))),
                        ('lr', _sc(LogisticRegression(max_iter=2000, class_weight=cw,
                                                      random_state=RS)))],
            final_estimator=LogisticRegression(max_iter=2000, random_state=RS),
            cv=3, n_jobs=1),
    }


# Fast subset used for the resampling factorial (6 x 7 x 3 design)
FAST = ['LR', 'kNN', 'DT', 'RF', 'HistGB', 'GNB']

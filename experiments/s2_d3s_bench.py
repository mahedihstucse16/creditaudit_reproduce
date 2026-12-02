"""Step 2b: a labelled corpus of evaluation scripts, and D3s scored against it.

The corpus is constructed, not sampled: each file instantiates one of 28 idioms
for how imbalance handling and preprocessing are written in practice, with
varied variable names, resamplers, import styles, notebook or script form, and
unrelated exploratory code around the part that matters. Every file carries its
ground truth. Five idioms are leaks that D3s is expected to miss by design, so
the corpus measures the check's limits as well as its coverage.

Because the authors wrote both the corpus and the check, the sensitivity on
the covered idioms is a statement about coverage, not an independent estimate.
The informative use of the corpus is comparative: the same files are given to
an independent static analyser in the tool-comparison notebook.

Writes results_s2/d3s_corpus/<id>.{py,ipynb}, results_s2/d3s_corpus/labels.csv
and results_s2/d3s_summary.json.
"""
import json, os, random, time
import pandas as pd
import credaudit as CA
from s2_eval import wilson

OUT = 'results_s2/d3s_corpus'
VARIANTS = 6
SAMPLERS = [('imblearn.over_sampling', 'SMOTE'), ('imblearn.over_sampling', 'RandomOverSampler'),
            ('imblearn.over_sampling', 'ADASYN'), ('imblearn.over_sampling', 'BorderlineSMOTE'),
            ('imblearn.combine', 'SMOTETomek')]
NAMES = [('X', 'y'), ('features', 'target'), ('X_data', 'labels'), ('data_x', 'data_y')]

HEADER = '''import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
'''
EDA = ['print(df.shape)', 'df.head()', 'print(df.describe())',
       "print(df['{t}'].value_counts(normalize=True))", 'df.info()',
       "import seaborn as sns\nsns.countplot(x='{t}', data=df)",
       '# check for missing values\nprint(df.isnull().sum())']
LOAD = "df = pd.read_csv('data.csv')\n{X} = df.drop(columns=['{t}'])\n{y} = df['{t}']"

# (id, label, expected D3s severity, body). Placeholders: {X} {y} {S} {mod} {t}
IDIOMS = [
 # ---- leaks D3s is designed to catch
 ('imb_full_split', 'leak', 'critical', '''from {mod} import {S}
{X}_res, {y}_res = {S}(random_state=42).fit_resample({X}, {y})
X_train, X_test, y_train, y_test = train_test_split({X}_res, {y}_res, test_size=0.2, random_state=42)
clf = RandomForestClassifier().fit(X_train, y_train)
print(classification_report(y_test, clf.predict(X_test)))'''),
 ('imb_full_cv', 'leak', 'critical', '''from {mod} import {S}
sampler = {S}()
{X}_bal, {y}_bal = sampler.fit_resample({X}, {y})
scores = cross_val_score(LogisticRegression(max_iter=1000), {X}_bal, {y}_bal, cv=5, scoring='roc_auc')
print(scores.mean())'''),
 ('imb_full_kfold_loop', 'leak', 'critical', '''from {mod} import {S}
{X}, {y} = {S}().fit_resample({X}, {y})
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
aucs = []
for tr, te in skf.split({X}, {y}):
    m = RandomForestClassifier().fit({X}.iloc[tr], {y}.iloc[tr])
    aucs.append(roc_auc_score({y}.iloc[te], m.predict_proba({X}.iloc[te])[:, 1]))
print(np.mean(aucs))'''),
 ('utils_resample_concat', 'leak', 'critical', '''from sklearn.utils import resample
df_major = df[df['{t}'] == 0]
df_minor = df[df['{t}'] == 1]
df_minor_up = resample(df_minor, replace=True, n_samples=len(df_major), random_state=123)
df_up = pd.concat([df_major, df_minor_up])
{X} = df_up.drop('{t}', axis=1)
{y} = df_up['{t}']
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.25)'''),
 ('df_sample_replace', 'leak', 'critical', '''minority = df[df['{t}'] == 1]
majority = df[df['{t}'] == 0]
minority_os = minority.sample(n=len(majority), replace=True, random_state=1)
balanced = pd.concat([majority, minority_os]).reset_index(drop=True)
X_train, X_test, y_train, y_test = train_test_split(balanced.drop(columns='{t}'), balanced['{t}'])'''),
 ('resample_train_then_cv', 'leak', 'critical', '''from {mod} import {S}
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, stratify={y}, random_state=7)
X_tr_bal, y_tr_bal = {S}().fit_resample(X_train, y_train)
cv_scores = cross_val_score(RandomForestClassifier(n_estimators=200), X_tr_bal, y_tr_bal, cv=10)
print('CV accuracy', cv_scores.mean())'''),
 ('resample_train_then_grid', 'leak', 'critical', '''from {mod} import {S}
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.3)
X_os, y_os = {S}(random_state=1).fit_resample(X_train, y_train)
grid = GridSearchCV(RandomForestClassifier(), {{'max_depth': [3, 5, None]}}, cv=5)
grid.fit(X_os, y_os)
print(grid.best_score_)'''),
 ('resample_test_partition', 'leak', 'critical', '''from {mod} import {S}
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.2)
X_train, y_train = {S}().fit_resample(X_train, y_train)
X_test, y_test = {S}().fit_resample(X_test, y_test)
clf = LogisticRegression(max_iter=500).fit(X_train, y_train)
print(clf.score(X_test, y_test))'''),
 ('helper_function', 'leak', 'critical', '''from {mod} import {S}
def balance(a, b):
    s = {S}(random_state=0)
    a2, b2 = s.fit_resample(a, b)
    return a2, b2

{X}_b, {y}_b = balance({X}, {y})
X_train, X_test, y_train, y_test = train_test_split({X}_b, {y}_b)'''),
 ('old_api_fit_sample', 'leak', 'critical', '''from {mod} import {S}
sm = {S}()
{X}_r, {y}_r = sm.fit_sample({X}, {y})
X_train, X_test, y_train, y_test = train_test_split({X}_r, {y}_r, test_size=0.2)'''),
 ('selectkbest_full', 'leak', 'critical', '''from sklearn.feature_selection import SelectKBest, f_classif
{X}_sel = SelectKBest(f_classif, k=10).fit_transform({X}, {y})
print(cross_val_score(LogisticRegression(max_iter=1000), {X}_sel, {y}, cv=5).mean())'''),
 ('target_encoding_full', 'leak', 'critical', '''from sklearn.preprocessing import TargetEncoder
enc = TargetEncoder()
{X}_enc = enc.fit_transform({X}, {y})
X_train, X_test, y_train, y_test = train_test_split({X}_enc, {y}, random_state=3)'''),
 # ---- unsupervised preprocessing fitted on everything: a mild leak, flagged as warn
 ('scaler_full', 'mild', 'warn', '''from sklearn.preprocessing import StandardScaler
{X} = StandardScaler().fit_transform({X})
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.2)'''),
 ('imputer_full', 'mild', 'warn', '''from sklearn.impute import SimpleImputer
imp = SimpleImputer(strategy='median')
imp.fit({X})
{X}_imp = imp.transform({X})
X_train, X_test, y_train, y_test = train_test_split({X}_imp, {y})'''),
 ('pca_full', 'mild', 'warn', '''from sklearn.decomposition import PCA
{X}_p = PCA(n_components=5).fit_transform({X})
print(cross_val_score(RandomForestClassifier(), {X}_p, {y}, cv=5))'''),
 # ---- correct code
 ('split_then_resample', 'clean', 'ok', '''from {mod} import {S}
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.2, stratify={y})
X_train_res, y_train_res = {S}(random_state=42).fit_resample(X_train, y_train)
clf = RandomForestClassifier().fit(X_train_res, y_train_res)
print(roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1]))'''),
 ('imb_pipeline_cv', 'clean', 'ok', '''from {mod} import {S}
from imblearn.pipeline import Pipeline as ImbPipeline
pipe = ImbPipeline([('sampler', {S}()), ('clf', RandomForestClassifier())])
print(cross_val_score(pipe, {X}, {y}, cv=5, scoring='roc_auc').mean())'''),
 ('imb_pipeline_grid', 'clean', 'ok', '''from {mod} import {S}
from imblearn.pipeline import make_pipeline
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.25)
pipe = make_pipeline({S}(), LogisticRegression(max_iter=1000))
grid = GridSearchCV(pipe, {{'logisticregression__C': [0.1, 1, 10]}}, cv=5)
grid.fit(X_train, y_train)
print(grid.score(X_test, y_test))'''),
 ('class_weight_cv', 'clean', 'ok', '''clf = RandomForestClassifier(class_weight='balanced')
print(cross_val_score(clf, {X}, {y}, cv=StratifiedKFold(5)).mean())'''),
 ('scaler_on_train', 'clean', 'ok', '''from sklearn.preprocessing import StandardScaler
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.2)
sc = StandardScaler()
sc.fit(X_train)
X_train = sc.transform(X_train)
X_test = sc.transform(X_test)
clf = LogisticRegression().fit(X_train, y_train)'''),
 ('shuffle_frac1', 'clean', 'ok', '''df = df.sample(frac=1, random_state=0).reset_index(drop=True)
{X} = df.drop(columns='{t}'); {y} = df['{t}']
X_train, X_test, y_train, y_test = train_test_split({X}, {y})'''),
 ('bootstrap_ci', 'clean', 'ok', '''from sklearn.utils import resample
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.3)
clf = RandomForestClassifier().fit(X_train, y_train)
p = clf.predict_proba(X_test)[:, 1]
boot = []
for i in range(1000):
    yy, pp = resample(np.asarray(y_test), p, replace=True, random_state=i)
    boot.append(roc_auc_score(yy, pp))
print(np.percentile(boot, [2.5, 97.5]))'''),
 ('label_encoder', 'clean', 'ok', '''from sklearn.preprocessing import LabelEncoder
{y} = LabelEncoder().fit_transform({y})
X_train, X_test, y_train, y_test = train_test_split({X}, {y}, test_size=0.2)'''),
 # ---- leaks D3s is expected to miss
 ('manual_concat_dup', 'leak', 'ok', '''pos = df[df['{t}'] == 1]
df_big = pd.concat([df] + [pos] * 4, ignore_index=True)
X_train, X_test, y_train, y_test = train_test_split(df_big.drop(columns='{t}'), df_big['{t}'])'''),
 ('np_repeat_index', 'leak', 'ok', '''idx = np.arange(len({y}))
minor = idx[np.asarray({y}) == 1]
idx = np.concatenate([idx, np.repeat(minor, 3)])
{X}_dup, {y}_dup = {X}.iloc[idx], {y}.iloc[idx]
X_train, X_test, y_train, y_test = train_test_split({X}_dup, {y}_dup)'''),
 ('disk_round_trip', 'leak', 'ok', '''from {mod} import {S}
{X}_r, {y}_r = {S}().fit_resample({X}, {y})
pd.concat([{X}_r, {y}_r], axis=1).to_csv('balanced.csv', index=False)
bal = pd.read_csv('balanced.csv')
X_train, X_test, y_train, y_test = train_test_split(bal.drop(columns='{t}'), bal['{t}'])'''),
 ('getattr_dynamic', 'leak', 'ok', '''from {mod} import {S}
s = {S}()
method = getattr(s, 'fit_' + 'resample')
{X}_r, {y}_r = method({X}, {y})
X_train, X_test, y_train, y_test = train_test_split({X}_r, {y}_r)'''),
 ('class_method', 'leak', 'ok', '''from {mod} import {S}
class Balancer:
    def run(self, a, b):
        return {S}().fit_resample(a, b)

{X}_r, {y}_r = Balancer().run({X}, {y})
X_train, X_test, y_train, y_test = train_test_split({X}_r, {y}_r)'''),
]


def render(idiom, rng):
    iid, label, expect, body = idiom
    X, y = rng.choice(NAMES)
    mod, S = rng.choice(SAMPLERS)
    t = rng.choice(['target', 'default', 'Class', 'label'])
    fill = dict(X=X, y=y, mod=mod, S=S, t=t)
    cells = [HEADER, LOAD.format(**fill)]
    for line in rng.sample(EDA, rng.randint(0, 3)):
        cells.append(line.format(t=t))
    cells.append(body.format(**fill))
    if rng.random() < 0.5:
        cells.append("import matplotlib.pyplot as plt\nplt.show()")
    return cells, dict(X=X, y=y, sampler=S, target=t)


def as_notebook(cells, rng):
    nbcells = []
    for c in cells:
        if rng.random() < 0.4:
            nbcells.append(dict(cell_type='markdown', metadata={}, source=['## Step']))
        src = c if rng.random() < 0.8 else '%matplotlib inline\n' + c
        nbcells.append(dict(cell_type='code', metadata={}, execution_count=None,
                            outputs=[], source=[l + '\n' for l in src.split('\n')]))
    return json.dumps(dict(cells=nbcells, metadata=dict(kernelspec=dict(name='python3',
                      display_name='Python 3', language='python')), nbformat=4, nbformat_minor=5),
                      indent=1)


def build():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(20261027)
    rows = []
    for idiom in IDIOMS:
        for v in range(VARIANTS):
            cells, meta = render(idiom, rng)
            nb = v % 2 == 1
            fid = f'{idiom[0]}__{v}'
            path = f'{OUT}/{fid}.{"ipynb" if nb else "py"}'
            open(path, 'w').write(as_notebook(cells, rng) if nb else '\n\n'.join(cells) + '\n')
            rows.append(dict(file=os.path.basename(path), idiom=idiom[0], label=idiom[1],
                             expected=idiom[2], blind=(idiom[1] == 'leak' and idiom[2] == 'ok'),
                             notebook=nb, **meta))
    lab = pd.DataFrame(rows)
    lab.to_csv(f'{OUT}/labels.csv', index=False)
    return lab


def score(lab):
    sev, times = [], []
    for f in lab.file:
        src = open(f'{OUT}/{f}').read()
        t0 = time.perf_counter()
        r = CA.pipeline_order_source(src, filename=f)
        times.append(time.perf_counter() - t0)
        sev.append(r.severity)
    lab = lab.assign(d3s=sev, seconds=times)
    lab['flag_crit'] = lab.d3s == 'critical'
    lab['flag_any'] = lab.d3s != 'ok'
    S = {}
    leak = lab[lab.label == 'leak']
    cov = leak[~leak.blind]
    for name, g, col in [('sensitivity_all_leaks', leak, 'flag_crit'),
                         ('sensitivity_covered_idioms', cov, 'flag_crit'),
                         ('sensitivity_blind_idioms', leak[leak.blind], 'flag_crit'),
                         ('mild_flagged_any', lab[lab.label == 'mild'], 'flag_any')]:
        k, n = int(g[col].sum()), len(g)
        S[name] = dict(zip(('rate', 'lo', 'hi'), wilson(k, n)), k=k, n=n)
    clean = lab[lab.label == 'clean']
    k, n = int((~clean.flag_any).sum()), len(clean)
    S['specificity'] = dict(zip(('rate', 'lo', 'hi'), wilson(k, n)), k=k, n=n)
    S['agreement_with_expected'] = float((lab.d3s == lab.expected).mean())
    S['per_idiom'] = {i: dict(label=g.label.iloc[0], expected=g.expected.iloc[0],
                              observed=g.d3s.value_counts().to_dict())
                      for i, g in lab.groupby('idiom', sort=False)}
    S['median_ms'] = float(lab.seconds.median() * 1000)
    S['max_ms'] = float(lab.seconds.max() * 1000)
    S['n_files'] = len(lab)
    S['n_notebooks'] = int(lab.notebook.sum())
    lab.to_csv('results_s2/d3s_scored.csv', index=False)
    json.dump(S, open('results_s2/d3s_summary.json', 'w'), indent=1)
    return lab, S


if __name__ == '__main__':
    lab = build()
    lab, S = score(lab)
    print(f"{S['n_files']} files ({S['n_notebooks']} notebooks), median {S['median_ms']:.1f} ms")
    for k in ('sensitivity_covered_idioms', 'sensitivity_blind_idioms', 'sensitivity_all_leaks',
              'mild_flagged_any', 'specificity'):
        v = S[k]
        print(f"  {k:28s} {v['k']}/{v['n']} = {v['rate']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]")
    print(f"  agreement with expected severity: {S['agreement_with_expected']:.3f}")
    bad = lab[lab.d3s != lab.expected]
    if len(bad):
        print('MISMATCHES:')
        print(bad[['file', 'label', 'expected', 'd3s']].to_string(index=False))

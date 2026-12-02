"""Head-to-head comparison of the battery with three published tools.

    rows    D2 / D2b             vs  Deepchecks TrainTestSamplesMix
    tables  D5 (power-aware)     vs  mlscorecheck, one test set, no k-fold
    code    D3s                  vs  leakage-analysis (Yang et al., 2022)

Every tool sees identical inputs and runs on the same machine, so detection
rates and runtimes are comparable. A tool that cannot be installed is recorded
as not run, with the reason, and the rest of the comparison proceeds; nothing
is imputed for it.
"""
import importlib, json, os, subprocess, sys, time, traceback
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, cohen_kappa_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

import cr_common as C
import credaudit as CA
import s2_data as D

SAMPLERS = ['RandomOver', 'SMOTE', 'ADASYN', 'SMOTETomek', 'RandomUnder']


def have(mod):
    try:
        importlib.import_module(mod)
        return True, ''
    except Exception as e:                       # noqa: BLE001 - record any import failure
        return False, f'{type(e).__name__}: {e}'


def version(mod):
    try:
        return importlib.import_module(mod).__version__
    except Exception:
        return None


# ------------------------------------------------------------ partitions
def partitions(X, y, sampler, seed):
    rs = C.SAMPLERS[sampler]
    Xf = D.impute(X)
    Xs, ys = rs(Xf, y, seed=seed)
    a, b, ya, yb = train_test_split(Xs, ys, test_size=.2, stratify=ys, random_state=seed + 7919)  # split seed independent of the resampler's
    leaky = (a, ya, b, yb)
    a, b, ya, yb = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed + 7919)  # split seed independent of the resampler's
    a, b = D.impute(a, b)
    a, ya = rs(a, ya, seed=seed)
    return leaky, (a, ya, b, yb)


def scores_table(a, ya, b, yb, seed):
    ms = {
        'LR': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        'DT': DecisionTreeClassifier(max_depth=5, random_state=seed),
        'kNN': make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        'GNB': make_pipeline(StandardScaler(), GaussianNB()),
        'RF': RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=seed),   # as in s2_eval.py
        'HistGB': HistGradientBoostingClassifier(random_state=seed),
    }
    rows = []
    for name, m in ms.items():
        p = m.fit(a, ya).predict(b)
        rows.append(dict(model=name, acc=round(accuracy_score(yb, p), 2),
                         kappa=round(cohen_kappa_score(yb, p), 2),
                         sens=round(recall_score(yb, p, pos_label=1, zero_division=0), 2),
                         spec=round(recall_score(yb, p, pos_label=0, zero_division=0), 2)))
    return rows


# ------------------------------------------------------------ adapters
def deepchecks_mix(a, ya, b, yb):
    """Fraction of test rows that also occur in training, by Deepchecks, and
    whether its own default condition on that check fails."""
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.checks import TrainTestSamplesMix
    cols = [f'f{i}' for i in range(a.shape[1])]
    tr = pd.DataFrame(a, columns=cols); tr['label'] = ya
    te = pd.DataFrame(b, columns=cols); te['label'] = yb
    dtr = Dataset(tr, label='label', cat_features=[])
    dte = Dataset(te, label='label', cat_features=[])
    chk = TrainTestSamplesMix()
    try:
        chk = chk.add_condition_duplicates_ratio_less_or_equal()
    except Exception:                        # older or newer API: run without a condition
        pass
    t0 = time.perf_counter()
    res = chk.run(dtr, dte)
    dt = time.perf_counter() - t0
    v = res.value
    ratio = v.get('ratio') if isinstance(v, dict) else float(v)
    passed = None
    try:
        passed = bool(res.passed_conditions())
    except Exception:
        pass
    return dict(dc_ratio=float(ratio), dc_flag_default=(passed is False),
                dc_flag_1pct=float(ratio) > 0.01, dc_seconds=dt)


def mlscorecheck_table(rows, p, n, eps=0.005):
    """Does any row's (acc, sens, spec) contradict a test set of p positives and
    n negatives? eps is the rounding uncertainty of two-decimal reporting."""
    from mlscorecheck.check.binary import check_1_testset_no_kfold
    t0 = time.perf_counter()
    bad = bad_k = 0
    for r in rows:
        res = check_1_testset_no_kfold(testset={'p': int(p), 'n': int(n)},
                                       scores={'acc': r['acc'], 'sens': r['sens'],
                                               'spec': r['spec']}, eps=eps)
        bad += bool(res['inconsistency'])
        # the same check on accuracy and kappa alone, the inputs the table test uses
        res = check_1_testset_no_kfold(testset={'p': int(p), 'n': int(n)},
                                       scores={'acc': r['acc'], 'kappa': r['kappa']}, eps=eps)
        bad_k += bool(res['inconsistency'])
    return dict(msc_inconsistent_rows=bad, msc_flag=bad > 0,
                msc_ak_inconsistent_rows=bad_k, msc_ak_flag=bad_k > 0,
                msc_seconds=time.perf_counter() - t0)


# ------------------------------------------------------------ benchmark A + B
def run_rows_and_tables(keys, reps, log=print):
    dc_ok, dc_why = have('deepchecks')
    msc_ok, msc_why = have('mlscorecheck')
    out = []
    for key in keys:
        X, y = D.load(key)
        X = X.values
        pi = float(np.mean(y))
        n_test_claim = int(round(0.2 * len(y)))
        p_claim = int(round(n_test_claim * pi)); n_claim = n_test_claim - p_claim
        for sampler in SAMPLERS:
            for seed in range(reps):
                leaky, correct = partitions(X, y, sampler, seed)
                for proto, (a, ya, b, yb) in (('leaky', leaky), ('correct', correct)):
                    rec = dict(dataset=key, sampler=sampler, protocol=proto, seed=seed,
                               n_test=len(yb), pi_test=float(np.mean(yb)))
                    t0 = time.perf_counter(); f2 = CA.partition_overlap(a, b)
                    rec['d2_seconds'] = time.perf_counter() - t0
                    t0 = time.perf_counter(); f2b = CA.interpolation_overlap(a, ya, b, yb)
                    rec['d2b_seconds'] = time.perf_counter() - t0
                    rec.update(d2=f2.severity == 'critical', d2b=f2b.severity == 'critical',
                               d2_frac=f2.detail['fraction'])
                    if dc_ok:
                        try:
                            rec.update(deepchecks_mix(a, ya, b, yb))
                        except Exception as e:     # noqa: BLE001
                            rec['dc_error'] = f'{type(e).__name__}: {e}'
                    rows = scores_table(a, ya, b, yb, seed)
                    tab = [(r['model'], r['acc'], r['kappa']) for r in rows]
                    t0 = time.perf_counter()
                    f5 = CA.kappa_consistency(tab, pi=pi)
                    rec['d5p_seconds'] = time.perf_counter() - t0
                    rec.update(d5p=f5.severity == 'critical', d5p_inconclusive=f5.detail['inconclusive'],
                               d5=CA.kappa_consistency(tab).severity == 'critical')
                    if msc_ok:
                        try:
                            rec.update(mlscorecheck_table(rows, p_claim, n_claim))
                        except Exception as e:     # noqa: BLE001
                            rec['msc_error'] = f'{type(e).__name__}: {e}'
                    rec['table'] = json.dumps(rows)
                    out.append(rec)
            log(f'  {key} {sampler}: {reps} replicates done')
    meta = dict(deepchecks=dict(installed=dc_ok, reason=dc_why, version=version('deepchecks')),
                mlscorecheck=dict(installed=msc_ok, reason=msc_why, version=version('mlscorecheck')))
    return pd.DataFrame(out), meta


# ------------------------------------------------------------ benchmark C
LEAK_WORDS = ('preprocessing leakage', 'pre-processing leakage', 'overlap leakage',
              'multi-test leakage', 'multitest leakage', 'data leakage')


def run_code(corpus_dir, analyser_cmd=None, log=print):
    """D3s on every corpus file; the external analyser too when a command is
    given. analyser_cmd is a list with '{file}' where the path goes."""
    lab = pd.read_csv(os.path.join(corpus_dir, 'labels.csv'))
    rows = []
    for f in lab.file:
        path = os.path.join(corpus_dir, f)
        src = open(path).read()
        t0 = time.perf_counter()
        r = CA.pipeline_order_source(src, filename=f)
        rec = dict(file=f, d3s=r.severity, d3s_seconds=time.perf_counter() - t0)
        if analyser_cmd:
            py = path
            if f.endswith('.ipynb'):
                py = path[:-6] + '_converted.py'
                cells = CA._notebook_source(src)
                open(py, 'w').write('\n\n'.join(cells) + '\n')
            cmd = [c.replace('{file}', py) for c in analyser_cmd]
            t0 = time.perf_counter()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                text = (p.stdout + '\n' + p.stderr)
                # the analyser writes a report beside the input; read it if present
                for ext in ('.html', '.json', '.txt'):
                    for cand in (py + ext, os.path.splitext(py)[0] + ext):
                        if os.path.exists(cand):
                            text += '\n' + open(cand, errors='ignore').read()
                low = text.lower()
                rec.update(ext_returncode=p.returncode,
                           ext_flag=any(w in low for w in LEAK_WORDS) and p.returncode == 0,
                           ext_types=';'.join(sorted({w for w in LEAK_WORDS if w in low})),
                           ext_seconds=time.perf_counter() - t0,
                           ext_output_tail=text[-1500:])
            except Exception as e:                 # noqa: BLE001
                rec.update(ext_error=f'{type(e).__name__}: {e}', ext_seconds=time.perf_counter() - t0)
        rows.append(rec)
    return lab.merge(pd.DataFrame(rows), on='file')


# ------------------------------------------------------------ summaries
def wilson(k, n, z=1.959964):
    if n == 0:
        return dict(rate=float('nan'), lo=float('nan'), hi=float('nan'), k=0, n=0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(rate=p, lo=max(0.0, c - h), hi=min(1.0, c + h), k=int(k), n=int(n))


def summarise_rows(df):
    S = {}
    for col, name in [('d2', 'D2'), ('d2b', 'D2b'), ('d5', 'D5 naive'), ('d5p', 'D5 power-aware'), ('d5s', 'D5s'),
                      ('dc_flag_default', 'Deepchecks (default condition)'),
                      ('dc_flag_1pct', 'Deepchecks (1% threshold)'), ('msc_flag', 'mlscorecheck'), ('msc_ak_flag', 'mlscorecheck (accuracy, kappa)')]:
        if col not in df:
            continue
        g = df.dropna(subset=[col])
        for proto in ('leaky', 'correct'):
            h = g[g.protocol == proto]
            for sm, hh in h.groupby('sampler'):
                S.setdefault(name, {}).setdefault(proto, {})[sm] = wilson(int(hh[col].astype(bool).sum()), len(hh))
    T = {}
    for col in ('d2_seconds', 'd2b_seconds', 'dc_seconds', 'd5p_seconds', 'msc_seconds'):
        if col in df:
            T[col] = dict(median_ms=float(df[col].median() * 1000), max_ms=float(df[col].max() * 1000))
    return dict(detection=S, runtime=T)


def summarise_code(df):
    S = {}
    leak = df[df.label == 'leak']
    for col, name in [('d3s', 'D3s'), ('ext_flag', 'leakage-analysis')]:
        if col not in df:
            continue
        flag = (df[col] == 'critical') if col == 'd3s' else df[col].fillna(False).astype(bool)
        flag_any = (df[col] != 'ok') if col == 'd3s' else flag
        S[name] = dict(
            covered=wilson(int(flag[(df.label == 'leak') & ~df.blind].sum()), int(((df.label == 'leak') & ~df.blind).sum())),
            blind=wilson(int(flag[(df.label == 'leak') & df.blind].sum()), int(((df.label == 'leak') & df.blind).sum())),
            all_leaks=wilson(int(flag[df.label == 'leak'].sum()), int((df.label == 'leak').sum())),
            mild=wilson(int(flag_any[df.label == 'mild'].sum()), int((df.label == 'mild').sum())),
            false_alarm=wilson(int(flag_any[df.label == 'clean'].sum()), int((df.label == 'clean').sum())))
        if col == 'd3s':
            S[name]['median_ms'] = float(df.d3s_seconds.median() * 1000)
        elif 'ext_seconds' in df:
            S[name]['median_ms'] = float(df.ext_seconds.median() * 1000)
    return S

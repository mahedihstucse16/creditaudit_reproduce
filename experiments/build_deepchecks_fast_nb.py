"""Writes notebooks/deepchecks_only.ipynb: the Deepchecks part of the tool comparison alone.

Same partitions as toolcmp.run_rows_and_tables (same datasets, resamplers, seeds), but
no model fitting and no mlscorecheck, so it runs in minutes on a free Colab machine.
"""
import json

MODULES = ['credaudit.py', 'cr_common.py', 's2_data.py', 'toolcmp.py']
OUT = '../notebooks/deepchecks_only.ipynb'


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': [l + '\n' for l in s.strip('\n').split('\n')]}


def code(s):
    L = s.strip('\n').split('\n')
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [l + '\n' for l in L[:-1]] + [L[-1]]}


cells = [md("""
# Deepchecks only: row-overlap comparison

Runs Deepchecks `TrainTestSamplesMix` and the article's copy test (D2) and interpolation
test (D2b) on the same leaky and leak-free partitions as the article: four datasets, five
resamplers, 20 replicates each. No models are trained, so it takes minutes, not hours.

**Steps:** *Runtime → Run all*. Cell 1 restarts the session once; when it reconnects, click
cell 1 again, then choose *Runtime → Run cell and below*. Cell 3 asks for the CSV files.
The last cell downloads `deepchecks_results.zip`. Send that file back.
"""),
code("""
# Cell 1: install Deepchecks, restart once
import os, sys, subprocess
if not os.path.exists('.dc_installed'):
    open('.dc_installed', 'w').write('')
    subprocess.run(f'{sys.executable} -m pip install -q deepchecks imbalanced-learn', shell=True)
    print('Installed. The session will restart now: when it reconnects, run this cell again.', flush=True)
    os.kill(os.getpid(), 9)
import deepchecks, imblearn
print('deepchecks', deepchecks.__version__, '| imbalanced-learn', imblearn.__version__)
"""),
]
src = "# Cell 2: the article's code, verbatim\nMODULES = {}\n"
for m in MODULES:
    t = open(m).read(); assert "'''" not in t
    src += f"MODULES[{m!r}] = r'''{t}'''\n"
src += "for k, v in MODULES.items():\n    open(k, 'w').write(v)\nprint('wrote', list(MODULES))"
cells.append(code(src))
cells.append(code("""
# Cell 3: upload loan_sanction_train.csv, credit.csv, loan_data.csv (WDBC is built in)
import os
os.makedirs('data', exist_ok=True)
os.environ['S2_DATA_DIR'] = os.environ['CREDIT_DATA_DIR'] = os.path.abspath('data')
if 'google.colab' in sys.modules:
    from google.colab import files
    for name, blob in files.upload().items():
        open(os.path.join('data', name), 'wb').write(blob)
print(sorted(os.listdir('data')))
"""))
cells.append(code("""
# Cell 4: the comparison (prints one line per dataset and resampler, 20 lines in all)
import logging, warnings, time, json
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); logging.disable(logging.WARNING)
# Deepchecks 0.19.1 still uses NumPy 1 aliases (np.Inf etc.) that NumPy 2.0 removed;
# restore them as the same objects under their old names, recorded in meta.json.
SHIMMED = []
for _old, _new in [('Inf', np.inf), ('NaN', np.nan), ('NINF', -np.inf), ('PINF', np.inf), ('infty', np.inf),
                   ('float_', np.float64), ('complex_', np.complex128), ('bool8', np.bool_),
                   ('object0', np.object_), ('int0', np.intp), ('unicode_', np.str_), ('string_', np.bytes_)]:
    try:
        getattr(np, _old)
    except AttributeError:
        setattr(np, _old, _new); SHIMMED.append(_old)
print('numpy', np.__version__, '| aliases restored for Deepchecks:', SHIMMED, flush=True)
import s2_data as D, credaudit as CA, toolcmp as T
KEYS = [k for k in ['DHL-614', 'GC-1000', 'LAR-24K', 'WDBC-569'] if k in D.available()]
REPS = 20
print('datasets:', KEYS, flush=True)
out, t0 = [], time.time()
for key in KEYS:
    X, y = D.load(key); X = X.values
    for sampler in T.SAMPLERS:
        for seed in range(REPS):
            leaky, correct = T.partitions(X, y, sampler, seed)
            for proto, (a, ya, b, yb) in (('leaky', leaky), ('correct', correct)):
                rec = dict(dataset=key, sampler=sampler, protocol=proto, seed=seed, n_test=len(yb))
                s = time.perf_counter(); f2 = CA.partition_overlap(a, b); rec['d2_seconds'] = time.perf_counter() - s
                s = time.perf_counter(); f2b = CA.interpolation_overlap(a, ya, b, yb); rec['d2b_seconds'] = time.perf_counter() - s
                rec.update(d2=f2.severity == 'critical', d2b=f2b.severity == 'critical', d2_frac=f2.detail['fraction'])
                try:
                    rec.update(T.deepchecks_mix(a, ya, b, yb))
                except Exception as e:
                    rec['dc_error'] = f'{type(e).__name__}: {e}'
                out.append(rec)
        if not out[-1].get('dc_error') is None and 'dc_ratio' not in out[-1]:
            print('Deepchecks failed:', out[-1]['dc_error'][:300], flush=True)
        print(f'{key:9s} {sampler:12s} done   ({time.time() - t0:.0f} s so far)', flush=True)
rows = pd.DataFrame(out); rows.to_csv('deepchecks_rows.csv', index=False)
"""))
cells.append(code("""
# Cell 5: summary and download
import zipfile, platform
cols = [c for c in ['d2', 'd2b', 'dc_flag_default', 'dc_flag_1pct'] if c in rows]
print(rows.groupby(['protocol', 'dataset'])[cols].sum()); print(rows.groupby('protocol')[cols].sum())
if 'dc_error' in rows: print('errors:', rows['dc_error'].dropna().unique()[:3])
meta = dict(deepchecks=deepchecks.__version__, numpy=np.__version__, numpy_aliases_restored=SHIMMED, python=platform.python_version(), reps=REPS, datasets=KEYS,
            sklearn=__import__('sklearn').__version__, imblearn=imblearn.__version__)
json.dump(meta, open('meta.json', 'w'), indent=1)
with zipfile.ZipFile('deepchecks_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('deepchecks_rows.csv'); z.write('meta.json')
if 'google.colab' in sys.modules:
    from google.colab import files; files.download('deepchecks_results.zip')
"""))
for c in cells:
    if c['cell_type'] == 'code':
        compile(''.join(c['source']), 'cell', 'exec')
json.dump({'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'}},
           'nbformat': 4, 'nbformat_minor': 5}, open(OUT, 'w'), indent=1)
print('wrote', OUT)

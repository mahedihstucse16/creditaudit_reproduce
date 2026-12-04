"""Writes notebooks/reproduce_mlwa.ipynb: verify Section 4 of the MLWA article in Colab.

The notebook downloads the archived code from Zenodo, pins the environment, reruns the
evaluation experiments and compares every headline number with the archived results.
"""
import json, sys

OUT = sys.argv[1]
VERIFY = open('/home/claude/mlwa_fix/verify_mlwa.py').read()


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').split('\n')}


def code(s):
    L = s.strip('\n').split('\n')
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [l + '\n' for l in L[:-1]] + [L[-1]]}


cells = [md("""
# Verify the evaluation of *Auditing machine-learning evaluation pipelines* (MLWA)

This notebook reruns the evaluation of the article (Section 4, and the shared-seed analysis
in Section 6.1) from the code archived on Zenodo, **doi:10.5281/zenodo.24843099**, and
compares every headline number with the archived results, which are the numbers the article
prints.

**What to do:** *Runtime → Run all*. The first cell installs the pinned package versions and
restarts the session once; when it reconnects, choose *Run all* again. The data cell asks you
to upload two CSV files (or your `kaggle.json`). The last cell prints the comparison table
and downloads it.

| mode | replicates | runtime on a free Colab CPU | verdict |
|---|---|---|---|
| `quick` | 5 per condition | about 10–20 min | every replicate identical to its archived twin; summary rates *consistent* |
| `full` | as in the article | about 2–3 h | *match*: identical counts under the pinned environment |

**Scope.** Everything in Section 4 is regenerated here. The credit-scoring case study of
Section 5 and the supplement were produced by a separate analysis pipeline; its outputs are
archived in `results/results_v2`, and it is verified separately.
""")]

cells.append(code(r'''
# ---- 1. Code from Zenodo, pinned environment (restarts the session once) ----------
import os, sys, json, glob, shutil, subprocess, zipfile, urllib.request
RECORD = '24843099'
MARK = '.mlwa_env_ready'

if not os.path.isdir('credaudit'):
    try:
        meta = json.load(urllib.request.urlopen(f'https://zenodo.org/api/records/{RECORD}', timeout=60))
        f = [x for x in meta['files'] if x['key'].endswith('.zip')][0]
        print('Downloading', f['key'], 'from Zenodo record', RECORD, '...')
        urllib.request.urlretrieve(f['links']['self'], 'archive.zip')
    except Exception as e:
        print('Zenodo download failed:', e)
        from google.colab import files
        print('Upload credaudit_repository.zip instead.')
        up = files.upload(); open('archive.zip', 'wb').write(list(up.values())[0])
    zipfile.ZipFile('archive.zip').extractall('.')

# Compatibility fix for archive version 1.1.0: there experiments/credaudit.py only forwards to
# the package and shadows it; replace it with the flat module, as version 1.1.1 does.
shim = 'credaudit/experiments/credaudit.py'
if 'from credaudit.core import *' in open(shim).read():
    shutil.copy('credaudit/src/credaudit/core.py', shim); print('applied the v1.1.0 import fix')
t = 'credaudit/tests/test_d2b.py'
s = open(t).read()
if "'/home/claude'" in s:
    open(t, 'w').write(s.replace("sys.path.insert(0, '/home/claude')",
        "import os\nsys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments'))"))

if not os.path.exists(MARK):
    print('Installing the pinned versions (requirements.txt) ...')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'credaudit/requirements.txt'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', './credaudit'], check=True)
    open(MARK, 'w').write('')
    print('Restarting the session so the new versions load. When it reconnects, choose Run all again.')
    os.kill(os.getpid(), 9)

import numpy, pandas, scipy, sklearn
print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__, '| scikit-learn', sklearn.__version__)
'''))

cells.append(code(r'''
# ---- 2. Unit tests ------------------------------------------------------------------
for t in ('tests/test_checks.py', 'tests/test_d2b.py'):
    p = subprocess.run([sys.executable, t], cwd='credaudit', capture_output=True, text=True)
    print(t, '->', (p.stdout.strip().splitlines() or ['(no output)'])[-1] if p.returncode == 0 else 'FAILED\n' + p.stderr[-1500:])
'''))

cells.append(md("""
### Data
`credit.csv` (GC-1000) is in the archive. Two Kaggle files are not redistributed, because their
pages state no licence: upload `loan_sanction_train.csv` (DHL-614; the same table under its
earlier name `train_u6lujuX_CVtuZ9i.csv` is accepted too) and `loan_data.csv` (LAR-24K), or your
`kaggle.json` to download the latter. Breast Cancer Wisconsin ships with
scikit-learn. Every file is checked against the SHA-256 checksum the article's run used.
"""))

cells.append(code(r'''
# ---- 3. Data ------------------------------------------------------------------------
import hashlib
DATA = os.path.abspath('data'); os.makedirs(DATA, exist_ok=True)
shutil.copy('credaudit/data/credit.csv', DATA)
SHA = {'credit.csv': '48fe001d50902a16dbd474b255e43bf8857b9c340cf071bc9c78a6305605691a',
       'loan_sanction_train.csv': 'd3bb9a21e11492e9e036c9744ced577d495ea88d3ba89d7401d137f9936d0e3f',
       'loan_data.csv': 'f818e574f6a7e4ce3101a5c1ba8ebf404d768d681169e9985b5e45a7565ea97c'}
# DHL-614 circulates under two file names with identical content; the copies differ only in a
# final newline, so each has its own checksum. The experiment scripts read the earlier name.
OLD_DHL, OLD_DHL_SHA = 'train_u6lujuX_CVtuZ9i.csv', '8c2cc67a13279ec746b15f76f14e8503154274ef7f221d2437033b4407c80ca8'
KAGGLE = {'loan_data.csv': 'abhishekmishra08/loan-approval-datasets'}
def _have(f):
    return os.path.exists(os.path.join(DATA, f)) or (f == 'loan_sanction_train.csv' and os.path.exists(os.path.join(DATA, OLD_DHL)))
missing = [f for f in SHA if not _have(f)]
if missing and 'google.colab' in sys.modules:
    from google.colab import files
    print('Upload', ', '.join(missing), '(or kaggle.json).')
    for name, blob in files.upload().items():
        if name.endswith('.json'):
            os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
            p = os.path.expanduser('~/.kaggle/kaggle.json'); open(p, 'wb').write(blob); os.chmod(p, 0o600)
        else:
            open(os.path.join(DATA, name), 'wb').write(blob)
    if os.path.exists(os.path.expanduser('~/.kaggle/kaggle.json')):
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle'])
        for fn, slug in KAGGLE.items():
            if not os.path.exists(os.path.join(DATA, fn)):
                subprocess.run(['kaggle', 'datasets', 'download', '-d', slug, '-p', 'kg', '--unzip', '-q'])
                hits = glob.glob(f'kg/**/{fn}', recursive=True)
                if hits: shutil.copy(hits[0], DATA)
ok = True
for f, h in SHA.items():
    p = os.path.join(DATA, f)
    if f == 'loan_sanction_train.csv':
        if os.path.exists(p) and not os.path.exists(os.path.join(DATA, OLD_DHL)):
            shutil.copy(p, os.path.join(DATA, OLD_DHL))      # the name the scripts read
        elif not os.path.exists(p):
            p, h, f = os.path.join(DATA, OLD_DHL), OLD_DHL_SHA, OLD_DHL
    got = hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None
    status = 'missing' if got is None else ('ok' if got == h else 'CHECKSUM MISMATCH')
    ok &= status == 'ok'
    print(f'{f:28s} {status}')
assert ok, 'All three files must be present and match the article\'s checksums before the run.'
'''))

cells.append(md("""
### Run
Set `MODE` to `'quick'` or `'full'`. Each experiment writes its results to `rerun/results_s2`
and prints its own summary; a log is kept in `rerun/run_log.txt`.
"""))

cells.append(code(r'''
# ---- 4. Rerun the evaluation ----------------------------------------------------------
import time
MODE = 'quick'                      # 'quick' or 'full'
FULL = MODE == 'full'
R = os.path.abspath('rerun'); os.makedirs(os.path.join(R, 'results_s2'), exist_ok=True)
for f in glob.glob('credaudit/experiments/*.py'):
    shutil.copy(f, R)
reps = (lambda n: str(n)) if FULL else (lambda n: '5')
PLAN = [
    ('D3s on the labelled corpus (4.5)', 's2_d3s_bench.py', {}, True),
    ('D5 on simulated tables (4.3)', 's2_d5sim.py', {}, True),
    ('D5 on fresh seeds and shapes, q shifts (4.3)', 's2_d5robust.py', {}, FULL),
    ('Injected leaks, four datasets (4.2)', 's2_eval.py', {'S2_REPS': reps(50)}, True),
    ('D1, original criterion (4.4)', 's2_failure.py F1', {'S2_REPS': reps(50), 'S2_D1_ORIGINAL': '1'}, True),
    ('Failure modes F1-F4 (4.4, 4.7)', 's2_failure.py', {'S2_REPS': reps(50)}, True),
    ('Failure modes, post-processing', 's2_failure_post.py', {}, True),
    ('Other resampling patterns (4.6)', 's2_patterns.py', {'S2_REPS': reps(30)}, True),
    ('Natural duplicates (4.6)', 's2_dupfa.py', {'S2_REPS': reps(50)}, True),
    ('D2b tolerance and scale (4.8)', 's2_tau_scale.py', {'S2_REPS': reps(20)}, True),
    ('Shared versus independent seeds (6.1)', 's2_seedcheck.py', {'S2_REPS': reps(30)}, True),
]
env = dict(os.environ, S2_DATA_DIR=DATA, CREDIT_DATA_DIR=DATA, PYTHONUNBUFFERED='1')
log = open(os.path.join(R, 'run_log.txt'), 'a')
t_all = time.time()
for label, cmd, extra, run_it in PLAN:
    if not run_it:
        print(f'-- skipped in quick mode: {label}'); continue
    t0 = time.time(); print(f'>> {label} ...', flush=True)
    p = subprocess.run([sys.executable] + cmd.split(), cwd=R, env=dict(env, **extra), capture_output=True, text=True)
    log.write(f'\n$ {cmd} {extra}\n{p.stdout}\n{p.stderr[-4000:]}\n'); log.flush()
    print(f'   {"done" if p.returncode == 0 else "FAILED (see run_log.txt)"} in {time.time() - t0:.0f} s', flush=True)
print(f'All experiments finished in {(time.time() - t_all) / 60:.0f} min')
'''))

cells.append(md("""
### Does it reproduce the article?
Each row computes one number printed in the article, from the archived results and from this
run, with the same code.
"""))

cells.append(code("# ---- 5. Compare with the article ---------------------------------------------------------\n"
                  "VERIFY_SRC = r'''" + VERIFY + "'''\n" + r'''
open('verify_mlwa.py', 'w').write(VERIFY_SRC)
import importlib, pandas as pd
import verify_mlwa as V; importlib.reload(V)
pd.set_option('display.width', 220, 'display.max_colwidth', 70)
tab = V.compare('credaudit/results/results_s2', os.path.join(R, 'results_s2'), mode=MODE)
tab = tab[~tab.Section.str.startswith('5')]
display(tab.style.hide(axis='index')) if 'google.colab' in sys.modules else print(tab.to_string(index=False))
run_ = tab[tab.Verdict != 'not run']; bad = tab[tab.Verdict == 'DIFFERS']
print(f"\n{run_.Verdict.isin(['match', 'consistent', 'close']).sum()} of {len(run_)} claims checked reproduced"
      + (f"; {len(bad)} differ" if len(bad) else '') + (f"; {len(tab) - len(run_)} not run in quick mode" if len(tab) > len(run_) else '')
      + f" (mode: {MODE}, scikit-learn {sklearn.__version__}).")
rep = V.replicate_check('credaudit/results/results_s2', os.path.join(R, 'results_s2'))
print('\nReplicate by replicate: every replicate this run computed, against its archived twin (same seed):')
print(rep.to_string(index=False))
tab.to_csv('verification_table.csv', index=False); rep.to_csv('replicate_check.csv', index=False)
if 'google.colab' in sys.modules:
    from google.colab import files; files.download('verification_table.csv'); files.download('replicate_check.csv')
'''))

cells.append(md("""
**Reading the verdicts.** *match*: identical counts. *close*: within one replicate, which can
happen when the installed library versions differ from the pinned ones. *consistent* (quick
mode): the article's value lies inside the 99% Wilson interval of the shorter rerun. The
replicate table is the stricter test: a quick run repeats the article's first replicates with the
same seeds, so each value it computes must equal its archived twin; *identical* means it does.
*not run*: the experiment was skipped in quick mode. Checks that involve no model fitting (D2,
D2b, D3s, the D5 simulations) are exact on any machine; checks that read accuracies of fitted
models can move slightly across scikit-learn releases, which is why the versions are pinned.
"""))

cells.append(md("""
### Figures 2-5
The figures are drawn by plotting code (`manuscript/figures.py`, matplotlib) from the result
files; none is an edited or generated image. The cell below draws them twice: from the archived
results, which gives the article's figures exactly, and from the results of this run. In quick
mode the second set rests on fewer replicates, so its curves can differ slightly; in full mode
the two sets are identical.
"""))
cells.append(code(r'''
# ---- 6. Redraw Figures 2-5 ------------------------------------------------------------
from IPython.display import Image as _Img, display as _show
def draw(results_dir, tag):
    out = os.path.abspath(f'figures_{tag}'); os.makedirs(out, exist_ok=True)
    env_f = dict(os.environ, S2_RESULTS=os.path.abspath(results_dir), CREDIT_DATA_DIR=DATA,
                 PYTHONPATH=os.path.abspath('credaudit/experiments'))
    p = subprocess.run([sys.executable, 'credaudit/manuscript/figures.py', '2', '3', '4', '5'], env=env_f,
                       capture_output=True, text=True)
    if p.returncode:
        print(p.stderr[-1500:]); return
    for n in (2, 3, 4, 5):
        for ext in ('.pdf', '_preview.png'):
            f = f'credaudit/manuscript/figures/Figure_{n}{ext}'
            if os.path.exists(f): shutil.copy(f, out)
    print(f'Figures 2-5 from {tag} results -> {out}')
draw('credaudit/results/results_s2', 'archived')
draw(os.path.join(R, 'results_s2'), 'this_run')
for n in (2, 3, 4, 5):
    print(f'Figure {n} (from this run)'); _show(_Img(f'figures_this_run/Figure_{n}_preview.png', width=900))
'''))

for i, c in enumerate(cells):
    if c['cell_type'] == 'code':
        compile(''.join(c['source']), f'<cell {i}>', 'exec')
nb = dict(cells=cells, nbformat=4, nbformat_minor=5,
          metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                        language_info=dict(name='python'), colab=dict(provenance=[])))
json.dump(nb, open(OUT, 'w'), indent=1)
print('wrote', OUT, sum(c['cell_type'] == 'code' for c in cells), 'code cells')

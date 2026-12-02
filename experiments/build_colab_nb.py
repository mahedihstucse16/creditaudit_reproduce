"""Writes the Colab notebook for the head-to-head tool comparison (Step 2d).

This workspace has no package index, so Deepchecks, mlscorecheck and the static
notebook analyser cannot run here. The notebook runs them in Colab, where they
can be installed, against exactly the inputs our own checks were scored on,
and returns one zip of results. Everything that is ours is embedded verbatim;
every code cell is compiled here before the notebook is written.
"""
import base64, io, json, os, zipfile

MODULES = ['credaudit.py', 'cr_common.py', 's2_data.py', 'toolcmp.py', 's2_eval.py', 's2_failure.py', 's2_failure_post.py', 'wild.py', 's2_patterns.py', 's2_dupfa.py', 's2_imblearn.py']
OUT = '/mnt/user-data/outputs/MLWA_Colab_remaining_experiments.ipynb'


def md(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src.strip('\n').split('\n')}


def code(src):
    lines = src.strip('\n').split('\n')
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [l + '\n' for l in lines[:-1]] + [lines[-1]]}


def corpus_b64():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        d = 'results_s2/d3s_corpus'
        for f in sorted(os.listdir(d)):
            z.write(os.path.join(d, f), f)
    return base64.b64encode(buf.getvalue()).decode()


cells = []
cells.append(md("""
# Remaining experiments for *Auditing machine-learning evaluation pipelines*

This one notebook runs the three experiments that need internet access, and returns **one zip**:

| part | what it does | paper |
|---|---|---|
| 4–5 | our checks against Deepchecks, mlscorecheck and the leakage-analysis static analyser, on identical inputs | Section 4.6 |
| 6 | injected-leak evaluation and failure modes on up to eight datasets (adds heart failure, stroke, online shoppers, telco churn); further resampling patterns; imbalanced-learn resamplers incl. SMOTE-NC; false alarms on Adult, Bank Marketing and Voting data | Sections 4.2–4.7 |
| 7 | scan of about 200 public credit-scoring notebooks from GitHub and Kaggle with the static check D3s | new subsection |

**What you need to do (about 5 minutes of your time; the rest runs by itself):**

1. *Runtime → Run all.* The first cell installs packages and restarts the session once. When it
   reconnects, choose *Runtime → Run all* again.
2. Part 3 asks for two things, all at the start so the rest runs unattended:
   - **Upload** `credit.csv`, `train_u6lujuX_CVtuZ9i.csv` and `loan_data.csv` (the three credit files you already have),
     and your **`kaggle.json`** (Kaggle → Settings → *Create New Token*). With `kaggle.json`, stroke, telco and any
     missing credit file are downloaded for you; the two UCI datasets need nothing.
   - **Paste a GitHub token** (github.com → Settings → Developer settings → *Personal access tokens* → fine-grained,
     public repositories read-only). Press Enter with nothing to skip GitHub and use Kaggle only.
3. Keep the browser tab open. At the end `mlwa_colab_results.zip` downloads. **Send that file back.**

Expected runtime on a free CPU runtime: 4–6 hours, most of it Part 6. Lower `REPS` in Part 6 to shorten it
(the paper's numbers use 50).
"""))

cells.append(md("""
---
## Part 1 — Install the three tools

Deepchecks and mlscorecheck come from PyPI. The static analyser is cloned from GitHub and
needs two external programs (a Datalog engine and a type checker); the cell reads the
repository's README, tries the documented install routes, and logs every step to
`setup_log.txt`. A tool that cannot be installed is reported as *not run*, with the reason,
and the comparison continues without it.
"""))

cells.append(code(r'''
import os, subprocess, sys, json, shutil, glob, time

MARKER = '.tools_installed'
LOG = open('setup_log.txt', 'a')

def sh(cmd, timeout=1800):
    """Run a shell command, log it, return (returncode, output)."""
    LOG.write(f'\n$ {cmd}\n'); LOG.flush()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    LOG.write(p.stdout[-4000:] + p.stderr[-4000:]); LOG.flush()
    return p.returncode, p.stdout + p.stderr

if not os.path.exists(MARKER):
    open(MARKER, 'w').write('')
    print('Installing deepchecks and mlscorecheck ...', flush=True)
    sh(f'{sys.executable} -m pip install -q deepchecks mlscorecheck kaggle ucimlrepo imbalanced-learn')
    print('Restarting the kernel so the new packages load cleanly.')
    print('When Colab reconnects, RUN THIS CELL AGAIN.', flush=True)
    LOG.close()
    os.kill(os.getpid(), 9)

# ---- second run: the static analyser ------------------------------------------
REPO = '/content/leakage-analysis' if os.path.isdir('/content') else os.path.abspath('leakage-analysis')
if not os.path.isdir(REPO):
    sh(f'git clone --depth 1 https://github.com/malusamayo/leakage-analysis {REPO}')
readme = ''
for name in ('README.md', 'readme.md', 'README.rst', 'README'):
    if os.path.exists(os.path.join(REPO, name)):
        readme = open(os.path.join(REPO, name), errors='ignore').read()
        break
LOG.write('\n--- README ---\n' + readme[:6000] + '\n'); LOG.flush()
print(readme[:2500] if readme else 'No README found; the analyser will be marked as not run.')

if os.path.exists(os.path.join(REPO, 'requirements.txt')):
    sh(f'{sys.executable} -m pip install -q -r {REPO}/requirements.txt')

# Souffle (Datalog engine): try the distribution package, then the latest .deb release
if 'souffle' in readme.lower() and shutil.which('souffle') is None:
    sh('apt-get -qq update && apt-get -qq install -y souffle')
    if shutil.which('souffle') is None:
        rc, out = sh('curl -s https://api.github.com/repos/souffle-lang/souffle/releases/latest')
        try:
            assets = json.loads(out[out.index('{'):]).get('assets', [])
            debs = [a['browser_download_url'] for a in assets
                    if a['name'].endswith('.deb') and 'ubuntu' in a['name'].lower()]
            if debs:
                sh(f'curl -sL -o /tmp/souffle.deb {debs[0]} && apt-get -qq install -y /tmp/souffle.deb')
        except Exception as e:
            LOG.write(f'souffle release lookup failed: {e}\n')
# Pyright (type inference used by the analyser)
if 'pyright' in readme.lower() and shutil.which('pyright') is None:
    sh(f'{sys.executable} -m pip install -q pyright')
    if shutil.which('pyright') is None and shutil.which('npm'):
        sh('npm install -g pyright')

STATUS = dict(souffle=shutil.which('souffle'), pyright=shutil.which('pyright'),
              repo=os.path.isdir(REPO))
for mod in ('deepchecks', 'mlscorecheck'):
    try:
        m = __import__(mod); STATUS[mod] = getattr(m, '__version__', 'installed')
    except Exception as e:
        STATUS[mod] = f'not installed: {type(e).__name__}: {e}'
print(json.dumps(STATUS, indent=1))
LOG.write('\nSTATUS ' + json.dumps(STATUS) + '\n'); LOG.flush()
'''))

body = []
for m in MODULES:
    body.append(f"MODULES[{m!r}] = r'''{open(m).read()}'''")
cells.append(md("""
---
## Part 2 — The article's code and benchmark corpus

Writes the four modules our checks live in, byte-identical to the article's, and unpacks the
labelled corpus of 168 scripts and notebooks.
"""))
cells.append(code("MODULES = {}\n\n" + '\n\n'.join(body) + f"""

for name, src in MODULES.items():
    open(name, 'w').write(src)
print('wrote', ', '.join(MODULES))

import base64, io, zipfile
CORPUS = '{corpus_b64()}'
os.makedirs('corpus', exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CORPUS))).extractall('corpus')
print(len(os.listdir('corpus')), 'corpus files unpacked')
"""))

cells.append(md("""
---
## Part 3 — Your inputs: data files, Kaggle key, GitHub token

Upload the three credit CSVs and `kaggle.json` together in the file dialog. Then paste the GitHub
token when asked (it is not stored in the notebook or the results).

| file | dataset | how it is obtained |
|---|---|---|
| `credit.csv` | GC-1000, UCI Statlog German Credit (numeric variant with header) | **upload** |
| `train_u6lujuX_CVtuZ9i.csv` | DHL-614 | upload, or Kaggle |
| `loan_data.csv` | LAR-24K (Mishra, 2022) | upload, or Kaggle |
| `heart_failure_clinical_records_dataset.csv` | UCI 519 | automatic |
| `online_shoppers_intention.csv` | UCI 468 | automatic |
| `healthcare-dataset-stroke-data.csv` | Kaggle, fedesoriano | Kaggle |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Kaggle, blastchar | Kaggle |
"""))
cells.append(code(r'''
import getpass, hashlib
os.makedirs('data', exist_ok=True)
os.environ['S2_DATA_DIR'] = os.path.abspath('data')
os.environ['CREDIT_DATA_DIR'] = os.path.abspath('data')
if 'google.colab' in sys.modules:
    from google.colab import files
    print('Choose the CSV files and kaggle.json (several at once is fine).')
    for name, blob in files.upload().items():
        if name.endswith('.json') and 'kaggle' in name:
            os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
            open(os.path.expanduser('~/.kaggle/kaggle.json'), 'wb').write(blob)
            os.chmod(os.path.expanduser('~/.kaggle/kaggle.json'), 0o600)
        else:
            open(os.path.join('data', name), 'wb').write(blob)
GH_TOKEN = getpass.getpass('GitHub token (Enter to skip): ').strip() or None
HAVE_KAGGLE = os.path.exists(os.path.expanduser('~/.kaggle/kaggle.json'))
print('Kaggle key:', 'yes' if HAVE_KAGGLE else 'no', '| GitHub token:', 'yes' if GH_TOKEN else 'no')

KAGGLE_FILES = {   # file -> Kaggle dataset
    'healthcare-dataset-stroke-data.csv': 'fedesoriano/stroke-prediction-dataset',
    'WA_Fn-UseC_-Telco-Customer-Churn.csv': 'blastchar/telco-customer-churn',
    'loan_data.csv': 'abhishekmishra08/loan-approval-datasets',
    'train_u6lujuX_CVtuZ9i.csv': 'altruistdelhite04/loan-prediction-problem-dataset',
}
if HAVE_KAGGLE:
    for fname, slug in KAGGLE_FILES.items():
        if os.path.exists(os.path.join('data', fname)):
            continue
        d = os.path.join('kg_data', slug.replace('/', '__'))
        rc, out = sh(f'kaggle datasets download -d {slug} -p {d} --unzip -q')
        hits = glob.glob(os.path.join(d, '**', fname), recursive=True)
        if hits:
            shutil.copy(hits[0], os.path.join('data', fname)); print('downloaded', fname)
        else:
            print(f'could not get {fname} from Kaggle ({slug}); see setup_log.txt')

def fetch_uci(uci_id, fname):
    if os.path.exists(os.path.join('data', fname)):
        return
    try:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=uci_id)
        df = d.data.features.copy()
        for c in d.data.targets.columns:
            df[c] = d.data.targets[c]
        df.to_csv(os.path.join('data', fname), index=False)
        print(f'fetched UCI {uci_id} -> {fname} {df.shape}')
    except Exception as e:
        print(f'could not fetch UCI {uci_id}: {e}')

fetch_uci(519, 'heart_failure_clinical_records_dataset.csv')
fetch_uci(468, 'online_shoppers_intention.csv')
fetch_uci(2, 'adult.csv')                 # duplicate-prone data for the D2/D2b false-alarm test
fetch_uci(222, 'bank_marketing.csv')
fetch_uci(105, 'votes.csv')

# the three credit files must be the exact files the paper used
SHA = {'credit.csv': '48fe001d50902a16dbd474b255e43bf8857b9c340cf071bc9c78a6305605691a',
       'train_u6lujuX_CVtuZ9i.csv': '8c2cc67a13279ec746b15f76f14e8503154274ef7f221d2437033b4407c80ca8',
       'loan_data.csv': 'f818e574f6a7e4ce3101a5c1ba8ebf404d768d681169e9985b5e45a7565ea97c'}
CHECKSUMS = {}
for f, h in SHA.items():
    p = os.path.join('data', f)
    got = hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None
    CHECKSUMS[f] = 'missing' if got is None else ('ok' if got == h else 'MISMATCH')
    print(f'{f:30s} {CHECKSUMS[f]}')
    if CHECKSUMS[f] == 'MISMATCH':
        os.rename(p, p + '.mismatch')      # never run on a different file
        print('   -> set aside; upload the original file and re-run this cell')

import importlib, s2_data
importlib.reload(s2_data)
KEYS = s2_data.available()
print('datasets available:', KEYS)
'''))

cells.append(md("""
---
## Part 4 — Row-level leaks and results tables

For every dataset, resampler and replicate, a **leaky** partition (resample everything,
then split) and a **leak-free** one (split, then resample the training part only). On each:
D2, D2b and Deepchecks on the rows; six models fitted, their two-decimal scores tabulated,
and D5 and mlscorecheck run on that table, both told the class ratio a paper would report.
"""))
cells.append(code(r'''
import toolcmp, importlib
importlib.reload(toolcmp)
REPS_TC = 20                  # replicates per dataset x resampler; 20 gives intervals of about +-10 points
t0 = time.time()
rows, META = toolcmp.run_rows_and_tables(KEYS, REPS_TC)
rows.to_csv('rows.csv', index=False)
print(f'{len(rows)} partitions in {time.time() - t0:.0f}s; versions: {META}')
'''))

cells.append(md("""
---
## Part 5 — Code: D3s against the static analyser

The analyser's command line is found by trying the forms its README suggests on one file
known to leak; the first that runs and reports leakage is used for the whole corpus. If none
works, only D3s is scored and the analyser is reported as not run.
"""))
cells.append(code(r'''
probe = os.path.abspath('corpus/imb_full_split__0.py')
CANDIDATES = [
    [sys.executable, '-m', 'src.main', '{file}'],
    [sys.executable, 'main.py', '{file}'],
    [sys.executable, 'src/main.py', '{file}'],
    [sys.executable, '-m', 'leakage_analysis', '{file}'],
]
CMD = None
if STATUS.get('repo'):
    for cand in CANDIDATES:
        cmd = [c.replace('{file}', probe) for c in cand]
        try:
            p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
        except Exception as e:
            LOG.write(f'probe {cand}: {e}\n'); continue
        out = (p.stdout + p.stderr).lower()
        for ext in ('.html', '.json', '.txt'):
            for f in glob.glob(probe.rsplit('.', 1)[0] + '*' + ext):
                out += open(f, errors='ignore').read().lower()
        LOG.write(f'probe {cand} rc={p.returncode}\n{out[-2000:]}\n'); LOG.flush()
        if p.returncode == 0 and 'leak' in out:
            CMD = cand; break
print('analyser command:', CMD)

cwd = os.getcwd()
if CMD:
    os.chdir(REPO)
code_res = toolcmp.run_code(os.path.join(cwd, 'corpus'), analyser_cmd=CMD)
os.chdir(cwd)
code_res.to_csv('code.csv', index=False)
print(code_res.groupby('label')[['d3s']].value_counts())
'''))

cells.append(md("""
---
## Part 6 — Detection and failure modes on all datasets

Re-runs the article's injected-leak evaluation (Section 4.2) and failure-mode experiments (Section 4.7)
on every dataset available above. `REPS = 50` reproduces the article's design.
"""))
cells.append(code(r'''
REPS = 50
env = dict(os.environ, S2_REPS=str(REPS), PYTHONUNBUFFERED='1')
def run(cmd, extra=None):
    t = time.time(); print('$', cmd, flush=True)
    p = subprocess.run(cmd, shell=True, env=dict(env, **(extra or {})), capture_output=True, text=True)
    open('results_log.txt', 'a').write(f'\n$ {cmd}\n{p.stdout}\n{p.stderr[-5000:]}\n')
    print(p.stdout[-1500:], p.stderr[-800:] if p.returncode else '', f'[{time.time() - t:.0f}s]', flush=True)
os.makedirs('results_s2', exist_ok=True)
run(f'{sys.executable} s2_eval.py')
run(f'{sys.executable} s2_failure.py F1', {'S2_D1_ORIGINAL': '1'})
run(f'{sys.executable} s2_failure.py')
run(f'{sys.executable} s2_failure_post.py')
run(f'{sys.executable} s2_patterns.py', {'S2_REPS': '30'})      # partial, k-fold, transforms, SMOTE-NC, Borderline
run(f'{sys.executable} s2_dupfa.py')                             # false alarms on data with natural duplicates
run(f'{sys.executable} s2_imblearn.py', {'S2_REPS': '30'})      # imbalanced-learn resamplers
import sklearn, numpy, pandas, scipy
json.dump(dict(sklearn=sklearn.__version__, numpy=numpy.__version__, pandas=pandas.__version__,
               scipy=scipy.__version__, python=sys.version.split()[0], datasets=KEYS, checksums=CHECKSUMS),
          open('results_s2/env_new.json', 'w'), indent=1)
print(open('results_s2/env_new.json').read())
'''))

cells.append(md("""
---
## Part 7 — Public credit-scoring notebooks

Searches GitHub (with your token) and Kaggle (with your key) for Python notebooks and scripts on credit
scoring, credit risk and loan default, removes duplicates, files without a train/test split or
cross-validation, and fraud-detection work, draws a seeded random sample of 200 and runs D3s on each.
`wild/wild_review.csv` lists every flagged file, plus 30 unflagged files that resample, with the code around
each finding, for one author to mark `leak` / `no leak` in the `verdict` column.
"""))
cells.append(code(r'''
import wild
importlib.reload(wild)
if GH_TOKEN or HAVE_KAGGLE:
    t0 = time.time()
    SAMPLE, WSUM = wild.collect(gh_token=GH_TOKEN, use_kaggle=HAVE_KAGGLE, target=200)
    print(f'done in {time.time() - t0:.0f}s')
else:
    print('No GitHub token and no Kaggle key: Part 7 skipped.')
'''))

cells.append(md("""
---
## Part 8 — Summary and download

The zip that downloads is the only thing to send back.
"""))
cells.append(code(r'''
summary = dict(rows=toolcmp.summarise_rows(rows), code=toolcmp.summarise_code(code_res),
               versions=META, status=STATUS, analyser_command=CMD, reps=REPS_TC, datasets=KEYS,
               python=sys.version)
os.makedirs('toolcmp', exist_ok=True)
json.dump(summary, open('toolcmp/summary.json', 'w'), indent=1, default=str)
for f in ('rows.csv', 'code.csv'):
    if os.path.exists(f):
        shutil.copy(f, 'toolcmp/' + f)
LOG.close()
with zipfile.ZipFile('mlwa_colab_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for pat in ('toolcmp/*', 'results_s2/*.csv', 'results_s2/*.json', 'wild/*.csv', 'wild/*.json',
                'wild/files/*', 'setup_log.txt', 'results_log.txt'):
        for f in glob.glob(pat):
            z.write(f)
print(len(zipfile.ZipFile('mlwa_colab_results.zip').namelist()), 'files in mlwa_colab_results.zip')
if 'google.colab' in sys.modules:
    from google.colab import files
    files.download('mlwa_colab_results.zip')
'''))

for i, c in enumerate(cells):
    if c['cell_type'] == 'code':
        compile(''.join(c['source']), f'<cell {i}>', 'exec')
nb = dict(cells=cells, nbformat=4, nbformat_minor=5,
          metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                        language_info=dict(name='python'), colab=dict(provenance=[])))
json.dump(nb, open(OUT, 'w'), indent=1)
print(f'all {sum(c["cell_type"] == "code" for c in cells)} code cells compile; wrote {OUT} '
      f'({os.path.getsize(OUT) // 1024} KB)')

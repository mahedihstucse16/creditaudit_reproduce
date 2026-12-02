"""Writes the Colab notebook for the head-to-head tool comparison (Step 2d).

This workspace has no package index, so Deepchecks, mlscorecheck and the static
notebook analyser cannot run here. The notebook runs them in Colab, where they
can be installed, against exactly the inputs our own checks were scored on,
and returns one zip of results. Everything that is ours is embedded verbatim;
every code cell is compiled here before the notebook is written.
"""
import base64, io, json, os, zipfile

MODULES = ['credaudit.py', 'cr_common.py', 's2_data.py', 'toolcmp.py']
OUT = '../notebooks/tool_comparison.ipynb'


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
# Tool comparison for *Auditing machine-learning evaluation pipelines*

This notebook compares the article's checks with three published tools on **identical
inputs, on the same machine**:

| our check | compared with | inputs |
|---|---|---|
| D2 exact copies, D2b interpolation | Deepchecks `TrainTestSamplesMix` | leaky and leak-free train/test partitions |
| D5 kappa identity (power-aware) | mlscorecheck, one test set | tables of scores computed on those partitions |
| D3s static pipeline order | leakage-analysis (Yang et al., 2022) | the 168-file labelled script and notebook corpus |

**What you need to do:** run every cell in order (*Runtime → Run all*). The second cell
restarts the session once after installing; when it reconnects, run it again and then the
rest. Part 3 asks you to upload the dataset CSVs. The last cell downloads
`toolcmp_results.zip`. **Send that file back.** It holds every raw result, the exact tool
versions and the full setup log, so nothing has to be re-run if a tool failed to install.

Runtime: about 30–60 minutes on a free CPU runtime, most of it fitting the six models
whose scores make up each results table.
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
    sh(f'{sys.executable} -m pip install -q deepchecks mlscorecheck')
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
## Part 3 — Datasets

Upload whichever of these you have; at least the three credit files. Breast Cancer
Wisconsin ships with scikit-learn, and the two UCI datasets are fetched automatically if
not uploaded.

| file | dataset |
|---|---|
| `loan_sanction_train.csv` (or `train_u6lujuX_CVtuZ9i.csv`) | DHL-614, Kaggle rishikeshkonapure/home-loan-approval |
| `credit.csv` | GC-1000, UCI Statlog German Credit |
| `loan_data.csv` | LAR-24K |
| `heart_failure_clinical_records_dataset.csv` | UCI 519 (fetched if absent) |
| `online_shoppers_intention.csv` | UCI 468 (fetched if absent) |
| `healthcare-dataset-stroke-data.csv` | Kaggle, fedesoriano |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Kaggle, blastchar |
"""))
cells.append(code(r'''
os.makedirs('data', exist_ok=True)
os.environ['S2_DATA_DIR'] = os.path.abspath('data')
os.environ['CREDIT_DATA_DIR'] = os.path.abspath('data')
if 'google.colab' in sys.modules:
    from google.colab import files
    print('Choose the CSV files to upload (several at once is fine).')
    for name, blob in files.upload().items():
        open(os.path.join('data', name), 'wb').write(blob)

def fetch_uci(uci_id, fname):
    if os.path.exists(os.path.join('data', fname)):
        return
    try:
        sh(f'{sys.executable} -m pip install -q ucimlrepo')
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

import importlib, s2_data
importlib.reload(s2_data)
PAPER = ['DHL-614', 'GC-1000', 'LAR-24K', 'WDBC-569']   # the four datasets of Supplementary Table S10
KEYS = [k for k in s2_data.available() if k in PAPER]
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
REPS = 20                     # replicates per dataset x resampler; 20 gives intervals of about +-10 points
t0 = time.time()
rows, META = toolcmp.run_rows_and_tables(KEYS, REPS)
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
## Part 6 — Summary and download

Detection rates with Wilson 95% intervals, runtimes, and the tool versions. The zip that
downloads is the only thing to send back.
"""))
cells.append(code(r'''
summary = dict(rows=toolcmp.summarise_rows(rows), code=toolcmp.summarise_code(code_res),
               versions=META, status=STATUS, analyser_command=CMD, reps=REPS, datasets=KEYS,
               python=sys.version)
json.dump(summary, open('summary.json', 'w'), indent=1, default=str)
for tool, d in summary['rows']['detection'].items():
    lk = d.get('leaky', {}); ok = d.get('correct', {})
    print(f"{tool:32s} leaky " + ' '.join(f"{s}:{v['rate']:.2f}" for s, v in lk.items()))
    print(f"{'':32s} clean " + ' '.join(f"{s}:{v['rate']:.2f}" for s, v in ok.items()))
print(json.dumps(summary['code'], indent=1)[:1500])
LOG.close()
with zipfile.ZipFile('toolcmp_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ('rows.csv', 'code.csv', 'summary.json', 'setup_log.txt'):
        if os.path.exists(f):
            z.write(f)
if 'google.colab' in sys.modules:
    from google.colab import files
    files.download('toolcmp_results.zip')
print('wrote toolcmp_results.zip')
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

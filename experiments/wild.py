"""Prevalence of evaluation leakage in public credit-scoring notebooks (plan item 1).

Collects public Python notebooks and scripts about credit scoring and loan default from
GitHub code search and Kaggle, de-duplicates them by content, draws a seeded random
sample, and runs the static pipeline-order check D3s on every file. D2 needs a notebook to
run with its data, which is not feasible at this scale, so only D3s is applied; this is
stated wherever the results are used.

Fraud-detection notebooks are excluded, because fraud data belong to the authors'
companion study.

Outputs (in OUT):
  wild_candidates.csv  every file found, with source, URL and content hash
  wild_index.csv       the sample, with D3s's verdict and what the file contains
  wild_review.csv      the sheet to review by hand: every flagged file and a random set of
                       unflagged files that resample, with the code around each finding
  files/               the sampled files (kept for the authors; not to be redistributed)
"""
import hashlib, json, os, random, re, subprocess, sys, time
import urllib.request, urllib.parse
import pandas as pd

import credaudit as CA

OUT = 'wild'
SEED = 2026
DOMAIN = re.compile(r'credit[ _-]?(scor|risk|default|card default|approval)|loan[ _-]?(default|approval|status|predict)'
                    r'|german[ _-]?credit|give ?me ?some ?credit|lending ?club|home ?credit|default of credit', re.I)
EVAL = re.compile(r'train_test_split|cross_val_score|cross_validate|KFold|StratifiedKFold|GridSearchCV|RandomizedSearchCV')
FRAUD = re.compile(r'fraud', re.I)
RESAMPLE = re.compile(r'fit_resample|fit_sample|\bSMOTE|ADASYN|RandomOverSampler|RandomUnderSampler|NearMiss|'
                      r'BorderlineSMOTE|SMOTETomek|SMOTEENN|TomekLinks|sklearn\.utils\.resample|\bresample\(')

GH_QUERIES = [
    'train_test_split "credit scoring"', 'train_test_split "credit risk"', 'train_test_split "credit default"',
    'train_test_split "loan default"', 'train_test_split "loan approval"', 'train_test_split "german credit"',
    'train_test_split "give me some credit"', 'train_test_split "default of credit card"',
    'train_test_split "lending club"', 'train_test_split "loan status"',
]
KG_QUERIES = ['credit scoring', 'credit risk', 'loan default', 'loan approval', 'german credit',
              'give me some credit', 'credit card default', 'lending club', 'home credit default', 'loan prediction']


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _text(raw, name):
    """The Python source of a .py file, or of a notebook's code cells."""
    s = raw.decode('utf-8', errors='replace')
    if name.endswith('.ipynb'):
        try:
            nb = json.loads(s)
            cells = nb.get('cells') or sum((w.get('cells', []) for w in nb.get('worksheets', [])), [])
            return '\n'.join(''.join(c.get('source', '')) if isinstance(c.get('source'), list) else str(c.get('source', ''))
                             for c in cells if c.get('cell_type') == 'code')
        except Exception:
            return None
    return s


def in_scope(raw, name):
    t = _text(raw, name)
    if t is None:
        return False, 'unparseable'
    head = (name + '\n' + t)
    if FRAUD.search(head):
        return False, 'fraud'
    if not EVAL.search(t):
        return False, 'no evaluation split'
    if not DOMAIN.search(head) and not DOMAIN.search(raw.decode('utf-8', 'replace')[:20000]):
        return False, 'not credit or loan'
    return True, ''


# ------------------------------------------------------------------ GitHub
def github(token, per_query=300, log=print):
    rows = []
    H = {'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json',
         'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'credaudit-prevalence-study'}
    for q in GH_QUERIES:
        for ext in ('ipynb', 'py'):
            got = 0
            for page in range(1, 11):
                if got >= per_query:
                    break
                url = 'https://api.github.com/search/code?' + urllib.parse.urlencode(
                    dict(q=f'{q} extension:{ext}', per_page=100, page=page))
                try:
                    req = urllib.request.Request(url, headers=H)
                    items = json.load(urllib.request.urlopen(req, timeout=60)).get('items', [])
                except Exception as e:
                    log(f'github search stopped ({q}, {ext}, page {page}): {e}'); time.sleep(30); break
                if not items:
                    break
                for it in items:
                    rows.append(dict(source='github', query=q, name=it['path'].split('/')[-1],
                                     url=it['html_url'], api=it['url'], repo=it['repository']['full_name']))
                got += len(items)
                time.sleep(7)                    # code search allows 10 requests a minute
            log(f'github  {q!r:40s} .{ext:5s} {got} hits')
    return rows


def github_fetch(row, token):
    H = {'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github.raw',
         'User-Agent': 'credaudit-prevalence-study'}
    return urllib.request.urlopen(urllib.request.Request(row['api'], headers=H), timeout=60).read()


# ------------------------------------------------------------------ Kaggle
def kaggle(per_query=100, log=print):
    rows = []
    for q in KG_QUERIES:
        got = 0
        for page in range(1, 1 + (per_query + 99) // 100):
            p = subprocess.run(['kaggle', 'kernels', 'list', '-s', q, '--language', 'python', '--sort-by', 'relevance',
                                '--page-size', '100', '-p', str(page), '--csv'], capture_output=True, text=True)
            lines = [l for l in p.stdout.splitlines()[1:] if l.strip()]
            if p.returncode or not lines:
                if p.returncode:
                    log(f'kaggle list failed for {q!r}: {p.stderr[-300:]}')
                break
            for l in lines:
                ref = l.split(',')[0]
                rows.append(dict(source='kaggle', query=q, name=ref.split('/')[-1], url=f'https://www.kaggle.com/code/{ref}',
                                 api=ref, repo=ref.split('/')[0]))
            got += len(lines)
        log(f'kaggle  {q!r:40s} {got} hits')
    return rows


def kaggle_fetch(row, tmp='kg_tmp'):
    d = os.path.join(tmp, row['api'].replace('/', '__'))
    os.makedirs(d, exist_ok=True)
    subprocess.run(['kaggle', 'kernels', 'pull', row['api'], '-p', d], capture_output=True, text=True, timeout=120)
    for f in os.listdir(d):
        if f.endswith(('.ipynb', '.py')):
            return open(os.path.join(d, f), 'rb').read(), f
    raise FileNotFoundError('no notebook in pull')


# ------------------------------------------------------------------ analysis
def analyse(raw, name):
    t = _text(raw, name) or ''
    try:
        f = CA.pipeline_order_source(raw.decode('utf-8', errors='replace'), filename=name)
        sev, msg, ev = f.severity, f.summary, f.detail.get('events', [])
    except Exception as e:
        sev, msg, ev = 'error', f'{type(e).__name__}: {e}', []
    lines = t.split('\n')
    snip = []
    for e in ev[:3]:
        ln = e[0] if isinstance(e, (list, tuple)) else e.get('line', 0)
        lo, hi = max(0, ln - 4), min(len(lines), ln + 2)
        snip.append(f'--- line {ln}\n' + '\n'.join(lines[lo:hi]))
    return dict(d3s=sev, d3s_message=msg, n_events=len(ev), resamples=bool(RESAMPLE.search(t)),
                code_lines=len(lines), snippet='\n'.join(snip)[:3000])


def collect(gh_token=None, use_kaggle=False, target=200, log=print):
    os.makedirs(os.path.join(OUT, 'files'), exist_ok=True)
    cand = []
    if gh_token:
        cand += github(gh_token, log=log)
    if use_kaggle:
        cand += kaggle(log=log)
    C = pd.DataFrame(cand).drop_duplicates('url')
    C.to_csv(os.path.join(OUT, 'wild_candidates.csv'), index=False)
    log(f'{len(C)} distinct candidate files')
    order = list(C.index)
    random.Random(SEED).shuffle(order)
    seen, keep, reasons = set(), [], {}
    for i in order:
        if len(keep) >= target:
            break
        r = C.loc[i].to_dict()
        try:
            if r['source'] == 'github':
                raw = github_fetch(r, gh_token); name = r['name']
            else:
                raw, name = kaggle_fetch(r)
        except Exception as e:
            reasons['download failed'] = reasons.get('download failed', 0) + 1; continue
        h = _sha(raw)
        if h in seen:
            reasons['duplicate content'] = reasons.get('duplicate content', 0) + 1; continue
        ok, why = in_scope(raw, name)
        if not ok:
            reasons[why] = reasons.get(why, 0) + 1; continue
        seen.add(h)
        fn = f'{len(keep):03d}_{r["source"]}_{re.sub(r"[^A-Za-z0-9_.-]", "_", name)[-60:]}'
        open(os.path.join(OUT, 'files', fn + '.code.txt'), 'w').write(_text(raw, name) or '')   # code only, no outputs
        keep.append(dict(r, file=fn, sha256=h, **analyse(raw, name)))
        if len(keep) % 20 == 0:
            log(f'  {len(keep)} sampled')
    return finish(pd.DataFrame(keep), reasons, examined=len(seen) + sum(reasons.values()), candidates=len(C), log=log)


def analyse_dir(d, log=print):
    """Offline mode: analyse every .py/.ipynb already in a folder (used for testing)."""
    keep, reasons = [], {}
    for name in sorted(os.listdir(d)):
        if not name.endswith(('.py', '.ipynb')):
            continue
        raw = open(os.path.join(d, name), 'rb').read()
        keep.append(dict(source='local', query='', name=name, url=name, api='', repo='', file=name,
                         sha256=_sha(raw), **analyse(raw, name)))
    return finish(pd.DataFrame(keep), reasons, examined=len(keep), candidates=len(keep), log=log)


def finish(S, reasons, examined, candidates, log=print):
    os.makedirs(OUT, exist_ok=True)
    S.to_csv(os.path.join(OUT, 'wild_index.csv'), index=False)
    flagged = S[S.d3s != 'ok']
    rng = random.Random(SEED + 1)
    clean_res = S[(S.d3s == 'ok') & S.resamples]
    ctrl = clean_res.loc[rng.sample(list(clean_res.index), min(30, len(clean_res)))] if len(clean_res) else clean_res
    R = pd.concat([flagged.assign(review_group='flagged'), ctrl.assign(review_group='unflagged, resamples')])
    R = R[['file', 'url', 'review_group', 'd3s', 'd3s_message', 'resamples', 'snippet']].copy()
    R['verdict'] = ''          # leak / no leak / unsure
    R['notes'] = ''
    R.to_csv(os.path.join(OUT, 'wild_review.csv'), index=False)
    summ = dict(candidates=candidates, examined=examined, excluded=reasons, sampled=len(S),
                flagged=int((S.d3s == 'critical').sum()), warned=int((S.d3s == 'warn').sum()),
                errors=int((S.d3s == 'error').sum()), resampling=int(S.resamples.sum()) if len(S) else 0,
                flagged_among_resampling=int(((S.d3s == 'critical') & S.resamples).sum()) if len(S) else 0,
                by_source=S.groupby('source').size().to_dict() if len(S) else {}, seed=SEED)
    json.dump(summ, open(os.path.join(OUT, 'wild_summary.json'), 'w'), indent=1)
    log(json.dumps(summ, indent=1))
    return S, summ


if __name__ == '__main__':
    analyse_dir(sys.argv[1] if len(sys.argv) > 1 else 'results_s2/d3s_corpus')

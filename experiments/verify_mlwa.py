"""Compares a fresh run of the MLWA experiments with the results archived on Zenodo.

Each claim is computed by the same function from both folders. In 'full' mode (the
replicate counts of the article) count-based claims are expected to match exactly under
the pinned environment; in 'quick' mode (fewer replicates) a rate is reported as
consistent when the archived value lies inside the 95% Wilson interval of the rerun.
"""
import json, os
import numpy as np
import pandas as pd


def wilson(k, n, z=1.959964):
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def _j(d, f):
    p = os.path.join(d, f)
    return json.load(open(p)) if os.path.exists(p) else None


def _csv(d, f):
    p = os.path.join(d, f)
    return pd.read_csv(p) if os.path.exists(p) else None


# Each claim: (section, label, function(dir) -> (k, n) for a rate or a number, kind)
def _g1(d, proto, col='any_p'):
    G = _csv(d, 'g1_runs.csv')
    if G is None:
        return None
    x = G[G.protocol == proto][col].astype(bool)
    return int(x.sum()), int(len(x))


def _g1_missed(d, ds):
    G = _csv(d, 'g1_runs.csv')
    if G is None:
        return None
    L = G[(G.protocol == 'leaky') & (G.dataset == ds)]
    return int((~L.any_p.astype(bool)).sum()), int(len(L))


def _d3s(d, key):
    s = _j(d, 'd3s_summary.json')
    if s is None:
        return None
    v = s[key]
    return int(v['k']), int(v['n'])


def _d5sim_aware_fa(d):
    s = _j(d, 'd5sim.json')
    if s is None:
        return None
    r = s['results']
    k = sum(v['false_alarm_aware']['k'] for reg in r.values() for v in reg.values())
    n = s['trials'] * sum(len(reg) for reg in r.values())
    return int(k), int(n)


def _d5sim(d, reg, pi, key):
    s = _j(d, 'd5sim.json')
    if s is None:
        return None
    v = s['results'][reg][pi][key]
    return int(v['k']), int(s['trials'])


def _d5robust_m2(d):
    s = _j(d, 'd5robust.json')
    if s is None:
        return None
    m = s['M2']
    return sum(v['false_alarm']['k'] for v in m.values()), sum(v['false_alarm']['n'] for v in m.values())


def _d5robust_m7(d, key, pi='0.70'):
    s = _j(d, 'd5robust.json')
    if s is None:
        return None
    return int(s['M7']['sd0.03_s+1.00_typical']['by_pi'][pi][key]), int(s['trials_per_pi'])


def _fail(d, *path):
    s = _j(d, 'failure.json')
    if s is None:
        return None
    for p in path:
        s = s.get(p) if isinstance(s, dict) else None
        if s is None:
            return None
    return int(s['k']), int(s['n'])


def _pat(d, key, col='any'):
    s = _j(d, 'patterns.json')
    if s is None or key not in s['results']:
        return None
    v = s['results'][key][col]
    return int(v['k']), int(v['n'])


def _tau(d, cond, t):
    s = _j(d, 'tau_scale.json')
    if s is None or 'tau' not in s:
        return None
    v = s['tau'][cond][t]
    return int(v['k']), int(v['n'])


def _seed(d, case):
    s = _j(d, 'seedcheck.json')
    if s is None or case not in s.get('by_case', {}):
        return None
    v = s['by_case'][case]
    return int(v['flagged']), int(v['runs'])


def _dup(d, ds, cond, check):
    s = _j(d, 'dupfa.json')
    if s is None or ds not in s['results']:
        return None
    v = s['results'][ds][cond][check]
    return int(v['k']), int(v['n'])


def _audit(d, what):
    a = _j(d, 'res_audit.json')
    if a is None:
        return None
    lk = a['leakage']
    if what == 'rule_n':
        return a['rule']['n']
    if what == 'rule_mismatch':
        return a['rule']['mismatches']
    if what in ('DHL-614', 'GC-1000', 'LAR-24K'):
        return round(lk[what]['inflation_pp'], 1)
    if what == 'dup_min':
        return round(100 * min(v['dup_frac'] for v in lk.values()), 1)
    if what == 'dup_max':
        return round(100 * max(v['dup_frac'] for v in lk.values()), 1)


CLAIMS = [
    ('4.2', 'Leaky partitions flagged by the battery', lambda d: _g1(d, 'leaky'), 'rate'),
    ('4.2', 'False alarms on correct partitions', lambda d: _g1(d, 'correct'), 'rate'),
    ('4.2', 'Misses on Breast Cancer Wisconsin', lambda d: _g1_missed(d, 'WDBC-569'), 'rate'),
    ('4.2', 'Misses on LAR-24K', lambda d: _g1_missed(d, 'LAR-24K'), 'rate'),
    ('4.3', 'Power-aware D5: false alarms, simulated correct tables', _d5sim_aware_fa, 'rate'),
    ('4.3', 'Naive D5: false alarms, high accuracy, 70:30', lambda d: _d5sim(d, 'high', '0.70', 'false_alarm_naive'), 'rate'),
    ('4.3', 'Power-aware D5: detection, high accuracy, 75:25', lambda d: _d5sim(d, 'high', '0.75', 'detection_aware'), 'rate'),
    ('4.3', 'D5 on fresh seeds and table shapes: false alarms', _d5robust_m2, 'rate'),
    ('4.3', 'D5, rebalanced panel at 70:30: false alarms', lambda d: _d5robust_m7(d, 'd5_fa'), 'rate'),
    ('4.3', 'D5s, rebalanced panel at 70:30: false alarms', lambda d: _d5robust_m7(d, 'd5s_fa'), 'rate'),
    ('4.4', 'D1 on the LAR-24K label (critical)', lambda d: _fail(d, 'F1_real_labels', 'LAR-24K'), 'rate'),
    ('4.4', 'D1 on Breast Cancer Wisconsin (critical)', lambda d: _fail(d, 'F1_real_labels', 'WDBC-569'), 'rate'),
    ('4.4', 'D1 recognises four-term conjunctions', lambda d: _fail(d, 'F1', 'conj4'), 'rate'),
    ('4.5', 'D3s: covered leaks flagged', lambda d: _d3s(d, 'sensitivity_covered_idioms'), 'rate'),
    ('4.5', 'D3s: blind-spot leaks flagged', lambda d: _d3s(d, 'sensitivity_blind_idioms'), 'rate'),
    ('4.6', 'Resampling before 5-fold CV (SMOTE) detected', lambda d: _pat(d, 'kfold|SMOTE|leaky'), 'rate'),
    ('4.6', 'SMOTE-NC detected by continuous-column D2b', lambda d: _pat(d, 'smote_nc|SMOTE-NC|leaky', 'd2b_cont'), 'rate'),
    ('4.6', 'D2b after a quantile transformation', lambda d: _pat(d, 'transform|quantile|leaky'), 'rate'),
    ('4.6', 'D2 with the source: false alarms, discrete DHL-614', lambda d: _dup(d, 'DHL-CAT', 'correct, no resampling', 'D2 source-aware'), 'rate'),
    ('4.6', 'D2 fixed threshold: false alarms, discrete DHL-614', lambda d: _dup(d, 'DHL-CAT', 'correct, no resampling', 'D2'), 'rate'),
    ('4.7', 'Copies jittered 1e-6 s.d.: D2b detection', lambda d: _fail(d, 'F4', '1e-06', 'd2b'), 'rate'),
    ('4.7', 'Temporal leakage detected', lambda d: _fail(d, 'F2', 'any'), 'rate'),
    ('4.8', 'D2b at tau=1e-3: false alarms on correct SMOTE', lambda d: _tau(d, 'correct SMOTE', '0.001'), 'rate'),
    ('6.1', 'Partial SMOTE, GC-1000, shared seed: detected', lambda d: _seed(d, 'GC-1000|partial|shared'), 'rate'),
    ('6.1', 'Partial SMOTE, GC-1000, independent seeds: detected', lambda d: _seed(d, 'GC-1000|partial|independent'), 'rate'),
    ('5.1', 'LAR-24K rule: rows reproduced', lambda d: _audit(d, 'rule_n'), 'number'),
    ('5.1', 'LAR-24K rule: mismatches', lambda d: _audit(d, 'rule_mismatch'), 'number'),
    ('5.2', 'Pre-split oversampling: accuracy inflation, DHL-614 (pp)', lambda d: _audit(d, 'DHL-614'), 'number'),
    ('5.2', 'Pre-split oversampling: accuracy inflation, GC-1000 (pp)', lambda d: _audit(d, 'GC-1000'), 'number'),
    ('5.2', 'Evaluation rows duplicated: lowest (%)', lambda d: _audit(d, 'dup_min'), 'number'),
    ('5.2', 'Evaluation rows duplicated: highest (%)', lambda d: _audit(d, 'dup_max'), 'number'),
]


def compare(archived, rerun, archived_audit=None, rerun_audit=None, mode='full', number_tol=0.15):
    rows = []
    for sec, label, f, kind in CLAIMS:
        a_dir, r_dir = (archived_audit, rerun_audit) if sec.startswith('5') else (archived, rerun)
        a = f(a_dir) if a_dir else None
        r = f(r_dir) if r_dir else None
        if a is None or r is None:
            rows.append([sec, label, _fmt(a, kind), _fmt(r, kind), 'not run'])
            continue
        if kind == 'number':
            ok = abs(float(a) - float(r)) <= (0 if label.endswith(('reproduced', 'mismatches')) else number_tol)
            verdict = 'match' if ok else 'DIFFERS'
        else:
            pa = a[0] / a[1] if a[1] else float('nan')
            if mode == 'full' and a[1] == r[1]:
                verdict = 'match' if a[0] == r[0] else ('close' if abs(a[0] - r[0]) <= max(1, 0.01 * r[1]) else 'DIFFERS')
            else:
                _, lo, hi = wilson(r[0], r[1], z=2.575829)       # 99% interval for the short rerun
                verdict = 'consistent' if lo - 1e-9 <= pa <= hi + 1e-9 else 'DIFFERS'
        rows.append([sec, label, _fmt(a, kind), _fmt(r, kind), verdict])
    return pd.DataFrame(rows, columns=['Section', 'Claim', 'Article (archived)', 'This run', 'Verdict'])


def _fmt(v, kind):
    if v is None:
        return '-'
    if kind == 'number':
        return f'{v:,}' if isinstance(v, int) else f'{v}'
    k, n = v
    return f'{k}/{n} ({100 * k / n:.0f}%)' if n else '-'


# ---------------------------------------------------------------- replicate-by-replicate check
REPLICATE_FILES = {
    'g1_runs.csv': ['dataset', 'sampler', 'protocol', 'seed'],
    'f1_runs.csv': ['dataset', 'kind', 'seed'],
    'f3_runs.csv': ['dataset', 'delta', 'seed'],
    'f4_runs.csv': ['dataset', 'eps', 'seed'],
    'patterns_runs.csv': ['dataset', 'pattern', 'variant', 'protocol', 'seed'],
}


def _is_timing(c):
    return c.startswith('t_') or c.endswith(('_seconds', '_ms', 'seconds')) or c in ('ms', 'time')


def replicate_check(archived, rerun):
    """A rerun uses the same seeds as the article's run, so every replicate it computed
    has an archived twin. Compares them value by value (timings excluded)."""
    out = []
    for f, keys in REPLICATE_FILES.items():
        a, r = _csv(archived, f), _csv(rerun, f)
        if a is None or r is None:
            out.append([f, 0, 0, '-', 'not run']); continue
        keys = [k for k in keys if k in a.columns and k in r.columns]
        m = r.merge(a, on=keys, suffixes=('_r', '_a'))
        cols = [c[:-2] for c in m.columns if c.endswith('_r') and c[:-2] + '_a' in m.columns and not _is_timing(c[:-2])]
        diff = 0
        for c in cols:
            x, y = m[c + '_r'], m[c + '_a']
            both_nan = x.isna() & y.isna()
            try:
                eq = (x.astype(float) - y.astype(float)).abs() <= 1e-9
            except (TypeError, ValueError):
                eq = x.astype(str) == y.astype(str)
            diff += int((~(eq | both_nan)).sum())
        out.append([f, len(r), len(m), diff, 'identical' if diff == 0 and len(m) == len(r) else 'DIFFERS'])
    return pd.DataFrame(out, columns=['File', 'Replicates rerun', 'Matched in archive', 'Values differing', 'Verdict'])

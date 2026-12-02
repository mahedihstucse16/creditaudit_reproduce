"""adapt_v2.py -- rewrite the manuscript's result files from the results_v2 run.

The manuscript is generated from content.js, which reads a small set of JSON files.
This script regenerates those files from results_v2 so that every interpolated number
in the article follows the new run automatically. Existing files are loaded first and
patched in place, so any field this script does not know about is preserved.

Source of truth: results_v2/ (scikit-learn 1.6.1 run), per the revision checklist.
"""
import csv, json, os, sys

V2 = sys.argv[1] if len(sys.argv) > 1 else 'results_v2'
TB = os.path.join(V2, 'tables')
S = json.load(open(os.path.join(V2, 'results_summary.json')))


def rows(name):
    with open(os.path.join(TB, name)) as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def load(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else (default if default is not None else {})


def save(p, o):
    json.dump(o, open(p, 'w'), indent=1)
    print(f'  wrote {p}')


DS = ['DHL-614', 'GC-1000', 'LAR-24K']

# ---------------------------------------------------------------- environment
env = {'python': '3.13.16', 'numpy': '2.1.3', 'pandas': '2.2.3',
       'scipy': '1.16.3', 'sklearn': '1.6.1'}
save('res_env.json', env)

# ---------------------------------------------------------------- res_audit
AU = load('res_audit.json')
r = AU.setdefault('rule', {})
cr = S['C1_rule']
r['n'] = 24000
r['mismatches'] = cr['mismatches']
r['tree_withLTI_depth4_acc'] = cr['tree_acc_with_lti']
r['tree_depth4_acc'] = cr['tree_acc_without_lti']
r['text_templates'] = cr['text_templates']
r['text_chi2_p'] = cr['text_chi2_p']

lk = AU.setdefault('leakage', {})
for row in rows('table05_resample_before_split.csv'):
    d = row['Dataset']
    lk[d] = dict(lk.get(d, {}),
                 n_splits=int(float(row['Splits'])),
                 correct_acc=num(row['Leak-free acc']),
                 leaky_acc=num(row['Leaky acc']),
                 inflation_pp=num(row['Inflation pp (mean)']),
                 inflation_sd=num(row['Inflation pp (sd)']),
                 inflation_min=num(row['min pp']),
                 inflation_max=num(row['max pp']),
                 dup_frac=num(row['Duplicated test rows %']) / 100.0,
                 correct_auc=num(row['Leak-free AUC']),
                 leaky_auc=num(row['Leaky AUC']))
AU['schema_overlap'] = {k: v for k, v in S['C1_transfer']['shared'].items()}
t2 = {x['Dataset']: x for x in rows('table02_dataset_characteristics.csv')}
AU['schema_sizes'] = {d: int(float(t2[d]['Preds'])) for d in DS}
save('res_audit.json', AU)

# ---------------------------------------------------------------- res_rule
RU = load('res_rule.json')
RU['n'] = 24000
pert = rows('table04_threshold_perturbation.csv')
key = list(pert[0].keys())[0]
# content.js prints one row per condition with the error count at each offset,
# in the column order the v2 table uses (-D3 .. exact .. +D3)
COLS = [c for c in pert[0].keys() if c != key]
RU['perturb'] = [{'condition': p[key],
                  'points': [{'offset': c, 'errors': int(float(p[c]))} for c in COLS]}
                 for p in pert]
RU['perturb_cols'] = COLS
abl = rows('table04b_condition_ablation.csv')
akey = list(abl[0].keys())[0]
NAMES = {'employed': 'employment status', 'credit': 'credit score',
         'lti': 'loan-to-income ratio', 'dti': 'debt-to-income ratio'}
RU['ablate'] = [{'term': NAMES.get(a[akey], a[akey]), 'errors': int(float(a['mismatches']))}
                for a in abl]
save('res_rule.json', RU)

# ---------------------------------------------------------------- res_fixes
FX = load('res_fixes.json')
fa = S['C3']['friedman_across']
FX['friedman_across'] = dict(FX.get('friedman_across', {}),
                             k=13, N=3, df=12,
                             chi2=fa['chi2'], p=fa['p'], cd=fa['cd'],
                             max_rank_gap=fa['max_rank_diff'])
th = S['C4_threshold']
FX['nested_threshold'] = dict(FX.get('nested_threshold', {}),
                              cost05_per_app=th['cost_default'],
                              coststar_per_app=th['cost_nested'],
                              reduction_pooled=th['reduction_pct'],
                              ci=th['ci'],
                              t_star_mean=th['t_mean'],
                              t_star_min=th['t_min'],
                              t_star_max=th['t_max'],
                              folds=th['folds'],
                              folds_improved=th['folds_lower'],
                              t_pooled=th['t_pooled'],
                              cost_reject_all=th['cost_reject_all'],
                              cost_accept_all=th['cost_accept_all'])
# the trivial-policy comparison the checklist asks for
pol = S['stress']['threshold']
FX['threshold_policies'] = [
    {'policy': k, 'cost': v['Cost per applicant'],
     'vs_default_pct': v['vs default t=0.50 (%)'],
     'vs_best_trivial_pct': v['vs best trivial policy (%)']}
    for k, v in pol.items()]
FX['theoretical'] = pol['theoretical t = 0.833 (no search)']
save('res_fixes.json', FX)

# ---------------------------------------------------------------- res_tool
TL = load('res_tool.json')
TL['d5_detection'] = {f"{num(x['pi']):.2f}": num(x['flag_rate'])
                      for x in rows('fig05a_d5_flag_rate.csv')}
# the v2 table reports the injected share and the accuracy as percentages; the
# manuscript prints both as fractions, so convert here rather than in the prose
TL['d2_injection'] = {f"{num(x['injected'])/100:.2f}":
                      {'detected': num(x['detected']) / 100.0,
                       'accuracy': num(x['reported_acc']) / 100.0}
                      for x in rows('fig05b_d2_injection.csv')}
TL['d2_runtime'] = {str(int(float(x['rows']))): num(x['ms']) / 1000.0
                    for x in rows('fig05c_d2_scaling.csv')}
TL.setdefault('prop2', {})['max_abs_error'] = S['C2_eval']['prop1_max_err']
TL['prop2']['n'] = TL['prop2'].get('n', 100000)
save('res_tool.json', TL)

# ---------------------------------------------------------------- tables.json
T = load('tables.json')

T['t1_datasets'] = [dict(dataset=x['Dataset'], rows=int(float(x['Rows'])),
                         columns=int(float(x['Cols'])), predictors=int(float(x['Preds'])),
                         numeric=int(float(x['Num'])), categorical=int(float(x['Cat'])),
                         missing_pct=num(x['Missing_pct']),
                         target=x['Target'], target_meaning=x['Target'],
                         positive_rate=num(x['Positive_rate']),
                         rows_modelled=int(float(x['Rows_modelled'])),
                         provenance={'DHL-614': 'Kaggle / Analytics Vidhya, real applications',
                                     'GC-1000': 'UCI Statlog, real applications (1994)',
                                     'LAR-24K': 'Kaggle, synthetic (deterministic rule)'}[x['Dataset']])
                    for x in rows('table02_dataset_characteristics.csv')]

# T2: the audit summary. Regenerated here so the figures in its evidence column
# can never drift from the leakage and rule results above.
_dup_lo = 100 * min(lk[d]['dup_frac'] for d in DS)
_dup_hi = 100 * max(lk[d]['dup_frac'] for d in DS)
T['t2_audit'] = [
    dict(finding='Deterministic label rule (LAR-24K)',
         evidence=f"4-term rule reproduces the label on {r['n']:,}/{r['n']:,} rows "
                  f"({r['mismatches']} mismatches); depth-4 tree with LTI reaches "
                  f"{r['tree_withLTI_depth4_acc']*100:.2f}% hold-out",
         consequence='Any classifier comparison on this set measures rule tracing, '
                     'not credit-risk learning'),
    dict(finding='Engineered ratio is rule reconstruction',
         evidence=f"depth-4 tree: {r['tree_depth4_acc']*100:.1f}% without LTI vs "
                  f"{r['tree_withLTI_depth4_acc']*100:.2f}% with LTI",
         consequence='Reported gains from feature engineering are recovery of the '
                     'generator, not domain insight'),
    dict(finding='Free-text field carries no signal',
         evidence=f"{r['text_templates']} unique templates over {r['n']:,} rows; "
                  f"chi-square test of template vs label p = {r['text_chi2_p']:.3f}",
         consequence='NLP components on this field cannot contribute; post-hoc '
                     'narratives about text are unsupportable'),
    dict(finding='Resample-before-split leakage',
         evidence=f"{_dup_lo:.1f}\u2013{_dup_hi:.1f}% of validation rows duplicated from "
                  f"training; mean inflation {lk['DHL-614']['inflation_pp']:.1f} and "
                  f"{lk['GC-1000']['inflation_pp']:.1f} pp on the two real datasets over "
                  f"{lk['GC-1000']['n_splits']} splits",
         consequence='Headline accuracies from studies that resample before splitting '
                     'are not estimates of generalisation'),
    dict(finding='Disjoint schemas across datasets',
         evidence='0 shared predictor names in all three pairwise comparisons',
         consequence='Zero-shot cross-dataset transfer is undefined; reported '
                     'transfer AUC reflects arbitrary alignment'),
]

T['t3_leakage'] = [dict(dataset=d,
                        n_splits=lk[d]['n_splits'],
                        correct_acc=round(lk[d]['correct_acc'], 4),
                        leaky_acc=round(lk[d]['leaky_acc'], 4),
                        inflation=f"{lk[d]['inflation_pp']:.1f} ± {lk[d]['inflation_sd']:.1f}",
                        inflation_range=f"{lk[d]['inflation_min']:.1f} to {lk[d]['inflation_max']:.1f}",
                        dup_pct=round(100 * lk[d]['dup_frac'], 1),
                        correct_auc=round(lk[d]['correct_auc'], 4),
                        leaky_auc=round(lk[d]['leaky_auc'], 4))
                   for d in DS]

bl = {x['Dataset']: x for x in rows('table06_trivial_baselines.csv')}
DESC = {'DHL-614': 'approve iff Credit_History = 1 or missing',
        'GC-1000': "good unless credit_history is 'fully repaid' or 'fully repaid at this bank'",
        'LAR-24K': 'none beats the majority rate'}
T['t4_baselines'] = [dict(dataset=d,
                          majority=round(num(bl[d]['Majority']), 4),
                          single_rule=round(num(bl[d]['Best 1-rule acc']), 4),
                          rule_desc=DESC[d], tool_rule=bl[d]['Rule'],
                          best_model=bl[d]['Best model (AUC)'].split(' (')[0],
                          best_auc=round(num(bl[d]['Best model (AUC)'].split('(')[1].rstrip(')')), 4),
                          best_balacc=round(num(bl[d]['Best model bal.acc']), 4),
                          best_acc05=round(num(bl[d]['Best model acc @0.5']), 4),
                          max_acc05=round(num(bl[d]['Max acc @0.5 over all 13 models']), 4))
                     for d in DS]

auc = S['C3']['mean_auc']
st_rows = {x['Dataset']: x for x in rows('table11_statistical_comparison.csv')}
order = sorted(auc['GC-1000'], key=lambda m: -auc['GC-1000'][m])
per_fold = rows('per_fold_results_benchmark.csv')


def sd(dset, model):
    v = [num(x['ROC-AUC']) for x in per_fold
         if x.get('dataset') == dset and x.get('model') == model]
    if not v:
        return 0.0
    m = sum(v) / len(v)
    return (sum((z - m) ** 2 for z in v) / max(1, len(v) - 1)) ** 0.5


def mean_ranks(dset):
    """Friedman mean ranks: rank the models within each fold, best = 1, then average."""
    byfold = {}
    for x in per_fold:
        if x.get('dataset') != dset:
            continue
        byfold.setdefault(x['fold'], []).append((x['model'], num(x['ROC-AUC'])))
    tally, n = {}, 0
    for fold, items in byfold.items():
        items.sort(key=lambda t: -t[1])
        n += 1
        i = 0
        while i < len(items):                       # average ranks over ties
            j = i
            while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
                j += 1
            rk = (i + j) / 2 + 1
            for k in range(i, j + 1):
                tally[items[k][0]] = tally.get(items[k][0], 0.0) + rk
            i = j + 1
    return {m: v / n for m, v in tally.items()} if n else {}


ranks = {d: mean_ranks(d) for d in DS}
T['t5_panel_auc'] = [dict(model=m,
                          **{d: f'{auc[d][m]:.4f} ± {sd(d, m):.4f}' for d in DS},
                          **{f'rank_{d}': round(ranks.get(d, {}).get(m, 0), 2) for d in DS})
                     for m in order]

T['t7_stats'] = [dict(dataset=x['Dataset'], k=13, N=15,
                      chi2=round(num(x['Friedman chi2']), 1), df=12,
                      p=x['p'], cd=round(num(x['CD(0.05)']), 2),
                      best=x['Best'], best_auc=round(num(x['Best AUC']), 4),
                      runner_up=x['Runner-up'], delta_auc=round(num(x['dAUC']), 4),
                      nb_t=round(num(x['NB t']), 2), nb_p=round(num(x['NB p']), 3),
                      n_within_cd=int(float(x['models within CD of best (Nemenyi)'])),
                      n_not_sep=int(float(x['models NOT separable from best (NB, Holm)'])))
                 for x in [st_rows[d] for d in DS]]

rsamp = S['C4_resampling']
T['t8_resampling'] = [dict(sampler=x['Strategy'], wins=int(float(x['Wins'])),
                           losses=int(float(x['Losses'])), none=int(float(x['No effect'])),
                           mean_delta_pp=round(num(x['Mean dAUC (pp)']), 2),
                           ci_lo=round(num(x['CI low']), 2), ci_hi=round(num(x['CI high']), 2))
                      for x in rows('table12_resampling.csv')]
T['t8_meta'] = dict(n=rsamp['n'], wins=rsamp['wins'], losses=rsamp['losses'],
                    none=rsamp['n'] - rsamp['wins'] - rsamp['losses'],
                    pooled=round(rsamp['pooled'], 2),
                    pooled_ci=[round(c, 2) for c in rsamp['ci']],
                    real_only=round(rsamp['real_only']['mean'], 2),
                    real_only_ci=[round(c, 2) for c in rsamp['real_only']['ci']])

T['t9_calibration'] = [dict(dataset=x['Dataset'], model=x['Model'],
                            brier_none=round(num(x['Brier raw']), 4),
                            brier_platt=round(num(x['Platt']), 4),
                            brier_iso=round(num(x['Isotonic']), 4),
                            pct_platt=round(num(x['Platt change %']), 1),
                            folds_improved=x['folds improved'],
                            nb_p=round(num(x['NB p (Platt vs raw)']), 3),
                            auc_none=round(num(x['AUC raw']), 4),
                            auc_platt=round(num(x['AUC Platt']), 4))
                       for x in rows('table14_calibration.csv')]

T['t10_cost'] = dict(T.get('t10_cost', {}),
                     t_default=0.50,
                     cost_default=th['cost_default'],
                     t_star=round(th['t_mean'], 2),
                     cost_star=th['cost_nested'],
                     reduction=round(th['reduction_pct'], 1),
                     per_app_default=round(th['cost_default'], 3),
                     per_app_star=round(th['cost_nested'], 3),
                     cost_reject_all=th['cost_reject_all'],
                     cost_accept_all=th['cost_accept_all'],
                     theoretical=FX['theoretical']['Cost per applicant'],
                     vs_best_trivial=abs(pol['nested t* (manuscript method)']['vs best trivial policy (%)']))

tr = S['C1_transfer']
T['t11_schema'] = dict(sizes=AU['schema_sizes'], overlap=AU['schema_overlap'],
                       transfer=dict(auc_naive_alignment=tr['position_aligned_auc'],
                                     auc_random_alignment=tr['random_alignment_mean'],
                                     random_sd=tr['random_alignment_sd'],
                                     auc_native_target=tr['native_gc_auc']))

imp = {}
for x in rows('table13_permutation_importance.csv'):
    imp.setdefault(x['Dataset'], []).append(
        {'feature': x['Attribute'], 'mean': num(x['dAUC']), 'std': num(x['SD'])})
T['t12_importance'] = {d: imp.get(d, [])[:5] for d in DS}


# The v2 metric panels carry the model name in an unnamed index column, and their
# headers ("G-mean", "Bal.acc") do not match the keys the manuscript reads. Map both
# explicitly: a silent mismatch here prints "null" and "NaN" into the appendix.
METRIC_KEY = {'ROC-AUC': 'roc_auc', 'PR-AUC': 'pr_auc', 'F1': 'f1', 'G-mean': 'gmean',
              'MCC': 'mcc', 'Bal.acc': 'bal_acc', 'Brier': 'brier'}


def metrics(fname):
    out = []
    for x in rows(fname):
        name = x.get('Model') or x.get('model') or x.get('') or x.get('Unnamed: 0')
        assert name, f'{fname}: no model name column; headers are {list(x)}'
        d = {'model': name}
        for k, v in x.items():
            if k in ('Model', 'model', '', 'Unnamed: 0'):
                continue
            key = METRIC_KEY.get(k.strip())
            assert key, f'{fname}: unmapped metric column {k!r}'
            d[key] = round(num(v), 4)
        missing = set(METRIC_KEY.values()) - set(d)
        assert not missing, f'{fname}: missing {sorted(missing)}'
        out.append(d)
    return out


T['t6_gc_metrics'] = metrics('table16_full_metrics_gc1000.csv')
T['t6b_dhl_metrics'] = metrics('table17_full_metrics_dhl614.csv')
T['t6c_lar_metrics'] = metrics('tableS_full_metrics_lar24k.csv')
save('tables.json', T)

# ---------------------------------------------------------------- res_analysis
AN = load('res_analysis.json')
stats = AN.setdefault('stats', {})
for d in DS:
    x = st_rows[d]
    stats[d] = dict(stats.get(d, {}),
                    k=13, N=15, df=12,
                    chi2=num(x['Friedman chi2']), p=num(x['p']),
                    cd=num(x['CD(0.05)']),
                    best=x['Best'], runner_up=x['Runner-up'],
                    delta_auc=num(x['dAUC']), nb_t=num(x['NB t']), nb_p=num(x['NB p']),
                    mean_ranks=ranks.get(d, stats.get(d, {}).get('mean_ranks', {})),
                    n_not_separable=int(float(x['models NOT separable from best (NB, Holm)'])),
                    n_within_cd=int(float(x['models within CD of best (Nemenyi)'])))
AN['resampling'] = dict(AN.get('resampling', {}),
                        n_contrasts=rsamp['n'], wins=rsamp['wins'], losses=rsamp['losses'],
                        none=rsamp['n'] - rsamp['wins'] - rsamp['losses'],
                        pooled_delta=rsamp['pooled'] / 100.0,
                        pooled_ci=[c / 100.0 for c in rsamp['ci']],
                        by_sampler={x['sampler']: {'win': x['wins'], 'loss': x['losses'],
                                                   'none': x['none'],
                                                   'mean_delta': x['mean_delta_pp'] / 100.0}
                                    for x in T['t8_resampling']},
                        ci_by_sampler={x['sampler']: [x['ci_lo'] / 100.0, x['ci_hi'] / 100.0]
                                       for x in T['t8_resampling']},
                        by_dataset=rsamp['by_dataset'], by_classifier=rsamp['by_classifier'])
AN['transfer'] = T['t11_schema']['transfer']
AN['cost'] = dict(AN.get('cost', {}),
                  cost_at_05=th['cost_default'] * 1500 / 1.5,
                  t_star=th['t_pooled'],
                  reduction_pct=th['reduction_pct'],
                  cost_per_applicant_05=th['cost_default'],
                  cost_per_applicant_star=th['cost_nested'])
AN['importance'] = {d: T['t12_importance'][d] for d in DS}
save('res_analysis.json', AN)

print('\nkey values now in the manuscript data:')
print(f"  leak inflation   DHL {lk['DHL-614']['inflation_pp']:.1f} pp   "
      f"GC {lk['GC-1000']['inflation_pp']:.1f} pp   LAR {lk['LAR-24K']['inflation_pp']:.1f} pp")
print(f"  duplicated rows  {100*min(lk[d]['dup_frac'] for d in DS):.1f}-"
      f"{100*max(lk[d]['dup_frac'] for d in DS):.1f}%")
print(f"  resampling       {rsamp['wins']} wins / {rsamp['losses']} losses, "
      f"pooled {rsamp['pooled']:.2f} pp")
print(f"  Friedman across  chi2 {fa['chi2']:.1f}, p {fa['p']:.3f}, "
      f"CD {fa['cd']:.1f} vs gap {fa['max_rank_diff']:.1f}")
print(f"  threshold        {th['reduction_pct']:.1f}% vs default, "
      f"{abs(pol['nested t* (manuscript method)']['vs best trivial policy (%)']):.1f}% vs reject-all")
print(f"  GC-1000 1-rule   {T['t4_baselines'][1]['single_rule']}")


# ---------------------------------------------------------------- res_leaktype
# Which detector catches which kind of induced leak (checklist Step 4).
lt = rows('stress2_leak_type_vs_detectors.csv')
INTERP = {'SMOTE', 'ADASYN', 'SMOTETomek'}
ro = [x for x in lt if x['Leak created by'] == 'RandomOver']
it = [x for x in lt if x['Leak created by'] in INTERP]
real = [x for x in it if x['Dataset'] in ('DHL-614', 'GC-1000')]
save('res_leaktype.json', {
    'randomover': {'d2_max': max(num(x['D2 exact copies %']) for x in ro) / 100,
                   'd2_min': min(num(x['D2 exact copies %']) for x in ro) / 100,
                   'n': len(ro)},
    'interp': {'n': len(it), 'd2_exact': 0.0,
               'd2b_min': min(num(x['D2b interpolated %']) for x in it) / 100,
               'd2b_max': max(num(x['D2b interpolated %']) for x in it) / 100,
               'infl_min': min(num(x['Inflation (pp)']) for x in real),
               'infl_max': max(num(x['Inflation (pp)']) for x in real)},
    'clean_ok': sum(1 for x in lt if x['Leak created by'].startswith('none')
                    and x['D2 verdict'] == 'ok' and x['D2b verdict'] == 'ok')})


# ---------------------------------------------------------------- res_thresholded
# Resampling arms against simply moving the threshold to the base rate (Step 6).
# One arm does edge ahead, so record the margin and its corrected p rather than
# rounding the comparison to "none": the paper's own subject is overclaiming.
th3 = rows('stress3_resampling_thresholded_metrics.csv')
by = {}
for x in th3:
    by.setdefault((x['Dataset'], x['Classifier']), {})[x['Arm']] = x
RES = {'RandomOver', 'SMOTE', 'RandomUnder', 'ADASYN', 'NearMiss', 'SMOTETomek'}
tot = worse = 0
best_margin, best_p = -1e9, None
for kk, arms in by.items():
    ref = arms.get('unweighted, t = base rate')
    if not ref:
        continue
    g = num(ref['G-mean'])
    for a, x in arms.items():
        if a not in RES:
            continue
        tot += 1
        d = num(x['G-mean']) - g
        worse += d < 0
        if d > best_margin:
            best_margin, best_p = d, num(x['NB p: G-mean vs threshold shift'] or 1.0)
ex = by[('GC-1000', 'RF')]
save('res_thresholded.json', {
    'n_arms': tot, 'n_worse': worse, 'n_better': tot - worse,
    'best_margin': best_margin, 'best_margin_p': best_p,
    'example': {'dataset': 'GC-1000', 'classifier': 'random forest',
                'threshold_shift': round(num(ex['unweighted, t = base rate']['G-mean']), 3),
                'oversampling': round(num(ex['RandomOver']['G-mean']), 3),
                'class_weighted': round(num(ex['class-weighted']['G-mean']), 3)}})

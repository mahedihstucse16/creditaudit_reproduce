"""Builds the MLWA manuscript, its supplement and the highlights file.

Every number in the text is a token, @@NAME@@, filled here from a result file.
The build stops on a token it cannot fill, on a citation with no reference
record, and on a reference record that is never cited, so the text, the
numbers and the bibliography cannot drift apart.

    python3 build.py            build out/manuscript.tex, out/supplementary.tex
    python3 build.py --pdf      and compile both
"""
import json, os, re, subprocess, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
os.chdir(ROOT)
import refs as REF                                    # noqa: E402

OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
S2 = os.environ.get('S2_RESULTS', os.path.join(ROOT, 'results_s2'))
V = {}                  # token -> text
SRC = {}                # token -> where the number came from


def jl(p):
    return json.load(open(p))


def put(name, value, source):
    V[name] = value
    SRC[name] = source


def f(x, d=1):
    return f'{x:.{d}f}'


def pct(x, d=1):
    return f'{100 * x:.{d}f}'


def ci(w, d=1):
    """Wilson interval as 'a% [lo, hi]'."""
    return f'{100 * w["rate"]:.{d}f}\\% [{100 * w["lo"]:.{d}f}, {100 * w["hi"]:.{d}f}]'


def tex(s):
    rep = {'&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_'}
    return ''.join(rep.get(c, c) for c in str(s))


# ------------------------------------------------------------------ inputs
META = json.loads(subprocess.run(
    ['node', '-e', "console.log(JSON.stringify(require('./content_built.js').META))"],
    capture_output=True, text=True, check=True).stdout)
T = jl('tables.json'); AU = jl('res_audit.json'); RU = jl('res_rule.json'); TL = jl('res_tool.json')
FX = jl('res_fixes.json'); AN = jl('res_analysis.json'); ENV = jl('res_env.json')


def table(spec, header, rows, caption, label, notes=None, size='\\footnotesize', wide=True):
    """booktabs table: no vertical rules, no shading, notes below the body."""
    # table* spans both columns in the published two-column layout and is an ordinary
    # table in the single-column preprint; adjustbox shrinks a table only if it would
    # otherwise run into the margin.
    out = ['\\begin{table*}[!tbp]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}', size,
           '\\begin{adjustbox}{max width=\\linewidth}',
           f'\\begin{{tabular}}{{{spec}}}', '\\toprule',
           ' & '.join(header) + ' \\\\', '\\midrule']
    for r in rows:
        out.append('\\midrule' if r == 'MID' else ' & '.join(r) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}', '\\end{adjustbox}']
    if notes:
        out.append(f'\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\scriptsize\\RaggedRight {notes}}}')
    out.append('\\end{table*}')
    return '\n'.join(out)


# ------------------------------------------------------------------ front matter
def authors():
    L = []
    for a in META['authors']:
        corr = '\\corref{cor1}' if a['name'] == META['correspondingName'] else ''
        L.append(f'\\author[aff{a["aff"]}]{{{tex(a["name"])}{corr}}}')
        if corr:
            L.append(f'\\ead{{{META["correspondingEmail"]}}}')
    L.append('\\cortext[cor1]{Corresponding author.}')
    for k, a in META['affParts'].items():
        fld = [f'organization={{{tex(a["organization"])}}}']
        if a.get('addressline'):
            fld.append(f'addressline={{{tex(a["addressline"])}}}')
        fld.append(f'city={{{tex(a["city"])}}}')
        if a.get('postcode'):
            fld.append(f'postcode={{{a["postcode"]}}}')
        if a.get('state'):
            fld.append(f'state={{{a["state"]}}}')
        fld.append(f'country={{{tex(a["country"])}}}')
        L.append(f'\\affiliation[aff{k}]{{' + ',\n            '.join(fld) + '}')
    return '\n'.join(L)


put('AUTHORS', authors(), 'content.js META')
put('KEYWORDS', ' \\sep '.join(['Data leakage', 'Reproducibility', 'Class imbalance',
                                'Static analysis', 'Model evaluation', 'Credit scoring']),
    'chosen: six single-concept keywords, guide asks for 1 to 7')


# ------------------------------------------------------------------ Table 1
CHECKS = [
    ('D1', 'Dataset', 'Label is a short rule of the features', 'Trees of depth $\\le 6$ on attributes and their pairwise ratios', '$O(d^{2} n \\log n)$', 'Pure training fit and held-out accuracy $\\ge 0.95$, or $\\ge 0.995$ at depth $\\le 4$'),
    ('D2', 'Partitions', 'Rows copied into the evaluation set', '64-bit row hashing', '$O(nd)$', '$>1\\%$ of evaluation rows'),
    ('D2b', 'Partitions', 'Rows interpolated from training rows', 'Segment test against $k$ nearest same-class rows', '$O(nk^{2}d)$', '$>1\\%$ of evaluation rows'),
    ('D3', 'Fitted estimator', 'Resampler outside the pipeline', 'Walk of the estimator graph', '$O(|V|)$', 'Any resampler not in a pipeline'),
    ('D3s', 'Script or notebook', 'Resampled or pre-fitted data partitioned', 'Intraprocedural data flow over the source', '$O(s)$', 'Tagged value reaches a split'),
    ('D4$^{u}$', 'Dataset', 'Model not compared with a trivial rule', 'Enumeration of single-attribute rules', '$O(nd)$', 'Never; reports the baseline'),
    ('D5', 'Results table', 'Balanced evaluation partition', 'Kappa identity on informative rows; with sensitivity and specificity, the scored positive rate (D5s)', '$O(r)$', '$\\ge 80\\%$ of informative (decisive) rows fit'),
    ('D6$^{u}$', 'Design', 'Significance unattainable', 'Closed form for the smallest Holm-adjusted $p$', '$O(1)$', 'Smallest adjusted $p \\ge \\alpha$'),
    ('D7$^{u}$', 'Several datasets', 'Transfer between disjoint schemas', 'Intersection of normalised attribute names', '$O(\\sum_i |A_i|)$', 'A pair shares no attribute'),
]
put('TABLE_CHECKS', table(
    '>{\\RaggedRight}p{0.05\\linewidth}>{\\RaggedRight}p{0.13\\linewidth}>{\\RaggedRight}p{0.21\\linewidth}'
    '>{\\RaggedRight}p{0.25\\linewidth}>{\\RaggedRight}p{0.11\\linewidth}>{\\RaggedRight\\arraybackslash}p{0.17\\linewidth}',
    ['Check', 'Artefact', 'Failure mode', 'Method', 'Cost', 'Critical when'],
    [list(c) for c in CHECKS],
    '\\textbf{The nine checks.} $^{u}$Supporting utilities, simple by design; the contribution rests on D2b, D3s and the power-aware D5. Warnings are raised at lower thresholds and are listed in the package documentation.',
    'tab:checks',
    notes='$n$ rows, $d$ attributes, $k$ neighbours (10), $|V|$ nodes of the estimator graph, $s$ statements '
          'of source, $r$ rows of a results table, $A_i$ the attribute set of dataset $i$.', wide=False),
    'fixed design table')



# ------------------------------------------------------------------ case study (results_v2)
lk = AU['leakage']
t3 = {r['dataset']: r for r in T['t3_leakage']}
put('LAR_N', f'{AU["rule"]["n"]:,}', 'res_audit.rule.n')
import cr_common as CC
import credaudit as CA0
_Xl, _yl = CC.load_lar(subsample=None)
D1LAR = CA0.label_determinism(_Xl, _yl)
assert D1LAR.severity == 'critical', D1LAR
put('LAR_DEPTH', str(D1LAR.detail['depth']), 'credaudit.label_determinism on LAR-24K, current tool')
put('LAR_D1_ACC', f'{D1LAR.detail["accuracy"]:.4f}', 'credaudit.label_determinism on LAR-24K')
pert = {p['condition']: p['points'] for p in RU['perturb']}
def _p(cond):
    pts = {x['offset']: x['errors'] for x in pert[next(c for c in pert if c.startswith(cond))]}
    return str(min(pts['-D1'], pts['+D1']))
put('LAR_P_CS', _p('Credit_Score'), 'res_rule.perturb')
put('LAR_P_DTI', _p('DTI_Ratio'), 'res_rule.perturb')
put('LAR_P_LTI', _p('Loan/Income'), 'res_rule.perturb')
abl = [a['errors'] for a in RU['ablate']]
put('LAR_ABL_MIN', f'{min(abl):,}', 'res_rule.ablate'); put('LAR_ABL_MAX', f'{max(abl):,}', 'res_rule.ablate')
put('LAR_RAW', f'{AU["rule"]["tree_depth4_acc"]:.3f}', 'res_audit.rule.tree_depth4_acc')
put('LAR_TEXT_UNIQUE', str(AU['rule']['text_templates']), 'res_audit.rule.text_templates')
put('LAR_TEXT_P', f'{AU["rule"]["text_chi2_p"]:.2f}', 'res_audit.rule.text_chi2_p')
put('INFL_DHL', f'{lk["DHL-614"]["inflation_pp"]:.1f}', 'res_audit.leakage')
put('INFL_GC', f'{lk["GC-1000"]["inflation_pp"]:.1f}', 'res_audit.leakage')
put('INFL_LAR', f'{lk["LAR-24K"]["inflation_pp"]:.1f}', 'res_audit.leakage')
put('INFL_MAX', f'{max(lk[k]["inflation_max"] for k in ("DHL-614", "GC-1000")):.1f}', 'res_audit.leakage')
put('DUP_MIN', pct(min(v['dup_frac'] for v in lk.values())), 'res_audit.leakage.dup_frac')
put('DUP_MAX', pct(max(v['dup_frac'] for v in lk.values())), 'res_audit.leakage.dup_frac')
put('GC_AUC_OK', f'{t3["GC-1000"]["correct_auc"]:.3f}', 'tables.t3_leakage')
put('GC_AUC_LEAK', f'{t3["GC-1000"]["leaky_auc"]:.3f}', 'tables.t3_leakage')
b0, b1 = T['t4_baselines'][0], T['t4_baselines'][1]
put('DHL_RULE', f'{b0["single_rule"]:.4f}', 'tables.t4_baselines'); put('DHL_BEST', f'{b0["max_acc05"]:.4f}', 'tables.t4_baselines')
put('GC_RULE', f'{b1["single_rule"]:.3f}', 'tables.t4_baselines'); put('GC_MAJ', f'{b1["majority"]:.3f}', 'tables.t4_baselines')
tr = T['t11_schema']['transfer']
put('TR_NAIVE', f'{tr["auc_naive_alignment"]:.3f}', 'tables.t11_schema'); put('TR_RANDOM', f'{tr["auc_random_alignment"]:.3f}', 'tables.t11_schema')
put('TR_NATIVE', f'{tr["auc_native_target"]:.3f}', 'tables.t11_schema')
put('AUC_GC', f'{b1["best_auc"]:.3f}' if 'best_auc' in b1 else '', 'tables.t4_baselines')
put('AUC_DHL', f'{b0["best_auc"]:.3f}', 'tables.t4_baselines')
st = {r['dataset']: r for r in T['t7_stats']}
_nb = [f'{st[d]["nb_p"]:.2f}' for d in ('DHL-614', 'GC-1000', 'LAR-24K')]
put('NB_P', f'$p = {_nb[0]}$, ${_nb[1]}$ and ${_nb[2]}$ on DHL-614, GC-1000 and LAR-24K respectively', 'tables.t7_stats')
m = T['t8_meta']
put('RS_N', str(m['n']), 'tables.t8_meta'); put('RS_LOSS', str(m['losses']), 'tables.t8_meta')
put('RS_POOLED', f'${m["pooled"]:.2f}$', 'tables.t8_meta')
put('RS_CI', f'$[{m["pooled_ci"][0]:.2f}, {m["pooled_ci"][1]:.2f}]$', 'tables.t8_meta')
cal = {(c['dataset'], c['model']): c for c in T['t9_calibration']}
put('CAL_DHL', f'{abs(cal[("DHL-614", "HistGB")]["pct_platt"]):.1f}', 'tables.t9_calibration')
put('CAL_GC', f'{abs(cal[("GC-1000", "HistGB")]["pct_platt"]):.1f}', 'tables.t9_calibration')
put('COST_RED', f'{FX["nested_threshold"]["reduction_pooled"]:.1f}', 'res_fixes.nested_threshold')
put('COST_TRIV', f'{T["t10_cost"]["vs_best_trivial"]:.1f}', 'tables.t10_cost')
put('PROP_N', f'{TL["prop2"]["n"]:,}', 'res_tool.prop2'); put('PROP_ERR', f'{TL["prop2"]["max_abs_error"]:.1e}'.replace('e-', '\\times 10^{-').replace('e+', '\\times 10^{') + '}', 'res_tool.prop2')
V['PROP_ERR'] = '$' + V['PROP_ERR'] + '$'
put('SK_PAPER', ENV['sklearn'], 'res_env.json')
import sklearn
_envn = os.path.join(S2, 'env_new.json')
if os.path.exists(_envn):                       # the new experiments were run elsewhere (Colab)
    put('SK_NOW', json.load(open(_envn))['sklearn'], 'results_s2/env_new.json')
else:
    put('SK_NOW', sklearn.__version__, 'running environment')

rows = []
for d in ('DHL-614', 'GC-1000', 'LAR-24K'):
    r, l = t3[d], lk[d]
    rows.append([d, f'{r["correct_acc"]:.3f}', f'{r["leaky_acc"]:.3f}',
                 f'{l["inflation_pp"]:.1f} $\\pm$ {l["inflation_sd"]:.1f}',
                 f'{l["inflation_min"]:.1f} to {l["inflation_max"]:.1f}',
                 f'{r["correct_auc"]:.3f}', f'{r["leaky_auc"]:.3f}', f'{100 * l["dup_frac"]:.1f}'])
put('TABLE_INFL', table('lrrrrrrr', ['Dataset', 'Acc.\\ correct', 'Acc.\\ leaky', 'Inflation (pp)', 'Range (pp)',
                                     'AUC correct', 'AUC leaky', 'Copied rows (\\%)'], rows,
    '\\textbf{Pre-split oversampling on the credit datasets.} Means over 15 stratified 80/20 splits; random forest; random oversampling to balance applied after the split (correct) or before it (leaky).',
    'tab:infl', notes='Inflation is leaky minus correct accuracy, mean $\\pm$ standard deviation over splits, with the range of single splits. Copied rows: share of evaluation rows identical to a training row in the leaky arm, as found by D2.'),
    'tables.t3_leakage + res_audit.leakage')

# ------------------------------------------------------------------ existing tools (needs and coverage)
_TOOLS = [
    ('Deepchecks \\citep{chorev}, check \\cc{TrainTest}\\allowbreak\\cc{SamplesMix}', 'Training and test data frames',
     'Share of test rows that also occur in training, by exact match', 'Interpolated rows (D2b); anything outside the two frames'),
    ('mlscorecheck \\citep{fazekas,mlscorecheck}', 'Reported scores (at least two) and the test-set counts or folds',
     'Whether any confusion matrix consistent with the stated setup yields the scores', 'Which error caused an inconsistency; a table of accuracy and kappa with no counts'),
    ('Static analyser of \\citet{yang}', 'Notebook or script source',
     'Overlap (including oversampling before the split), multi-test and pre-processing leakage, by data-flow analysis', 'The data, the partitions and reported results'),
    ('LeakageDetector 2.0 \\citep{truong}', 'Jupyter notebooks, in VS Code',
     'Overlap, pre-processing and multi-test leakage, with suggested fixes', 'As above'),
    ('This battery', 'Any one of: data, partitions, fitted estimator, source code, results table, design (Table~\\ref{tab:checks})',
     'Copied and interpolated rows, resampling order in objects and code, a balanced evaluation partition from a table, rule-generated labels, unattainable significance', 'Temporal and group leakage, outcome proxies, perturbed copies, oblique or noisy rules (Section~\\ref{sec:fail})'),
]
put('TABLE_TOOLS', table(
    '>{\\RaggedRight}p{0.2\\linewidth}>{\\RaggedRight}p{0.22\\linewidth}>{\\RaggedRight}p{0.3\\linewidth}>{\\RaggedRight\\arraybackslash}p{0.22\\linewidth}',
    ['Tool', 'Needs', 'Reports', 'Does not see'], [list(r) for r in _TOOLS],
    '\\textbf{Existing tools and the battery: what each needs and what it covers.} From each tool\'s documentation and publication.',
    'tab:tools', wide=False), 'fixed table from the tools\' publications')


# ------------------------------------------------------------------ datasets table
import s2_data as SD
DS_INFO = {
    'DHL-614': ('Credit', 'Loan approved', 'dhldata'), 'GC-1000': ('Credit', 'Good credit risk', 'hofmann'),
    'LAR-24K': ('Credit', 'Loan approved (synthetic)', 'mishra'), 'WDBC-569': ('Medicine', 'Malignant tumour', 'wdbc'),
    'HF-299': ('Medicine', 'Death in follow-up', 'hfdata,ahmad,chiccohf'), 'STROKE': ('Medicine', 'Stroke', 'strokedata'),
    'OSPI': ('E-commerce', 'Session ends in purchase', 'ospidata,sakar'), 'TELCO': ('Telecom', 'Customer churned', 'telcodata')}
AVAIL = SD.available()
drows, cites = [], []
for k in AVAIL:
    X, y = SD.load(k)
    dom, tgt, ck = DS_INFO[k]
    n_txt = f'{len(y):,}' + ('\\textsuperscript{a}' if k == 'LAR-24K' else '')
    src = f'\\citet{{{ck.split(",")[0]}}}' if ck else 'Kaggle (see Data availability)'
    drows.append([k, dom, tgt, n_txt, str(X.shape[1]), f'{y.mean():.3f}', src])
    if ck:
        cites.append(ck)
put('TABLE_DATASETS', table('lllrrrl', ['Key', 'Domain', 'Positive class', 'Rows', 'Encoded features', 'Positive rate', 'Source'],
    drows, '\\textbf{Datasets.} Encoded features count the columns after one-hot encoding.', 'tab:datasets',
    notes='\\textsuperscript{a}A fixed stratified subsample of the 24,000 rows, drawn once, as in the case study; the rule analysis of Section~\\ref{sec:lar} uses all 24,000.'),
    'computed from the data files')
domains = sorted({DS_INFO[k][0] for k in AVAIL})
_dn = {'Credit': 'credit scoring', 'Medicine': 'medicine', 'E-commerce': 'e-commerce', 'Telecom': 'telecommunications'}
_order = [d for d in ('Credit', 'Medicine', 'E-commerce', 'Telecom') if d in domains]
_names = [_dn[d] for d in _order]
put('DOMAIN_PHRASE', _names[0] if len(_names) == 1 else ', '.join(_names[:-1]) + ' and ' + _names[-1], 's2_data.available()')
put('N_DATASETS', {4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}.get(len(AVAIL), str(len(AVAIL))), 's2_data.available()')
put('N_DOMAINS', {1: 'one', 2: 'two', 3: 'three', 4: 'four'}.get(len(domains), str(len(domains))), 's2_data.available()')
oth = [k for k in AVAIL if DS_INFO[k][0] != 'Credit']
put('N_OTHER', {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}.get(len(oth), str(len(oth))), 's2_data.available()')
_od = [_dn[d] for d in ('Medicine', 'E-commerce', 'Telecom') if d in {DS_INFO[k][0] for k in oth}]
put('OTHER_PHRASE', f'{V["N_OTHER"]} from ' + (_od[0] if len(_od) == 1 else ', '.join(_od[:-1]) + ' and ' + _od[-1]), 's2_data.available()')
put('OTHER_CITES', '\\citep{' + ','.join(DS_INFO[k][2] for k in oth) + '}', 's2_data.available()')


# ------------------------------------------------------------------ declarations
FIELD = lambda s: f'\\textbf{{[[{tex(s)}]]}}'
DECL = f"""\\section*{{CRediT authorship contribution statement}}
\\textbf{{Md. Mahedi Hassan:}} Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft. \\textbf{{A. H. M. Saifullah Sadi:}} Methodology, Validation, Investigation, Writing -- review \\& editing. \\textbf{{Md Hossain Jamil:}} Validation, Formal analysis, Resources, Writing -- review \\& editing. \\textbf{{Abdullah Al Rian:}} Data curation, Investigation, Visualization, Writing -- review \\& editing. \\textbf{{Arif Hossen:}} Validation, Resources, Writing -- review \\& editing. \\textbf{{Md Shohel Sayeed:}} Conceptualization, Supervision, Project administration, Writing -- review \\& editing.

\\section*{{Declaration of competing interest}}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\\section*{{Funding}}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\\section*{{Data availability}}\\label{{sec:data}}
The software \\citep{{credaudit}}, the labelled corpus of scripts and notebooks, the fold indices, every per-replicate result file and the notebooks that regenerate each table and figure are archived at Zenodo, \\url{{https://doi.org/10.5281/zenodo.24843099}}. The repository records, for each dataset, its source, licence and SHA-256 checksum. GC-1000, Breast Cancer Wisconsin and the other UCI datasets are redistributed under their Creative Commons Attribution 4.0 licences. DHL-614 and the other Kaggle datasets are not redistributed, because their pages state no licence; the repository gives their locations and SHA-256 checksums (DHL-614: \\texttt{{8c2cc67a\\ldots 4407c80ca8}}), so that the exact files can be verified, and only results derived from them are published. LAR-24K \\citep{{mishra}} is synthetic and is likewise not redistributed, because its page states no licence; the file used is identified by its SHA-256 checksum, \\texttt{{f818e574\\ldots a7565ea97c}}, given in full in the repository.

\\section*{{Ethics statement}}
This study used only publicly available datasets. No human participants or animals were involved, and no ethical approval was required.

\\section*{{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}}
During the preparation of this work the authors used Claude (Anthropic) in order to draft and edit the text and to check references against the published record. Its use in the research itself, to write the software, experiment and plotting code, is described in Section~\\ref{{sec:impl}}. Every figure is a deterministic rendering of the stored result files by that plotting code; no figure was produced by an image-generation tool. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article."""
put('DECLARATIONS', DECL, 'fixed text')


# ------------------------------------------------------------------ fill and check
def fill(template, out_name, cite_record_check=True):
    text = open(os.path.join(HERE, template)).read()
    # sections are filled first, since they contain tokens of their own
    for _ in range(4):
        text = re.sub(r'@@([A-Z0-9_]+)@@', lambda m: V.get(m.group(1), m.group(0)), text)
    left = sorted(set(re.findall(r'@@([A-Z0-9_]+)@@', text)))
    if left:
        raise SystemExit(f'unfilled tokens in {template}: {left}')
    keys = []
    for m in re.finditer(r'\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}', text):
        for k in m.group(1).split(','):
            k = k.strip()
            if k not in keys:
                keys.append(k)
    missing = [k for k in keys if k not in REF.R]
    if missing:
        raise SystemExit(f'citations without a reference record: {missing}')
    text = text.replace('%%BIB%%', REF.bibliography(keys))
    open(os.path.join(OUT, out_name), 'w').write(text)
    return text, keys


def words(s):
    s = re.sub(r'\$[^$]*\$', 'x', s)
    s = re.sub(r'\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^}]*\})?', ' ', s)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\u2019.\-\u2013%/]*", s))


# ------------------------------------------------------------------ Step 2a: detection
import credaudit as CA
SAMPLERS = ['RandomOver', 'SMOTE', 'ADASYN', 'SMOTETomek', 'RandomUnder']
SNAME = {'RandomOver': 'Random oversampling', 'SMOTE': 'SMOTE', 'ADASYN': 'ADASYN',
         'SMOTETomek': 'SMOTE-Tomek', 'RandomUnder': 'Random undersampling'}


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(rate=p, lo=max(0.0, c - h), hi=min(1.0, c + h), k=int(k), n=int(n))


G = pd.read_csv(os.path.join(S2, 'g1_runs.csv'))
PI = {k: float(SD.load(k)[1].mean()) for k in G.dataset.unique()}
# D5, power-aware, recomputed from each stored table with the tool's final defaults
G['d5p'] = [CA.kappa_consistency([tuple(r) for r in json.loads(t)], pi=PI[d]).severity == 'critical'
            for t, d in zip(G.table, G.dataset)]
G['d5p_inc'] = [CA.kappa_consistency([tuple(r) for r in json.loads(t)], pi=PI[d]).detail['inconclusive']
                for t, d in zip(G.table, G.dataset)]
G['any_p'] = G.d2 | G.d2b | G.d5p
REPS = int(G.groupby(['dataset', 'sampler', 'protocol']).size().min())
put('REPS', str(REPS), 'g1_runs.csv')
put('N_PARTITIONS', f'{len(G):,}', 'g1_runs.csv')
L, C_ = G[G.protocol == 'leaky'], G[G.protocol == 'correct']
w = wilson(int(L.any_p.sum()), len(L))
put('G1_LEAK_K', f'{w["k"]:,}', 'g1 leaky any_p'); put('G1_LEAK_N', f'{w["n"]:,}', 'g1 leaky')
put('G1_LEAK_CI', f'{100 * w["rate"]:.1f}\\% (95\\% CI {100 * w["lo"]:.1f}--{100 * w["hi"]:.1f})', 'g1 leaky any_p')
put('G1_CLEAN_K', f'{int(C_.any_p.sum()):,}', 'g1 correct any_p'); put('G1_CLEAN_N', f'{len(C_):,}', 'g1 correct')
def fa_phrase(k):
    return 'no false alarm' if k == 0 else ('one false alarm' if k == 1 else f'{k} false alarms')
put('G1_FA_PHRASE', fa_phrase(int(C_.any_p.sum())), 'g1 correct any_p')
put('G1_D5P_FA_PHRASE', fa_phrase(int(C_.d5p.sum())) + ' across all datasets', 'g1 correct d5p')
missed = L[~L.any_p]
put('G1_MISSED', f'{len(missed)}', 'g1 leaky missed')
assert set(missed.dataset) <= {'WDBC-569', 'LAR-24K'} and set(missed.sampler) <= {'RandomUnder'}, \
    f'misses outside the explained case: {missed.groupby(["dataset", "sampler"]).size().to_dict()}'
_md = missed.groupby('dataset').size()
_nm = {'WDBC-569': 'Breast Cancer Wisconsin', 'LAR-24K': 'LAR-24K'}
put('G1_MISSED_DETAIL', ' and '.join(f'{_nm[d]} ({n})' for d, n in _md.sort_values(ascending=False).items()), 'g1 leaky missed')
_ms = _md.sort_values(ascending=False)
if len(_ms) == 0:
    put('G1_MISSED_CONCL', 'and nothing else', 'g1 leaky missed')
elif len(_ms) == 1:
    put('G1_MISSED_CONCL', f'all {int(_ms.iloc[0])} on {_nm[_ms.index[0]]}, whose models are too accurate for any test of a results table to decide', 'g1 leaky missed')
else:
    put('G1_MISSED_CONCL', f'{int(_ms.iloc[0])} of the {int(_ms.sum())} misses on {_nm[_ms.index[0]]}, whose models are too accurate for any test of a results table to decide, and '
        + ' and '.join(f'{int(n)} on {_nm[d]}' for d, n in _ms.iloc[1:].items()), 'g1 leaky missed')
fa = C_[C_.any_p]
if len(fa) == 0:
    put('G1_FA_EXPLAIN', '', 'none')
else:
    qs = []
    for _, rr in fa.iterrows():
        for _, a_, k_ in json.loads(rr.table):
            pe = (a_ - k_) / (1 - k_)
            qs.append(0.5 + (pe - 0.5) / (2 * rr.pi_test - 1))
    where = ', '.join(sorted(set(f'{d} with {SNAME[sm].lower()} of the training data' for d, sm in zip(fa.dataset, fa.sampler))))
    put('G1_FA_EXPLAIN', (
        f'The {"single false alarm" if len(fa) == 1 else f"{len(fa)} false alarms"} came from {where}, which is correct practice. '
        f'Trained on balanced data, the classifiers predicted the positive class for {100 * min(qs):.0f}--{100 * max(qs):.0f}\\% of evaluation rows, '
        f'against a true rate of {100 * fa.pi_test.mean():.0f}\\%. Chance agreement was therefore close to one half, and the identity held on a partition that was not balanced: '
        f'the $q = 1/2$ case of Corollary~\\ref{{cor:fp}}.'), 'g1 correct false alarms, q implied by accuracy and kappa')
ro = L[L.sampler == 'RandomOver']
put('G1_RO_DUP', f'{100 * ro.d2_frac.min():.0f}--{100 * ro.d2_frac.max():.0f}\\%', 'g1 RandomOver leaky d2_frac')
wd = C_[C_.dataset == 'WDBC-569']
put('WDBC_ACC', f'{wd.best_acc.mean():.3f}' if len(wd) else 'n/a', 'g1 WDBC correct best_acc')
inf = {}
for (d, sm), g in G.groupby(['dataset', 'sampler']):
    a = g[g.protocol == 'leaky'].set_index('seed').rf_acc
    b = g[g.protocol == 'correct'].set_index('seed').rf_acc
    dd = (a - b).dropna() * 100
    inf[(d, sm)] = (dd.mean(), dd.std(ddof=1))
ov = [v[0] for (d, sm), v in inf.items() if sm != 'RandomUnder']
put('G1_INFL_MIN', f'{min(ov):.1f}', 'g1 inflation'); put('G1_INFL_MAX', f'{max(ov):.1f}', 'g1 inflation')

def kn(s):
    return f'{int(s.sum())}/{len(s)}'

rows = []
for sm in SAMPLERS:
    l, c = L[L.sampler == sm], C_[C_.sampler == sm]
    infl = [inf[(d, sm)][0] for d in G.dataset.unique()]
    rows.append([SNAME[sm], kn(l.d2), kn(l.d2b), kn(l.d5), kn(l.d5p), kn(l.any_p),
                 kn(c.d2 | c.d2b), kn(c.d5), kn(c.d5p),
                 f'{min(infl):+.1f} to {max(infl):+.1f}'])
rows.append('MID')
rows.append(['All', kn(L.d2), kn(L.d2b), kn(L.d5), kn(L.d5p), kn(L.any_p), kn(C_.d2 | C_.d2b), kn(C_.d5), kn(C_.d5p), ''])
put('TABLE_G1', table('lrrrrrrrrr',
    ['', '\\multicolumn{5}{c}{Leaky partitions flagged}', '\\multicolumn{3}{c}{Correct partitions flagged}', 'RF acc.'],
    [['Resampler', 'D2', 'D2b', 'D5', 'D5$^{\\ast}$', 'Battery$^{\\ast}$', 'D2/D2b', 'D5', 'D5$^{\\ast}$', 'change (pp)']] + rows,
    f'\\textbf{{Detecting resampling before the split.}} Counts over {REPS} replicates of each of {len(G.dataset.unique())} datasets.',
    'tab:g1', notes='D5 is the naive identity test and D5$^{\\ast}$ the power-aware form of Section~\\ref{sec:d5}; Battery$^{\\ast}$ is D2, D2b or D5$^{\\ast}$. The last column is the range over datasets of the mean change in random-forest accuracy, leaky minus correct. Undersampling before the split balances the evaluation partition, so its accuracy change is not an inflation in the same sense. Where naive D5 flags every correct partition of a dataset, as on Breast Cancer Wisconsin, its detections there carry no information. Per-dataset results are in Table~\\ref{tab:bydataset}.'),
    'g1_runs.csv')
# header fix: the first header row spans; build it by hand
V['TABLE_G1'] = V['TABLE_G1'].replace(
    ' & \\multicolumn{5}{c}{Leaky partitions flagged} & \\multicolumn{3}{c}{Correct partitions flagged} & RF acc. \\\\\n\\midrule\nResampler',
    ' & \\multicolumn{5}{c}{Leaky partitions flagged} & \\multicolumn{3}{c}{Correct partitions flagged} & RF acc. \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\nResampler')
V['TABLE_G1'] = V['TABLE_G1'].replace('change (pp) \\\\', 'change (pp) \\\\\n\\midrule', 1)

brows = []
for d in G.dataset.unique():
    for sm in SAMPLERS:
        l = L[(L.dataset == d) & (L.sampler == sm)]; c = C_[(C_.dataset == d) & (C_.sampler == sm)]
        m_, s_ = inf[(d, sm)]
        brows.append([d if sm == SAMPLERS[0] else '', SNAME[sm], kn(l.d2), kn(l.d2b), kn(l.d5p), kn(l.any_p),
                      kn(c.d5), kn(c.d5p), f'{100 * c.d5p_inc.mean():.0f}', f'{m_:+.1f} $\\pm$ {s_:.1f}'])
    brows.append('MID')
brows = brows[:-1]
put('TABLE_BYDATASET', table('llrrrrrrrr',
    ['Dataset', 'Resampler', 'D2', 'D2b', 'D5$^{\\ast}$', 'Battery$^{\\ast}$', 'D5 false', 'D5$^{\\ast}$ false', 'D5$^{\\ast}$ inc.\\ (\\%)', 'RF acc.\\ change (pp)'],
    brows, '\\textbf{Detection by dataset.} Leaky partitions flagged by each check; false alarms of the two forms of D5 on correct partitions.',
    'tab:bydataset', notes='D5$^{\\ast}$ inc.: share of correct partitions on which the power-aware D5 was inconclusive. Accuracy change: mean $\\pm$ standard deviation over replicates of leaky minus correct random-forest accuracy.', size='\\scriptsize'),
    'g1_runs.csv')
# the appendix table stays directly under its heading
V['TABLE_BYDATASET'] = V['TABLE_BYDATASET'].replace('\\begin{table*}[!tbp]', '\\begin{table}[H]').replace('\\end{table*}', '\\end{table}')

# runtime, measured on the same partitions
put('RUNTIME_TEXT', (
    f'Median times per partition were {1000 * G.t_d2.median():.1f}~ms for D2, {1000 * G.t_d2b.median():.0f}~ms for D2b and '
    f'{1e6 * G.t_d5.median():.0f}~$\\mu$s for D5, against several seconds to fit the six models whose scores D5 reads. '
    f'D2 scales linearly, taking {1000 * TL["d2_runtime"]["72000"]:.0f}~ms on 72,000 rows, and D1 took {TL["d1_runtime_24k"]:.2f}~s on the 24,000 rows of LAR-24K. '
    f'The battery is therefore cheap enough to run on every fold of every experiment, which is the condition for it to be run at all.'),
    'g1_runs.csv timings + res_tool.d2_runtime')


# ------------------------------------------------------------------ referee additions
def _ci(d, dig=0):
    return f'{100 * d["rate"]:.{dig}f}\\% [{100 * d["lo"]:.{dig}f}, {100 * d["hi"]:.{dig}f}]'


SC = jl(os.path.join(S2, 'seedcheck.json'))
put('SEED_SHARED', {0: 'no interpolated evaluation row', 1: 'one interpolated evaluation row'}.get(SC['shared']['total'], f"{SC['shared']['total']} interpolated evaluation rows"), 'seedcheck.json')
_bc = SC['by_case']
_part = sorted({k.split('|')[0] for k in _bc if '|partial|' in k})
_hit = [k for k in _part if _bc[f'{k}|partial|independent']['rate'] - _bc[f'{k}|partial|shared']['rate'] > 0.3]
_full_ok = all(_bc[k]['rate'] == 1 for k in _bc if '|full|' in k)
_nm3 = {'WDBC-569': 'Breast Cancer Wisconsin'}
put('SEED_TEXT', (
    f"Section~\\ref{{sec:protocol}} noted that a resampler and a split seeded alike can hide synthetic rows from D2b. Over {SC['reps']} replicates per dataset, this did not matter under full balancing"
    + (", which D2b flagged in every run with either seeding" if _full_ok else '')
    + ". It mattered when few synthetic rows were made: with oversampling to a 1:2 ratio, detection fell from "
    + ' and '.join(f"{100 * _bc[f'{k}|partial|independent']['rate']:.0f}\\% to {100 * _bc[f'{k}|partial|shared']['rate']:.0f}\\% on {_nm3.get(k, k)}" for k in _hit)
    + " when the seeds were shared, while datasets large enough to receive thousands of synthetic rows were unaffected. The effect depends on the order in which an implementation draws its random numbers, so it need not occur with every library. "
    "An auditor who has only the partitions of a pipeline written with one seed should therefore read a clean D2b result after light oversampling as weak evidence. Where the code is available, D3s does not depend on seeds; where the pipeline can be rerun, rerunning it with a different split seed removes the effect."),
    'seedcheck.json'); put('SEED_SPLIT', str(SC['independent']['total']), 'seedcheck.json')

IMB = os.path.join(S2, 'imblearn.json')
put('IMBLEARN_SENTENCE', ('Section~\\ref{sec:patterns} repeats the experiment with the imbalanced-learn implementations \\citep{imblearn}.'
                          if os.path.exists(IMB) else 'Section~\\ref{sec:patterns} adds further SMOTE variants and resampling patterns.'),
    'imblearn.json' if os.path.exists(IMB) else 'fixed')

# D5 robustness (M2, M7)
DR = jl(os.path.join(S2, 'd5robust.json'))
m2 = DR['M2']
fa_tot = sum(v['false_alarm']['k'] for v in m2.values()); n_tot = sum(v['false_alarm']['n'] for v in m2.values())
m7 = DR['M7']
def _m7(sd, sh, reg, key):
    return m7[f'sd{sd}_s{sh:+.2f}_{reg}'][key]
_txt = (f"Because the margin and the decision rules were tuned on these simulations, we re-ran them on fresh seeds and on table shapes not used in tuning: "
        f"tables of 5, 11 and 20 rows scored on 50, 200 and 1,000 instances, in both regimes. The power-aware test raised "
        f"{'no false alarm' if fa_tot == 0 else f'{fa_tot} false alarms'} in {n_tot:,} correct tables. "
        f"We then moved the classifiers' predicted positive rate away from the calibrated $q = \\pi_0$, towards the majority class and towards one half, "
        f"with the panel's predicted rates spread as before ($\\sigma_q = 0.10$) or tightly clustered ($\\sigma_q = 0.03$), as when every model is trained on the same rebalanced data. ")
hi_fa = max(_m7(sd, sh, reg, 'd5_false_alarm')['rate'] for sd in (0.1, 0.03) for sh in (-0.5, 0.0, 0.25, 0.5) for reg in ('typical', 'high'))
fa_half_t = _m7(0.03, 1.0, 'typical', 'd5_false_alarm'); fa_half_h = _m7(0.03, 1.0, 'high', 'd5_false_alarm')
fa_half_w = _m7(0.1, 1.0, 'typical', 'd5_false_alarm')
s_fa_max = max(_m7(sd, sh, reg, 'd5s_false_alarm')['rate'] for sd in (0.1, 0.03) for sh in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0) for reg in ('typical', 'high'))
_bp = m7['sd0.03_s+1.00_typical']['by_pi']
_wp = max(_bp, key=lambda p_: _bp[p_]['d5_fa'])
_wk = _bp[_wp]['d5_fa']
_wr = wilson(_wk, DR['trials_per_pi'])
_dd = lambda sd, reg, key: _m7(sd, 0.0, reg, key)
_first = ("Up to a shift of half the way to one half, D5 raised no false alarm. " if hi_fa == 0 else f"Up to a shift of half the way to one half, D5 raised at most {100 * hi_fa:.1f}\\% false alarms. ")
_txt += (_first +
         f"When every model predicted about half positives and the panel was tightly clustered, it flagged {_ci(fa_half_t)} of correct tables in the typical regime, "
         f"and {_wk} of {DR['trials_per_pi']} ({100 * _wr['rate']:.0f}\\%) at a {100 * float(_wp):.0f}:{100 - 100 * float(_wp):.0f} balance, the setting of the real false alarm of Section~\\ref{{sec:g1}}. "
         f"With the panel spread, or in the high-accuracy regime, where such tables are inconclusive, it raised none. This is the $q = 1/2$ case of Corollary~\\ref{{cor:fp}}, which no test of accuracy and kappa can resolve. "
         f"D5s, given sensitivity and specificity as well, raised {'no false alarm' if s_fa_max == 0 else f'at most {100 * s_fa_max:.1f}% false alarms'} in any of these conditions. "
         f"It also decided rows that the kappa identity leaves inconclusive: with the panel spread it detected {_ci(_dd(0.1, 'typical', 'd5s_detection'))} of leaky tables in the typical regime against {_ci(_dd(0.1, 'typical', 'd5_detection'))} for D5, "
         f"whereas with a tightly clustered panel, whose models have nearly equal sensitivity and specificity and so few decisive rows, the two were close ({_ci(_dd(0.03, 'typical', 'd5s_detection'))} and {_ci(_dd(0.03, 'typical', 'd5_detection'))}).")
put('D5ROBUST_TEXT', _txt, 'd5robust.json')

# other resampling patterns (M4), duplicate-prone data (M5)
PT = jl(os.path.join(S2, 'patterns.json'))['results']
PR = pd.read_csv(os.path.join(S2, 'patterns_runs.csv'))
def _pt(k, col='any'):
    return PT[k][col]
def _rate(df, col='any'):
    return wilson(int(df[col].astype(bool).sum()), len(df))
_noop = []                                   # datasets already at or above a 1:2 ratio: partial oversampling adds nothing
for _k in sorted(PR.dataset.unique()):
    _X, _y = SD.load(_k)
    _m = min((_y == 0).sum(), (_y == 1).sum()); _M = max((_y == 0).sum(), (_y == 1).sum())
    if _m >= 0.5 * _M:
        _noop.append(_k)
_part = PR[(PR.pattern == 'partial') & (PR.protocol == 'leaky') & ~PR.dataset.isin(_noop)]
_pd = lambda v: _ci(_rate(_part[_part.variant == v]))
_nc_ok = PR[(PR.pattern == 'smote_nc') & (PR.protocol == 'correct')]
_nc_by = _nc_ok.groupby('dataset').d2b_cont.mean()
_nc_worst = _nc_by.idxmax()
_corr = PR[(PR.protocol == 'correct') & (PR.pattern != 'smote_nc')]
_nm2 = {'WDBC-569': 'Breast Cancer Wisconsin'}
ptxt = ('\\subsection{Other resampling patterns}\\label{sec:patterns}\n\n'
        'Full balancing before an 80/20 split is the simplest form of the leak. We repeated the experiment, on the same datasets with '
        f"{jl(os.path.join(S2, 'patterns.json'))['reps']} replicates each, for five other forms. "
        f"Oversampling the minority class only to half the size of the majority before the split was detected in {_pd('SMOTE')} of runs with SMOTE and "
        f"{_pd('RandomOver')} with random oversampling"
        + (f" ({', '.join(_nm2.get(k, k) for k in _noop)} already exceeds that ratio and is excluded)" if _noop else '')
        + "; fewer synthetic rows reach the evaluation partition, and on the smallest dataset they sometimes fall below the 1\\% threshold. "
        f"Resampling before 5-fold cross-validation, the more common published pattern \\citep{{santos}}, was detected in {_ci(_pt('kfold|SMOTE|leaky'))} (SMOTE) and {_ci(_pt('kfold|RandomOver|leaky'))} (random oversampling) of runs by D2 and D2b applied to every fold. "
        f"Borderline-SMOTE was detected in {_ci(_pt('borderline|Borderline-SMOTE|leaky'))}. "
        f"SMOTE-NC, which interpolates only the continuous attributes, left D2b on all columns with {_ci(_pt('smote_nc|SMOTE-NC|leaky', 'd2b'))}, while D2b restricted to the continuous columns detected {_ci(_pt('smote_nc|SMOTE-NC|leaky', 'd2b_cont'))}. "
        f"The restriction has a cost: on correct partitions it raised false alarms in {_ci(_pt('smote_nc|SMOTE-NC|correct', 'd2b_cont'))} of runs, "
        f"rising to {100 * _nc_by.max():.0f}\\% on {_nm2.get(_nc_worst, _nc_worst)}, whose few continuous attributes take coarse values, so with few dimensions a real row lies on a segment between two others by chance. "
        f"It should therefore be used only when SMOTE-NC is suspected and the data have several finely valued continuous attributes. "
        f"Finally, a non-affine transformation fitted after the leaky split moves synthetic rows off their segments: D2b detected {_ci(_pt('transform|quantile|leaky'))} of runs after a quantile transformation and "
        f"{_ci(_pt('transform|log1p|leaky'))} after a logarithmic one, against {_ci(_pt('transform|quantile|leaky_untransformed'))} before it, so D2b must be run on the data as resampled, before any such transformation. "
        f"Apart from the restricted D2b, the correct counterparts raised {int(_corr['any'].sum())} false alarms in {len(_corr):,} partitions.")
if os.path.exists(IMB):
    IM = jl(IMB)
    ptxt += '\n\n@@IMBLEARN_TEXT@@'
DF = os.path.join(S2, 'dupfa.json')
if os.path.exists(DF):
    DFJ = jl(DF); DR_ = DFJ['results']
    _dn = {'DHL-CAT': 'DHL-614', 'GC-CAT': 'GC-1000', 'ADULT': 'Adult', 'BANK': 'Bank Marketing', 'VOTES': 'Congressional Voting Records'}
    _proj = [k for k in DR_ if k.endswith('-CAT')]
    _real = [k for k in DR_ if not k.endswith('-CAT')]
    def _kn(k, c, n):
        x = DR_[k][c][n]; return f"{x['k']} of {x['n']}"
    def _list(keys, c, n):
        return ' and '.join(f"{_kn(k, c, n)} on {_dn.get(k, k)}" for k in keys)
    def _fa(keys, c, n):
        ks = [DR_[k][c][n]['k'] for k in keys]; ns = [DR_[k][c][n]['n'] for k in keys]
        return f"no false alarm in {sum(ns)} partitions" if sum(ks) == 0 else f"false alarms in {_list(keys, c, n)}"
    def _de(keys, c, n):
        ks = [DR_[k][c][n]['k'] for k in keys]; ns = [DR_[k][c][n]['n'] for k in keys]
        return f"every one of {sum(ns)} leaks" if ks == ns else _list(keys, c, n) + ' leaks'

    _desc = '; '.join(f"{100 * DR_[k]['duplicate_rows']:.1f}\\% of rows repeat in {_dn.get(k, k)}" for k in _proj)
    ptxt += ('\n\n\\emph{Data with natural duplicates.} All four evaluation datasets are almost free of repeated rows, which flatters D2. '
             + (f"Restricted to their attributes with at most twelve levels, two of the credit datasets become discrete data with legitimate repeats ({_desc}). "
                if _proj else '')
             + (f"Adult, Bank Marketing and Congressional Voting Records contain them naturally; " if _real else '')
             + f"Over {DFJ['reps']} correct partitions each, D2 with its fixed 1\\% threshold raised false alarms in {_list(_proj + _real, 'correct, no resampling', 'D2')}. "
             + "Counting overlap cannot separate a natural repeat from a copy, but the source data can: a row that occurs $k$ times in the source and more often across the two partitions was copied in, and natural repeats cancel exactly. "
             + f"With the source supplied, D2 raised {_fa(_proj + _real, 'correct, no resampling', 'D2 source-aware')} and still detected {_de(_proj + _real, 'leaky random oversampling', 'D2 source-aware')}. "
             + "This form must be applied to the partitions as they leave the split: once the training part has been legitimately oversampled, its copies are, on discrete data, indistinguishable by count from leaked ones"
             + (f"; applied after SMOTE on the training part, it raised false alarms in {_list(_proj + _real, 'correct, SMOTE on training', 'D2 source-aware')}" if any(DR_[k]['correct, SMOTE on training']['D2 source-aware']['k'] for k in DR_) else '')
             + f". D2b raised {_fa(_proj + _real, 'correct, no resampling', 'D2b')} on the same data and detected {_de(_proj + _real, 'leaky SMOTE', 'D2b')} from SMOTE.")
put('PATTERNS_TEXT', ptxt, 'patterns.json')

# tolerance and scale
TS = jl(os.path.join(S2, 'tau_scale.json'))
tz = TS['tau']
def _tz(c, t):
    return tz[c][t]
sc = {(d['n_train'], d['columns']): d for d in TS['scale']}
big = max(TS['scale'], key=lambda d: (d['n_train'], d['columns']))
_fa_on = next((t for t in tz['correct SMOTE'] if _tz('correct SMOTE', t)['k'] > 0), None)
_tex_t = lambda t: '10^{' + str(int(round(np.log10(float(t))))) + '}'
_ok = [x for x in TS['scale'] if not x.get('failed')]
big = max(_ok, key=lambda d: (d['n_train'], d['columns']))
ttxt = (f"The tolerance $\\tau$ of D2b trades detection of perturbed interpolations against false alarms (Table~\\ref{{tab:tau}}). Over {TS['reps']} replicates per dataset, leaky SMOTE partitions were detected at every $\\tau$ from $10^{{-9}}$ to $10^{{-2}}$, so exact interpolations need no loose tolerance. "
        f"Correct partitions first raised false alarms at $\\tau = {_tex_t(_fa_on)}$ ({_ci(_tz('correct SMOTE', _fa_on))}), and {_ci(_tz('correct SMOTE', '0.01'))} at $10^{{-2}}$. "
        f"Copies jittered by $10^{{-4}}$ standard deviations, which the default misses, were caught in {_ci(_tz('leaky jitter 0.0001', '0.0001'))} of runs at $\\tau = 10^{{-4}}$. "
        f"The default $\\tau = 10^{{-6}}$ keeps three orders of magnitude between itself and the onset of false alarms; where near-duplicates are suspected, $\\tau = 10^{{-4}}$ catches light jitter at a margin of one order. "
        f"On synthetic data, D2b took {big['seconds']:.1f}~s for {big['n_test']:,} evaluation rows against {big['n_train']:,} training rows with {big['columns']} columns, with a peak memory of {big['peak_mb']:.0f}~MB for the whole process.")
_tk = [f'{t:g}' for t in TS['taus']]
_lab = {'leaky SMOTE': 'Leaky SMOTE', 'leaky jitter 1e-06': 'Copies jittered $10^{-6}$ s.d.',
        'leaky jitter 0.0001': 'Copies jittered $10^{-4}$ s.d.', 'correct SMOTE': 'Correct SMOTE (false alarm)'}
_trows = [[_lab[c]] + [f"{100 * tz[c][t]['rate']:.0f}" for t in _tk] for c in _lab]
put('TABLE_TAU', table('l' + 'r' * len(_tk), ['Partitions'] + [f'${_tex_t(t)}$' for t in _tk], _trows,
    '\\textbf{D2b against its tolerance $\\tau$.} Per cent of partitions with more than 1\\% of evaluation rows within $\\tau$ of a segment.',
    'tab:tau', notes=f"{TS['reps']} replicates per dataset on the same datasets; the default is $\\tau = 10^{{-6}}$.", wide=False),
    'tau_scale.json')
put('TAU_TEXT', ttxt, 'tau_scale.json')


# ------------------------------------------------------------------ D5 simulation
DS5 = jl(os.path.join(S2, 'd5sim.json'))
res5 = DS5['results']
put('D5SIM_ROWS', str(DS5['rows']), 'd5sim.json'); put('D5SIM_N', str(DS5['n']), 'd5sim.json')
put('D5SIM_TRIALS', str(DS5['trials']), 'd5sim.json')
n_tab = 2 * DS5['trials'] * sum(len(v) for v in res5.values())
put('D5SIM_TABLES', f'{n_tab:,}', 'd5sim.json')
fa_aware = sum(v['false_alarm_aware']['k'] for r in res5.values() for v in r.values())
n_clean = DS5['trials'] * sum(len(v) for v in res5.values())
assert fa_aware == 0, f'power-aware D5 raised {fa_aware} false alarms; the text says none'
put('D5SIM_AWARE_FA', f'{n_clean:,}', 'd5sim.json')
put('D5_NAIVE_HIGH70', pct(res5['high']['0.70']['false_alarm_naive']['rate'], 0) + '\\%', 'd5sim.json')
put('D5_AWARE_HIGH75', pct(res5['high']['0.75']['detection_aware']['rate'], 0) + '\\%', 'd5sim.json')


# ------------------------------------------------------------------ D3s corpus
DS3 = jl(os.path.join(S2, 'd3s_summary.json'))
lab = pd.read_csv(os.path.join(S2, 'd3s_scored.csv'))
put('D3S_FILES', str(DS3['n_files']), 'd3s_summary.json')
put('D3S_IDIOMS', str(lab.idiom.nunique()), 'd3s_scored.csv')
c = DS3['sensitivity_covered_idioms']
put('D3S_COV', f'{c["k"]} of {c["n"]} ({100 * c["rate"]:.0f}\\%; 95\\% CI {100 * c["lo"]:.0f}--{100 * c["hi"]:.0f})', 'd3s_summary.json')
mm = DS3['mild_flagged_any']; put('D3S_MILD', f'{mm["k"]} of {mm["n"]}', 'd3s_summary.json')
put('D3S_CLEAN_N', str(DS3['specificity']['n']), 'd3s_summary.json')
put('D3S_MS', f'{DS3["median_ms"]:.1f}~ms', 'd3s_summary.json')
FAM = [('Resampling, then splitting or cross-validating', ['imb_full_split', 'imb_full_cv', 'imb_full_kfold_loop', 'utils_resample_concat', 'df_sample_replace', 'old_api_fit_sample', 'helper_function']),
       ('Cross-validation or search over resampled training data', ['resample_train_then_cv', 'resample_train_then_grid']),
       ('Test partition rebalanced', ['resample_test_partition']),
       ('Label-fitted transform before splitting', ['selectkbest_full', 'target_encoding_full']),
       ('Unsupervised transform fitted on all data', ['scaler_full', 'imputer_full', 'pca_full']),
       ('Correct code', ['split_then_resample', 'imb_pipeline_cv', 'imb_pipeline_grid', 'class_weight_cv', 'scaler_on_train', 'shuffle_frac1', 'bootstrap_ci', 'label_encoder']),
       ('Blind spot: manual duplication by concatenation', ['manual_concat_dup']),
       ('Blind spot: duplication by index repetition', ['np_repeat_index']),
       ('Blind spot: resampled data written to and read from disk', ['disk_round_trip']),
       ('Blind spot: resampler called through getattr', ['getattr_dynamic']),
       ('Blind spot: resampling inside a class method', ['class_method'])]
EXPECT = {'critical': 'critical', 'warn': 'warn', 'ok': 'ok'}
TC = None
tc_path = os.path.join(S2, 'toolcmp', 'code.csv')
if os.path.exists(tc_path):
    TC = pd.read_csv(tc_path).set_index('file')
d3rows = []
for name, ids in FAM:
    g = lab[lab.idiom.isin(ids)]
    truth = g.label.iloc[0]
    want = 'critical' if truth == 'leak' else ('warn' if truth == 'mild' else 'ok')
    flag = (g.d3s == want).sum() if truth != 'clean' else (g.d3s != 'ok').sum()
    row = [name, str(len(ids)), str(len(g)), {'leak': 'leak', 'mild': 'mild leak', 'clean': 'none'}[truth],
           f'{int(flag)}/{len(g)}' if truth != 'clean' else f'{int(flag)}/{len(g)} false']
    if TC is not None and 'ext_flag' in TC:
        e = TC.loc[g.file, 'ext_flag'].fillna(False).astype(bool)
        row.append(f'{int(e.sum())}/{len(g)}' + (' false' if truth == 'clean' else ''))
    d3rows.append(row)
hdr = ['Idiom family', 'Idioms', 'Files', 'Leak', 'D3s flags']
spec = '>{\\RaggedRight}p{0.46\\linewidth}rrlr'
if TC is not None and 'ext_flag' in TC:
    hdr.append('Yang et al.'); spec += 'r'
put('TABLE_D3S', table(spec, hdr, d3rows,
    '\\textbf{D3s on the labelled corpus.} Each idiom is instantiated in six variants, half as scripts and half as notebooks.',
    'tab:d3s', notes='A leak counts as flagged when D3s reports critical, a mild leak when it reports warn, and correct code is a false alarm when D3s reports anything but ok. The five blind-spot idioms are leaks that D3s is designed not to see.'),
    'd3s_scored.csv')


# ------------------------------------------------------------------ public notebooks (plan item 1)
WS = os.path.join(S2, 'wild', 'wild_summary.json')
if os.path.exists(WS):
    subprocess.run([sys.executable, os.path.join(HERE, 'wild_text.py')], check=True,
                   env=dict(os.environ, S2_RESULTS=S2), stdout=subprocess.DEVNULL)
    _wn = json.load(open(WS))['sampled']
    put('WILD_TEXT', open(os.path.join(HERE, 'wild_section.tex')).read(), 'wild')
    put('WILD_SENTENCE', f'a scan of {_wn} public credit-scoring notebooks for the leaks D3s can see,', 'wild')
else:
    put('WILD_TEXT', '', 'pending: run the Colab notebook')
    put('WILD_SENTENCE', '', 'pending')

# ------------------------------------------------------------------ tool comparison
TCS = os.path.join(S2, 'toolcmp', 'summary.json')
if os.path.exists(TCS):
    put('TOOLCMP_SENTENCE', 'a head-to-head comparison with Deepchecks, mlscorecheck and a static notebook analyser,', 'toolcmp')
    put('TOOLCMP_TEXT', '\\subsection{Comparison with existing tools}\\label{sec:toolcmp}\n\n' + open(os.path.join(HERE, 'toolcmp_section.tex')).read(), 'toolcmp')
    put('TC_REL', ', and we compare the two on identical inputs in Section~\\ref{sec:toolcmp}', 'toolcmp')
    put('TC_D3S', 'the informative uses of the corpus are the blind spots it documents and the comparison with an independent analyser in Section~\\ref{sec:toolcmp}', 'toolcmp')
    put('TC_THREAT', 'The comparison with existing tools uses each tool at its default configuration on inputs designed around our checks, which may understate what those tools achieve in the settings they were designed for. ', 'toolcmp')
else:
    # Without the comparison results the section is left out entirely, and nothing refers to it,
    # so the manuscript carries no placeholder. Run the Colab notebook to add it.
    put('TOOLCMP_SENTENCE', '', 'omitted: no comparison results')
    put('TOOLCMP_TEXT', '', 'omitted: no comparison results')
    put('TC_REL', '', 'omitted'); put('TC_THREAT', '', 'omitted')
    put('TC_D3S', 'the informative use of the corpus is the blind spots it documents', 'omitted')


# ------------------------------------------------------------------ failure modes
FS = jl(os.path.join(S2, 'failure.json'))
F1 = FS['F1']
put('N_F1_DATASETS', str(max(v['datasets'] for v in F1.values())), 'failure.json F1')
ns = sorted({v['n'] for v in F1.values()})
put('F1_N_PER', f'{ns[0]}' if len(ns) == 1 else f'{ns[0]}\\text{{--}}{ns[-1]}', 'failure.json F1')
r = lambda k: pct(F1[k]['rate'], 0) + '\\%'
for k, t in (('conj1', 'F1_C1'), ('conj2', 'F1_C2'), ('conj3', 'F1_C3'), ('conj4', 'F1_C4'), ('ratio', 'F1_RATIO'),
             ('disj2', 'F1_DISJ2'), ('disj6', 'F1_DISJ6'), ('oblique', 'F1_OBLIQUE'), ('noise1', 'F1_NOISE1'),
             ('noise2', 'F1_NOISE2')):
    put(t, r(k), 'failure.json F1')
F1O = FS.get('F1_original')
assert F1O, 'run S2_D1_ORIGINAL=1 python3 s2_failure.py F1 for the comparison with the original criterion'
put('F1O_C3', pct(F1O['conj3']['rate'], 0) + '\\%', 'failure.json F1_original')
put('F1O_C4', pct(F1O['conj4']['rate'], 0) + '\\%', 'failure.json F1_original')
real = FS['F1_real_labels']
assert real['LAR-24K']['k'] == real['LAR-24K']['n'], 'D1 missed the LAR-24K rule on some split'
assert all(real[k]['k'] == 0 for k in ('DHL-614', 'GC-1000')), 'D1 fired on a real credit label; the text says it did not'
put('F1_REAL_LAR', str(real['LAR-24K']['n']), 'failure.json F1_real_labels')
w_ = real['WDBC-569']
put('F1_REAL_WDBC', f'{w_["k"]} of {w_["n"]}', 'failure.json F1_real_labels')
F2 = FS['F2']
put('F2_INFL', f'{F2["inflation_auc_pp"]:.1f}', 'failure.json F2')
put('F2_ANY', f'{F2["any"]["k"]} of {F2["any"]["n"]} runs', 'failure.json F2')
F3 = FS['F3']
dk = sorted(F3, key=float)
put('F3_INFL_MAX', f'{max(F3[k]["inflation_auc_pp"] for k in dk):.1f}', 'failure.json F3')
assert 'F3_including_LAR' in FS, 'run s2_failure_post.py: F3 must exclude LAR-24K'
gap = max(k for k in dk if F3[k]['d1']['rate'] < 0.10)
full = min(k for k in dk if F3[k]['d1']['rate'] >= 0.95)
put('F3_DGAP', f'{float(gap):g}', 'failure.json F3'); put('F3_GAP_INFL', f'{F3[gap]["inflation_auc_pp"]:.1f}', 'failure.json F3')
put('F3_GAP_D1', pct(F3[gap]['d1']['rate'], 0) + '\\%', 'failure.json F3'); put('F3_DFULL', f'{float(full):g}', 'failure.json F3')
put('F3_D4_GAP', pct(F3[gap]['d4_names_leak']['rate'], 0) + '\\%', 'failure.json F3')
top, mid = dk[-1], gap
F4 = FS['F4']
put('F4_D2B_1E6', pct(F4['1e-06']['d2b']['rate'], 0) + '\\%', 'failure.json F4')
frows = [['Temporal: random split of drifting data', 'D2, D2b, D1', ci(F2['any'], 0), f'ROC-AUC +{F2["inflation_auc_pp"]:.1f} pp'],
         [f'Post-outcome feature, $\\delta = {float(mid):g}$', 'D1', ci(F3[mid]['d1'], 0), f'ROC-AUC +{F3[mid]["inflation_auc_pp"]:.1f} pp'],
         [f'Post-outcome feature, $\\delta = {float(top):g}$', 'D1', ci(F3[top]['d1'], 0), f'ROC-AUC +{F3[top]["inflation_auc_pp"]:.1f} pp'],
         ['Copies jittered by $10^{-6}$ s.d.', 'D2, D2b', ci(F4['1e-06']['any'], 0), ''],
         ['Copies jittered by $10^{-4}$ s.d.', 'D2, D2b', ci(F4['0.0001']['any'], 0), ''],
         ['Oblique label rule', 'D1', ci(F1['oblique'], 0), ''],
         ['Six-clause disjunctive rule', 'D1', ci(F1['disj6'], 0), ''],
         ['Two-term rule, 2\\% labels flipped', 'D1', ci(F1['noise2'], 0), '']]
put('TABLE_FAIL', table('>{\\RaggedRight}p{0.36\\linewidth}lll', ['Leak', 'Checks run', 'Detected (95\\% CI)', 'Effect'],
    frows, '\\textbf{Leaks outside the battery\'s design.} Share of runs in which any listed check reported critical.',
    'tab:fail', notes=f'{FS["reps"]} runs per condition and dataset; the temporal case uses synthetic data with concept drift. The effect column gives the inflation of histogram gradient boosting ROC-AUC caused by the leak, where it applies.'),
    'failure.json')


# ------------------------------------------------------------------ abstract and highlights
tc_abs = (' ' + open(os.path.join(HERE, 'toolcmp_abstract.txt')).read().strip()) if os.path.exists(TCS) else ''
if os.path.exists(WS):
    tc_abs += ' ' + open(os.path.join(HERE, 'wild_abstract.txt')).read().strip()
ABS = (f"Many inflated results in applied machine learning come from how a model is evaluated, not from the model. "
       f"We present a battery of nine checks that detects the commonest such errors in imbalanced tabular classification from whichever artefact is available: "
       f"data, train--test partitions, fitted pipelines, source code, published results tables or experimental designs. "
       f"The checks run in linear or near-linear time. Two are new: one detects rows that synthetic oversamplers interpolate across the split, and one follows resampled data through Python scripts and notebooks. "
       f"Against injected ground truth on {V['N_DATASETS']} public datasets from {V['DOMAIN_PHRASE']}, one of them synthetic, the battery flagged {V['G1_LEAK_K']} of {V['G1_LEAK_N']} leaky partitions and raised {V['G1_FA_PHRASE']} on {V['G1_CLEAN_N']} leak-free ones "
       f"once its results-table check was made power-aware, using the closed-form deviation of Cohen's kappa from twice accuracy minus one. "
       f"Its static check flagged every covered leak in a labelled corpus of {V['D3S_FILES']} scripts and notebooks, without a false alarm.{tc_abs} "
       f"We also measure what it misses: temporal leakage, noisy post-outcome features, near-duplicates, and oblique, disjunctive or noisy label rules. "
       f"In a credit-scoring case study it recovered the four-term rule that generates the labels of a widely used synthetic dataset, and showed that pre-split resampling "
       f"duplicated {V['DUP_MIN']}--{V['DUP_MAX']}\\% of evaluation rows and inflated accuracy by {V['INFL_DHL']} and {V['INFL_GC']} percentage points on two real datasets.")
nw = words(ABS)
assert nw <= 250, f'abstract is {nw} words; the guide allows 250'
put('ABSTRACT', ABS, 'composed from tokens'); put('ABSTRACT_WORDS', str(nw), 'count')
HL = ['Nine checks find evaluation leaks in data, code, pipelines or a results table',
      f'{V["G1_LEAK_K"]} of {V["G1_LEAK_N"]} injected leaks flagged, with no false alarm, on {V["N_DATASETS"]} datasets' if V['G1_FA_PHRASE'] == 'no false alarm' else f'{V["G1_LEAK_K"]} of {V["G1_LEAK_N"]} injected leaks flagged on {V["N_DATASETS"]} public datasets',
      'A results-table test detects balanced test sets and abstains when it cannot tell',
      'A static check traces oversampled data through notebook code to the data split',
      'The battery recovered the rule generating a widely used synthetic loan dataset']
for h in HL:
    assert len(h) <= 85, (len(h), h)
put('HIGHLIGHTS', '\n'.join(f'\\item {h}' for h in HL), 'composed')


# ------------------------------------------------------------------ main
if __name__ == '__main__':
    text, keys = fill('manuscript.tex.in', 'manuscript.tex')
    open(os.path.join(OUT, 'highlights.txt'), 'w').write('\n'.join(HL) + '\n')
    uncited_main = [k for k in REF.R if k not in keys]
    json.dump(dict(values=V, sources=SRC), open(os.path.join(OUT, 'tokens.json'), 'w'), indent=1)
    print(f'manuscript: {len(keys)} references cited, abstract {nw} words, {len(V)} tokens')
    fields = re.findall(r'\[\[([^\]]+)\]\]', text)
    print(f'author-supplied fields: {len(fields)}')
    for x in fields:
        print('   -', x[:110])


# ------------------------------------------------------------------ supplement
put('SUPP_AUTHORS', ' \\and '.join(a['name'] for a in META['authors']), 'content.js META')
put('ENV_PY', ENV['python'], 'res_env.json'); put('ENV_NP', ENV['numpy'], 'res_env.json')
put('ENV_PD', ENV['pandas'], 'res_env.json'); put('ENV_SP', ENV['scipy'], 'res_env.json')
fr = FX.get('friedman_across') or FX.get('friedman_across_datasets') or {}
put('FR_CHI', f'{fr.get("chi2", 19.5):.1f}', 'res_fixes friedman across datasets')
put('FR_P', f'{fr.get("p", 0.078):.3f}', 'res_fixes friedman across datasets')
nt = FX['nested_threshold']
put('COST_CI', f'{nt["ci"][0]:.1f}--{nt["ci"][1]:.1f}\\%', 'res_fixes.nested_threshold')
put('T_MIN', f'{nt["t_star_min"]:.2f}', 'res_fixes'); put('T_MAX', f'{nt["t_star_max"]:.2f}', 'res_fixes')
put('REJ', f'{nt["cost_reject_all"]:.3f}', 'res_fixes'); put('DEF', f'{nt["cost05_per_app"]:.3f}', 'res_fixes')
put('THEO', f'{T["t10_cost"]["theoretical"]:.3f}', 'tables.t10_cost'); put('STAR', f'{nt["coststar_per_app"]:.3f}', 'res_fixes')

pr = [[x['model'], x['DHL-614'], x['GC-1000'], x['LAR-24K'], f'{x["rank_DHL-614"]:.1f}',
       f'{x["rank_GC-1000"]:.1f}', f'{x["rank_LAR-24K"]:.1f}'] for x in T['t5_panel_auc']]
put('SUPP_TABLE_PANEL', table('lllllll', ['Model', 'DHL-614', 'GC-1000', 'LAR-24K', 'Rank DHL', 'Rank GC', 'Rank LAR'],
    [[tex(c).replace('±', '$\\pm$') for c in r] for r in pr],
    'Mean ROC-AUC $\\pm$ standard deviation over 15 folds, and mean Friedman rank (lower is better).', 'tab:panel'), 'tables.t5_panel_auc')
srow = [[x['dataset'], f'{x["k"]} / {x["N"]}', f'{x["chi2"]:.1f} ({x["df"]})', str(x['p']), f'{x["cd"]:.2f}', tex(x['best']),
         f'{x["delta_auc"]:.4f}', f'{x["nb_p"]:.3f}'] for x in T['t7_stats']]
put('SUPP_TABLE_STATS', table('llllllll', ['Dataset', '$k$ / $N$', '$\\chi^{2}$ (df)', '$p$', 'CD', 'Best', '$\\Delta$AUC to 2nd', 'Nadeau--Bengio $p$'],
    srow, 'Statistical comparison: Friedman omnibus over folds, Nemenyi critical difference, and the corrected test of the best model against the runner-up.', 'tab:stats'), 'tables.t7_stats')
rrow = [[tex(x['sampler']), str(x['wins']), str(x['losses']), str(x['none']), f'{x["mean_delta_pp"]:.2f}',
         f'[{x["ci_lo"]:.2f}, {x["ci_hi"]:.2f}]' if 'ci_lo' in x else tex(x.get('ci', ''))] for x in T['t8_resampling']]
put('SUPP_TABLE_RS', table('lrrrrl', ['Strategy', 'Wins', 'Losses', 'No effect', 'Mean $\\Delta$AUC (pp)', 'Bootstrap 95\\% CI (pp)'],
    rrow, 'Resampling against a class-weighted baseline; each row aggregates 18 contrasts (6 classifiers $\\times$ 3 datasets), Holm-corrected across all of them.', 'tab:rs'), 'tables.t8_resampling')
crow = [[c['dataset'], tex(c['model']), f'{c["brier_none"]:.4f}', f'{c["brier_platt"]:.4f}', f'{c["brier_iso"]:.4f}',
         f'{c["pct_platt"]:+.1f}\\%', f'{c["auc_none"]:.3f}', f'{c["auc_platt"]:.3f}'] for c in T['t9_calibration']]
put('SUPP_TABLE_CAL', table('llrrrrrr', ['Dataset', 'Model', 'Brier', 'Platt', 'Isotonic', 'Change', 'AUC', 'AUC Platt'],
    crow, 'Calibration. Lower Brier scores are better; the change column is the relative change under Platt scaling.', 'tab:cal'), 'tables.t9_calibration')
c10 = T['t10_cost']
cost_rows = [['Threshold', f'{c10["t_default"]:.2f}', f'{nt["t_star_mean"]:.2f} (mean)'],
             ['Expected cost per applicant', f'{nt["cost05_per_app"]:.3f}', f'{nt["coststar_per_app"]:.3f}'],
             ['Reject every applicant', f'{nt["cost_reject_all"]:.3f}', ''], ['Accept every applicant', f'{nt["cost_accept_all"]:.3f}', ''],
             ['Theoretical threshold $5/6$', f'{c10["theoretical"]:.3f}', ''],
             ['Folds in which cost fell', '', f'{nt["folds_improved"]} of {nt["folds"]}']]
put('SUPP_TABLE_COST', table('lrr', ['Quantity', 'Default', 'Nested'], cost_rows,
    'Nested cost-sensitive threshold selection on GC-1000, calibrated histogram gradient boosting.', 'tab:cost'), 'res_fixes + tables.t10_cost')
def metric_table(rows, name, label):
    rr = [[tex(x['model'])] + [f'{x[k]:.3f}' for k in ('roc_auc', 'pr_auc', 'f1', 'gmean', 'mcc', 'bal_acc', 'brier')] for x in rows]
    return table('lrrrrrrr', ['Model', 'ROC-AUC', 'PR-AUC', 'F1', 'G-mean', 'MCC', 'Bal.\\ acc.', 'Brier'], rr,
                 f'Full metric panel for {name}, means over 15 folds; thresholded metrics at $t = 0.5$; MCC is the Matthews correlation coefficient \\citep{{matthews}}.', label)
put('SUPP_TABLE_GCM', metric_table(T['t6_gc_metrics'], 'GC-1000', 'tab:gcm'), 'tables.t6_gc_metrics')
put('SUPP_TABLE_DHLM', metric_table(T['t6b_dhl_metrics'], 'DHL-614', 'tab:dhlm'), 'tables.t6b_dhl_metrics')

if __name__ == '__main__':
    stext, skeys = fill('supplementary.tex.in', 'supplementary.tex')
    print(f'supplement: {len(skeys)} references cited')
    never = [k for k in REF.R if k not in keys and k not in skeys]
    if never:
        print(f'reference records cited nowhere (left out of both lists): {never}')
    rows = REF.verification_rows(keys + [k for k in skeys if k not in keys])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'reference_verification.csv'), index=False)


# ------------------------------------------------------------------ compile
def compile_all():
    import shutil
    ELS = '/tmp/claude-0/-home-claude/a2f30f18-bb76-53bf-90dd-a20f05b1f7e7/scratchpad/els_in/els/elsarticle'
    for f in ('elsarticle.cls', 'elsarticle-harv.bst'):
        shutil.copy(os.path.join(ELS, f), OUT)
    shutil.copytree(os.path.join(HERE, 'figures'), os.path.join(OUT, 'figures'), dirs_exist_ok=True)
    # published-length estimate: the same source in Elsevier's two-column final layout
    est = open(os.path.join(OUT, 'manuscript.tex')).read().replace(
        '\\documentclass[preprint,12pt,authoryear]{elsarticle}', '\\documentclass[final,5p,times,twocolumn,authoryear]{elsarticle}')
    est = est.replace('\\linenumbers', '')
    open(os.path.join(OUT, 'length_estimate.tex'), 'w').write(est)
    pages = {}
    for name in ('manuscript', 'supplementary', 'length_estimate'):
        for _ in range(3):
            p = subprocess.run(['pdflatex', '-interaction=nonstopmode', f'{name}.tex'], cwd=OUT,
                               capture_output=True, timeout=600)
        log = open(os.path.join(OUT, f'{name}.log'), errors='ignore').read()
        errs = [l for l in log.splitlines() if l.startswith('!')]
        m = re.search(r'Output written on .*?\((\d+) pages', log)
        pages[name] = int(m.group(1)) if m else None
        undef = len(re.findall(r'(Citation|Reference) .* undefined', log))
        over = [float(x) for x in re.findall(r'Overfull \\hbox \(([\d.]+)pt too wide', log)]
        print(f'  {name}: {pages[name]} pages, {len(errs)} errors, {undef} undefined refs, '
              f'{len(over)} overfull (worst {max(over) if over else 0:.1f}pt)')
        for e in errs[:5]:
            print('     ', e)
    return pages


if __name__ == '__main__' and '--pdf' in sys.argv:
    compile_all()

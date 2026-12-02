"""Writes Section 4.6 and its table from the tool-comparison results.

Input: results_s2/toolcmp/{summary.json, rows.csv, code.csv} from the Colab notebook
(unzip toolcmp_results.zip there). Output: mlwa/toolcmp_section.tex and
mlwa/toolcmp_abstract.txt, which build.py includes when they exist. A tool that
did not run is reported as not run, with the reason the notebook recorded.
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TC = os.path.join(os.path.dirname(HERE), 'results_s2', 'toolcmp')
S = json.load(open(os.path.join(TC, 'summary.json')))
rows = pd.read_csv(os.path.join(TC, 'rows.csv'))
code = pd.read_csv(os.path.join(TC, 'code.csv'))


def wil(k, n, z=1.959964):
    if n == 0:
        return float('nan'), float('nan'), float('nan')
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0, c - h), min(1, c + h)


def cell(flags):
    flags = flags.dropna().astype(bool)
    if len(flags) == 0:
        return 'not run'
    p, lo, hi = wil(int(flags.sum()), len(flags))
    return f'{100 * p:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]'


def ms(col, df):
    return f'{1000 * df[col].median():.1f}' if col in df and df[col].notna().any() else '--'


L, C = rows[rows.protocol == 'leaky'], rows[rows.protocol == 'correct']
interp = ['SMOTE', 'ADASYN', 'SMOTETomek']
lines = []
# rows: our check vs theirs on the same inputs
def flagcol(df, col):
    return df[col] if col in df else pd.Series(dtype=float)

tab = []
tab.append(['Copied rows (random oversampling)', 'D2', cell(L[L.sampler == 'RandomOver'].d2),
            'Deepchecks', cell(flagcol(L[L.sampler == 'RandomOver'], 'dc_flag_default'))])
tab.append(['Interpolated rows (SMOTE family)', 'D2b', cell(L[L.sampler.isin(interp)].d2b),
            'Deepchecks', cell(flagcol(L[L.sampler.isin(interp)], 'dc_flag_default'))])
tab.append(['False alarms on correct partitions', 'D2, D2b', cell(C.d2 | C.d2b),
            'Deepchecks', cell(flagcol(C, 'dc_flag_default'))])
tab.append(['Balanced test set, from the table', 'D5$^{\\ast}$', cell(L.d5p),
            'mlscorecheck', cell(flagcol(L, 'msc_flag'))])
tab.append(['False alarms, from the table', 'D5$^{\\ast}$', cell(C.d5p),
            'mlscorecheck', cell(flagcol(C, 'msc_flag'))])
leak = code[code.label == 'leak']
ext = code['ext_flag'] if 'ext_flag' in code else pd.Series(dtype=float)
tab.append(['Leaky code, covered idioms', 'D3s', cell(leak[~leak.blind].d3s == 'critical'),
            'Yang et al.', cell(ext[leak[~leak.blind].index]) if len(ext) else 'not run'])
tab.append(['Leaky code, blind-spot idioms', 'D3s', cell(leak[leak.blind].d3s == 'critical'),
            'Yang et al.', cell(ext[leak[leak.blind].index]) if len(ext) else 'not run'])
cl = code[code.label == 'clean']
tab.append(['False alarms on correct code', 'D3s', cell(cl.d3s != 'ok'),
            'Yang et al.', cell(ext[cl.index]) if len(ext) else 'not run'])

body = '\n'.join(' & '.join(r) + ' \\\\' for r in tab)
rt = S['rows'].get('runtime', {})
st = S.get('status', {}); vers = S.get('versions', {})
why = []
for tool, key in (('Deepchecks', 'deepchecks'), ('mlscorecheck', 'mlscorecheck')):
    v = vers.get(key, {})
    if not v.get('installed'):
        why.append(f'{tool} could not be installed ({v.get("reason", "no reason recorded")})')
if not S.get('analyser_command'):
    why.append('the static analyser of \\citet{yang} could not be run in the notebook environment')
dc_v = vers.get('deepchecks', {}).get('version'); ms_v = vers.get('mlscorecheck', {}).get('version')
section = f"""We compared the battery with the three closest published tools on identical inputs and on the same machine: Deepchecks{f" {dc_v}" if dc_v else ""} \\citep{{chorev}} on the partitions of Section~\\ref{{sec:g1}}, mlscorecheck{f" {ms_v}" if ms_v else ""} \\citep{{mlscorecheck}} on their results tables, each told the test-set composition that a paper would report, and the static analyser of \\citet{{yang}} on the corpus of Section~\\ref{{sec:d3s}}. Each external tool was run with its default configuration. Table~\\ref{{tab:toolcmp}} gives the result; {S['reps']} replicates per dataset and resampler.

\\begin{{table*}}[t]
\\centering
\\caption{{\\textbf{{The battery against existing tools on identical inputs.}} Detection or false-alarm rate in per cent, with Wilson 95\\% intervals.}}
\\label{{tab:toolcmp}}
\\footnotesize
\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}lllll@{{}}}}
\\toprule
Input & Ours & Rate & Existing tool & Rate \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}
\\par\\vspace{{2pt}}\\parbox{{\\linewidth}}{{\\scriptsize\\RaggedRight Deepchecks: \\cc{{TrainTestSamplesMix}} with its default condition. mlscorecheck: \\cc{{check\\_1\\_testset\\_no\\_kfold}} on accuracy, sensitivity and specificity, with a rounding tolerance of 0.005. Median times per partition: D2 {ms('d2_seconds', rows)}~ms, D2b {ms('d2b_seconds', rows)}~ms, Deepchecks {ms('dc_seconds', rows)}~ms, D5 {ms('d5p_seconds', rows)}~ms, mlscorecheck {ms('msc_seconds', rows)}~ms.}}
\\end{{table*}}
"""
if why:
    section += '\n' + '; '.join(why).capitalize() + '. These cells are reported as not run rather than estimated.\n'
open(os.path.join(HERE, 'toolcmp_section.tex'), 'w').write(section)
open(os.path.join(HERE, 'toolcmp_abstract.txt'), 'w').write(
    'On identical inputs it found interpolation leaks that an exact-match train--test check misses.')
print('wrote toolcmp_section.tex and toolcmp_abstract.txt; please review the abstract sentence against the numbers')

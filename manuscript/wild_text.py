"""Writes the 'Prevalence in public notebooks' subsection from the Colab scan.

Input: results_s2/wild/{wild_index.csv, wild_review.csv, wild_summary.json}.
wild_review.csv carries a 'verdict' column filled in by hand (leak / no leak / unsure).
If no verdicts are present the text reports only what D3s flagged and says the flags
were not verified; it never presents unverified flags as confirmed leaks.
Output: mlwa/wild_section.tex and mlwa/wild_abstract.txt (build.py includes them).
"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(os.environ.get('S2_RESULTS', os.path.join(os.path.dirname(HERE), 'results_s2')), 'wild')
S = pd.read_csv(os.path.join(W, 'wild_index.csv'))
R = pd.read_csv(os.path.join(W, 'wild_review.csv'))
M = json.load(open(os.path.join(W, 'wild_summary.json')))


def wil(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * max(0, c - h), 100 * min(1, c + h)


def rate(k, n):
    p, lo, hi = wil(k, n)
    return f'{k} of {n} ({p:.0f}\\%; 95\\% CI {lo:.0f}--{hi:.0f}\\%)'


n = len(S)
crit = int((S.d3s == 'critical').sum()); warn = int((S.d3s == 'warn').sum())
res = int(S.resamples.sum()); crit_res = int(((S.d3s == 'critical') & S.resamples).sum())
src = M.get('by_source', {})
src_txt = ' and '.join(f'{v} from {"GitHub" if k == "github" else "Kaggle"}' for k, v in src.items())
R['verdict'] = R['verdict'].fillna('').astype(str).str.strip().str.lower()
reviewed = R[R.verdict.isin(['leak', 'no leak'])]
fl = reviewed[reviewed.review_group == 'flagged']; un = reviewed[reviewed.review_group != 'flagged']

text = (f"Section~\\ref{{sec:d3s}} measured D3s on code with known answers. To see how common the errors are in "
        f"practice, we drew a seeded random sample of {n} public Python notebooks and scripts on credit scoring, credit "
        f"risk and loan default ({src_txt}), from {M['candidates']:,} files returned by keyword searches, after removing "
        f"duplicates, files with no train--test split or cross-validation, and fraud-detection work, which belongs to a "
        f"companion study. D2 needs each notebook to be run with its data and was not applied; the figures below are "
        f"therefore for the leaks D3s can see in code, a lower bound on leakage of any kind. "
        f"Of the {n} files, {res} resample the class balance. D3s reported a critical finding in {rate(crit, n)}, "
        f"{crit_res} of them among the files that resample, and a warning in {warn} more.")
if len(fl):
    tp = int((fl.verdict == 'leak').sum())
    text += (f" One author read the code behind each flag: {rate(tp, len(fl))} of the reviewed critical and warning "
             f"findings were confirmed as leaks; the others were false alarms.")
    conf = int((R[R.review_group == 'flagged'].verdict == 'leak').sum())
    text += f" Confirmed leaks were thus present in {rate(conf, n)} of the sample."
    if len(un):
        miss = int((un.verdict == 'leak').sum())
        text += (f" Among {len(un)} unflagged files that resample, drawn at random, the reader found {miss} leak"
                 f"{'s' if miss != 1 else ''} that D3s missed.")
    abstract = (f'In {n} public credit-scoring notebooks it found confirmed evaluation leaks in '
                f'{wil(conf, n)[0]:.0f}\\%.')
else:
    text += (" These flags have not yet been verified by reading the code, so they estimate how often the pattern "
             "occurs, not how often a reported result is wrong.")
    abstract = f'It flagged pre-split resampling in {wil(crit, n)[0]:.0f}\\% of {n} public credit-scoring notebooks.'

section = '\\subsection{Prevalence in public notebooks}\\label{sec:wild}\n\n' + text + '\n'
open(os.path.join(HERE, 'wild_section.tex'), 'w').write(section)
open(os.path.join(HERE, 'wild_abstract.txt'), 'w').write(abstract)
print(section); print('abstract sentence:', abstract)

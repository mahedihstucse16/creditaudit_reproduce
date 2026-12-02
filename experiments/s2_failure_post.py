"""Recompute the F3 summary without LAR-24K.

LAR-24K's label is itself a deterministic rule, so D1 reports critical on it
whatever feature is added; on that dataset a D1 finding says nothing about the
post-outcome feature. F3 is therefore summarised over the other datasets. The
summary including LAR-24K is kept as F3_including_LAR for the record."""
import json
import pandas as pd
from s2_eval import wilson

S = json.load(open('results_s2/failure.json'))
df = pd.read_csv('results_s2/f3_runs.csv')
rate = lambda f: dict(zip(('rate', 'lo', 'hi'), wilson(int(f.sum()), len(f))), k=int(f.sum()), n=len(f))
if 'F3_including_LAR' not in S:
    S['F3_including_LAR'] = S['F3']
d = df[df.dataset != 'LAR-24K']
S['F3'] = {str(float(k)): dict(d1=rate(g.d1), d1_any=rate(g.d1_warn), d4_names_leak=rate(g.d4_names_leak),
                               inflation_auc_pp=float(g.inflation_auc_pp.mean()), auc_with=float(g.auc_with.mean()))
           for k, g in d.groupby('delta')}
S['F3_datasets'] = sorted(d.dataset.unique())
json.dump(S, open('results_s2/failure.json', 'w'), indent=1)
print({k: (round(v['d1']['rate'], 2), round(v['d4_names_leak']['rate'], 2), round(v['inflation_auc_pp'], 1)) for k, v in S['F3'].items()})

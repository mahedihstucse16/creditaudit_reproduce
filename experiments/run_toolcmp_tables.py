"""Run the results-table part of the tool comparison: D5 against mlscorecheck.

Every planted-leak partition (leaky and correct) gets a six-model results table;
D5 sees accuracy and kappa and the dataset's reported positive rate, D5s also
sensitivity and specificity, and
mlscorecheck (check_1_testset_no_kfold) sees accuracy, sensitivity and specificity
and the test-set counts implied by the reported positive rate, as a paper would
state them. Deepchecks is recorded as not run when it cannot be imported.
Output: results_s2/toolcmp_tables_runs.csv and results_s2/toolcmp_tables.json
Usage: S2_REPS=20 python3 run_toolcmp_tables.py
"""
import json, logging, os, sys
import pandas as pd
from joblib import Parallel, delayed

logging.disable(logging.INFO)            # mlscorecheck logs every step at INFO
import toolcmp as T
import s2_data as D

R = int(os.environ.get('S2_REPS', 20))


def one(key):
    logging.disable(logging.INFO)
    import numpy as np
    import credaudit as CA
    df, meta = T.run_rows_and_tables([key], R, log=lambda *a: None)
    pi = float(np.mean(D.load(key)[1]))           # the rate a paper would report for its data
    d5s, d5s_inc = [], []
    for tab in df['table']:
        rows = [(r['model'], r['acc'], r['sens'], r['spec']) for r in json.loads(tab)]
        f = CA.scored_rate_check(rows, pi)
        d5s.append(f.severity == 'critical'); d5s_inc.append(bool(f.detail['inconclusive']))
    df['d5s'] = d5s; df['d5s_inconclusive'] = d5s_inc
    return df, meta


if __name__ == '__main__':
    os.makedirs('results_s2', exist_ok=True)
    res = Parallel(n_jobs=-1)(delayed(one)(k) for k in D.available())
    df = pd.concat([r[0] for r in res], ignore_index=True)
    meta = res[0][1]
    df.to_csv('results_s2/toolcmp_tables_runs.csv', index=False)
    S = T.summarise_rows(df)
    import mlscorecheck, sklearn
    meta['mlscorecheck']['version'] = getattr(mlscorecheck, '__version__', '1.0.3')
    json.dump(dict(reps=R, meta=meta, summary=S, sklearn=sklearn.__version__),
              open('results_s2/toolcmp_tables.json', 'w'), indent=1, default=str)
    for col in ('d5', 'd5p', 'd5s', 'msc_flag', 'msc_ak_flag'):
        if col in df:
            g = df.groupby('protocol')[col].agg(['sum', 'count'])
            print(col, g.to_dict())
    print(meta)

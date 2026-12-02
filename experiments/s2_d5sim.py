"""D5 on simulated published tables: naive against power-aware, by class balance
and by accuracy regime.

A table of r rows (two-decimal accuracy and kappa, as journals print them) is
simulated for a classifier panel scored on a partition whose positive rate is
pi_scored. The paper is taken to report its data's natural rate pi_reported.

  false alarm : pi_scored = pi_reported = pi   (a leak-free evaluation)
  detection   : pi_scored = 0.5, pi_reported = pi   (balanced by a pre-split leak)

Accuracy regimes: 'typical' draws accuracy from U(0.55, 0.93), the range the
original D5 evaluation used; 'high' from U(0.93, 0.99), as on Breast Cancer
Wisconsin, where kappa sits within rounding of 2a - 1 whatever the balance.
"""
import json
import numpy as np
import credaudit as CA
from s2_eval import wilson

TRIALS, ROWS, N = 400, 11, 200
PIS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
REGIMES = {'typical': (0.55, 0.93), 'high': (0.93, 0.99)}


def table(pi, acc_range, rng):
    rows = []
    while len(rows) < ROWS:
        a = rng.uniform(*acc_range)
        q = np.clip(rng.normal(pi, 0.10), 0.02, 0.98)
        tpc = (a + q + pi - 1) / 2                  # tp / n from (a, q, pi)
        if not (max(0, q + pi - 1) <= tpc <= min(q, pi)):
            continue
        tp, fp, fn = tpc * N, q * N - tpc * N, pi * N - tpc * N
        tn = N - tp - fp - fn
        if min(tp, fp, fn, tn) < 0:
            continue
        po = (tp + tn) / N
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / N ** 2
        rows.append((f'm{len(rows)}', round(po, 2), round((po - pe) / (1 - pe), 2)))
    return rows


def run():
    rng = np.random.RandomState(20261027)
    out = {}
    for reg, ar in REGIMES.items():
        for pi in PIS:
            fa_n = fa_p = de_n = de_p = inc_fa = inc_de = 0
            for _ in range(TRIALS):
                t = table(pi, ar, rng)                       # leak-free: scored at pi
                fa_n += CA.kappa_consistency(t).severity == 'critical'
                f = CA.kappa_consistency(t, pi=pi)
                fa_p += f.severity == 'critical'; inc_fa += f.detail['inconclusive']
                t = table(0.5, ar, rng)                      # leaky: scored balanced
                de_n += CA.kappa_consistency(t).severity == 'critical'
                f = CA.kappa_consistency(t, pi=pi)
                de_p += f.severity == 'critical'; inc_de += f.detail['inconclusive']
            w = lambda k: dict(zip(('rate', 'lo', 'hi'), wilson(k, TRIALS)), k=int(k))
            out.setdefault(reg, {})[f'{pi:.2f}'] = dict(
                false_alarm_naive=w(fa_n), false_alarm_aware=w(fa_p),
                detection_naive=w(de_n), detection_aware=w(de_p),
                inconclusive_clean=inc_fa / TRIALS, inconclusive_leaky=inc_de / TRIALS)
    return out


if __name__ == '__main__':
    out = dict(trials=TRIALS, rows=ROWS, n=N, regimes=REGIMES, results=run())
    json.dump(out, open('results_s2/d5sim.json', 'w'), indent=1)
    for reg, d in out['results'].items():
        print(reg)
        for pi, v in d.items():
            print(f"  pi {pi}: false alarm naive {v['false_alarm_naive']['rate']:.3f} aware "
                  f"{v['false_alarm_aware']['rate']:.3f} | detect naive {v['detection_naive']['rate']:.3f} "
                  f"aware {v['detection_aware']['rate']:.3f} (inconclusive {v['inconclusive_leaky']:.2f})")

"""Robustness of D5, answering referee points M2 and M7.

M2  The margin 1.5*eps and the 80% / three-row rules were set on the simulations of
    s2_d5sim.py. Here they are re-tested on fresh seeds (disjoint from the tuning seed)
    and on table shapes not used in tuning: n in {50, 200, 1000} evaluation instances,
    r in {5, 11, 20} rows.

M7  D5 assumes the classifier predicts positives at about the reported rate (q = pi).
    Here q is shifted from pi towards 1/2 (as a classifier trained on rebalanced data
    does) and beyond pi (as an accuracy-maximising classifier that favours the majority
    does): mean q = pi + s (1/2 - pi), s in {-0.5, 0, 0.25, 0.5, 0.75, 1}.
    And a resolution: when a table also reports sensitivity and specificity, the
    positive rate of the partition actually scored is identified,
        pi_hat = (a - spec) / (sens - spec),
    so a balanced evaluation partition can be told apart from a classifier that merely
    predicts half positives. D5s (credaudit.scored_rate_check) applies this; it is
    scored here on the same tables, rounded to two decimals as journals print them.

Output: results_s2/d5robust.json
"""
import json
import numpy as np
import credaudit as CA
from s2_eval import wilson

PIS = [0.55, 0.60, 0.70, 0.80, 0.90]
REGIMES = {'typical': (0.55, 0.93), 'high': (0.93, 0.99)}
TRIALS = 300


def table(pi, acc_range, rng, n, rows, q_shift=0.0, pi_ref=None, q_sd=0.10):
    """rows of (label, acc, kappa, sens, spec), all rounded to 2 decimals.
    The partition scored has positive rate pi; q is centred on pi_ref + s (1/2 - pi_ref)."""
    pi_ref = pi if pi_ref is None else pi_ref
    out, guard = [], 0
    while len(out) < rows and guard < 20000:
        guard += 1
        a = rng.uniform(*acc_range)
        q = np.clip(rng.normal(pi_ref + q_shift * (0.5 - pi_ref), q_sd), 0.02, 0.98)
        tpc = (a + q + pi - 1) / 2
        if not (max(0, q + pi - 1) <= tpc <= min(q, pi)):
            continue
        tp, fp, fn = tpc * n, q * n - tpc * n, pi * n - tpc * n
        tn = n - tp - fp - fn
        if min(tp, fp, fn, tn) < 0 or tp + fn == 0 or tn + fp == 0:
            continue
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
        if pe >= 1:
            continue
        out.append((f'm{len(out)}', round(po, 2), round((po - pe) / (1 - pe), 2),
                    round(tp / (tp + fn), 2), round(tn / (tn + fp), 2)))
    return out


def d5(t, pi):
    return CA.kappa_consistency([(m, a, k) for m, a, k, _, _ in t], pi=pi).severity == 'critical'


def d5s(t, pi):
    return CA.scored_rate_check([(m, a, se, sp) for m, a, _, se, sp in t], pi=pi).severity == 'critical'


def w(k, n):
    r, lo, hi = wilson(int(k), n)
    return dict(rate=r, lo=lo, hi=hi, k=int(k), n=n)


def m2(seed=77003):
    rng = np.random.RandomState(seed)
    res = {}
    for n in (50, 200, 1000):
        for rows in (5, 11, 20):
            for reg, ar in REGIMES.items():
                fa = de = trials = 0
                for pi in PIS:
                    for _ in range(TRIALS):
                        fa += d5(table(pi, ar, rng, n, rows), pi)
                        de += d5(table(0.5, ar, rng, n, rows, pi_ref=0.5), pi)
                        trials += 1
                res[f'n{n}_r{rows}_{reg}'] = dict(false_alarm=w(fa, trials), detection=w(de, trials))
    return res


def m7(seed=88011, n=200, rows=11):
    rng = np.random.RandomState(seed)
    res = {}
    for q_sd in (0.10, 0.03):
        for s in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0):
            for reg, ar in REGIMES.items():
                byp = {}
                for pi in PIS:
                    fa5 = fa5s = de5 = de5s = 0
                    for _ in range(TRIALS):
                        t = table(pi, ar, rng, n, rows, q_shift=s, q_sd=q_sd)     # correct partition, shifted q
                        fa5 += d5(t, pi); fa5s += d5s(t, pi)
                        t = table(0.5, ar, rng, n, rows, pi_ref=0.5, q_sd=q_sd)   # balanced by a leak
                        de5 += d5(t, pi); de5s += d5s(t, pi)
                    byp[f'{pi:.2f}'] = dict(d5_fa=fa5, d5s_fa=fa5s, d5_de=de5, d5s_de=de5s)
                tot = lambda key: sum(v[key] for v in byp.values())
                N_ = TRIALS * len(PIS)
                res[f'sd{q_sd}_s{s:+.2f}_{reg}'] = dict(
                    q_sd=q_sd, shift=s, regime=reg, by_pi=byp,
                    d5_false_alarm=w(tot('d5_fa'), N_), d5s_false_alarm=w(tot('d5s_fa'), N_),
                    d5_detection=w(tot('d5_de'), N_), d5s_detection=w(tot('d5s_de'), N_))
    return res


if __name__ == '__main__':
    out = dict(trials_per_pi=TRIALS, pis=PIS, regimes=REGIMES, M2=m2(), M7=m7())
    json.dump(out, open('results_s2/d5robust.json', 'w'), indent=1)
    for k, v in out['M2'].items():
        print(f"M2 {k:22s} FA {v['false_alarm']['k']:4d}/{v['false_alarm']['n']}  detect {v['detection']['rate']:.2f}")
    for k, v in out['M7'].items():
        print(f"M7 {k:16s} D5 FA {v['d5_false_alarm']['rate']:.3f} D5s FA {v['d5s_false_alarm']['rate']:.3f} | "
              f"detect D5 {v['d5_detection']['rate']:.2f} D5s {v['d5s_detection']['rate']:.2f}")

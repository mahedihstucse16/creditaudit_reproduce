"""E4: statistics, calibration, cost-sensitive thresholds, permutation importance,
learning curves, and the schema-mismatch transfer demonstration."""
import json, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata, studentized_range, t as tdist
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     train_test_split)
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve, precision_recall_curve
import cr_common as C, cr_models as M

RS = C.RS
res = {}
panel = pd.read_csv('res_panel.csv')


PART_DIR = "."

def _part(name, fn):
    """Run a section unless its part file exists; merge its keys into res."""
    import os
    f = os.path.join(PART_DIR, f"res_a4_{name}.json")
    if os.path.exists(f):
        res.update(json.load(open(f))); print(f"[have] {name}", flush=True); return
    before = set(res)
    fn()
    json.dump({k: v for k, v in res.items() if k not in before}, open(f, "w"), indent=1)
    print(f"[done] {name}", flush=True)

def _sec_stats():
    global res
    # ------------------------------------------------ A. Friedman + Nemenyi + Wilcoxon
    stats = {}
    for dkey in C.DATASETS:
        sub = panel[panel.dataset == dkey].pivot(index='fold', columns='model',
                                                 values='roc_auc')
        k, N = sub.shape[1], sub.shape[0]
        chi2, p = friedmanchisquare(*[sub[c].values for c in sub.columns])
        ranks = np.apply_along_axis(lambda r: rankdata(-r), 1, sub.values)
        mr = dict(zip(sub.columns, ranks.mean(0)))
        q = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
        cd = q * np.sqrt(k * (k + 1) / (6 * N))
        best = min(mr, key=mr.get)
        # Wilcoxon best vs each, Holm-corrected
        raw = {}
        for c in sub.columns:
            if c == best:
                continue
            try:
                raw[c] = wilcoxon(sub[best], sub[c]).pvalue
            except ValueError:
                raw[c] = 1.0
        order = sorted(raw, key=raw.get)
        m = len(order); holm = {}; prev = 0
        for i, c in enumerate(order):
            adj = min(1.0, max(prev, (m - i) * raw[c])); holm[c] = adj; prev = adj
        # Nadeau-Bengio corrected t-test, best vs runner-up
        ru = sorted(mr, key=mr.get)[1]
        d = sub[best].values - sub[ru].values
        n_test = 1 / 5; n_train = 4 / 5
        corr = 1 / len(d) + n_test / n_train
        tstat = d.mean() / np.sqrt(corr * d.var(ddof=1)) if d.var(ddof=1) > 0 else np.inf
        p_nb = 2 * (1 - tdist.cdf(abs(tstat), len(d) - 1))
        stats[dkey] = dict(k=int(k), N=int(N), chi2=float(chi2), df=int(k - 1), p=float(p),
                           mean_ranks={a: float(b) for a, b in mr.items()},
                           cd=float(cd), q_alpha=float(q), best=best,
                           holm_p={a: float(b) for a, b in holm.items()},
                           runner_up=ru, nb_t=float(tstat), nb_p=float(p_nb),
                           delta_auc=float(d.mean()))
    res['stats'] = stats


def _sec_resampling():
    global res
    # ------------------------------------------------ B. resampling significance
    rs = pd.read_csv('res_resampling.csv')
    base_name = 'None (class-weighted)'
    contrasts = []
    for dkey in C.DATASETS:
        for mname in rs.model.unique():
            b = rs[(rs.dataset == dkey) & (rs.model == mname) &
                   (rs.sampler == base_name)].sort_values('fold').roc_auc.values
            for sname in rs.sampler.unique():
                if sname == base_name:
                    continue
                a = rs[(rs.dataset == dkey) & (rs.model == mname) &
                       (rs.sampler == sname)].sort_values('fold').roc_auc.values
                if len(a) != len(b):
                    continue
                try:
                    p = wilcoxon(a, b).pvalue
                except ValueError:
                    p = 1.0
                contrasts.append(dict(dataset=dkey, model=mname, sampler=sname,
                                      delta=float(a.mean() - b.mean()), p=float(p),
                                      base_auc=float(b.mean()), samp_auc=float(a.mean())))
    cdf = pd.DataFrame(contrasts)
    # Holm-Bonferroni across the whole family
    o = cdf.sort_values('p').reset_index(drop=True)
    mfam = len(o); adj = []; prev = 0
    for i, row in o.iterrows():
        v = min(1.0, max(prev, (mfam - i) * row.p)); adj.append(v); prev = v
    o['p_holm'] = adj
    o['verdict'] = np.where((o.p_holm < .05) & (o.delta > 0), 'win',
                    np.where((o.p_holm < .05) & (o.delta < 0), 'loss', 'no effect'))
    o.to_csv('res_resample_contrasts.csv', index=False)
    _rng = np.random.RandomState(RS)


    def _boot(v, n=10000):
        v = np.asarray(v, float)
        bs = v[_rng.randint(0, len(v), (n, len(v)))].mean(1)
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


    res['resampling'] = dict(
        n_contrasts=int(len(o)),
        wins=int((o.verdict == 'win').sum()), losses=int((o.verdict == 'loss').sum()),
        none=int((o.verdict == 'no effect').sum()),
        raw_sig=int((o.p < .05).sum()),
        raw_sig_up=int(((o.p < .05) & (o.delta > 0)).sum()),
        raw_sig_down=int(((o.p < .05) & (o.delta < 0)).sum()),
        min_possible_holm=float(len(o) * 2 / 2 ** 30),
        pooled_delta=float(o.delta.mean()), pooled_ci=_boot(o.delta.values),
        ci_by_sampler={s: _boot(o[o.sampler == s].delta.values)
                       for s in sorted(o.sampler.unique())},
        by_sampler={s: dict(
            win=int(((o.sampler == s) & (o.verdict == 'win')).sum()),
            loss=int(((o.sampler == s) & (o.verdict == 'loss')).sum()),
            none=int(((o.sampler == s) & (o.verdict == 'no effect')).sum()),
            mean_delta=float(o[o.sampler == s].delta.mean()))
            for s in sorted(o.sampler.unique())},
        worst=o.nsmallest(5, 'delta')[['dataset', 'model', 'sampler', 'delta', 'p_holm']]
               .to_dict('records'))


def _sec_calibration():
    global res
    # ------------------------------------------------ C. calibration
    cal = []
    curves = {}
    for dkey, (_, loader) in C.DATASETS.items():
        X, y = loader(); Xv = X.values
        cvo = StratifiedKFold(5, shuffle=True, random_state=RS)
        for mname, proto in [('RF', RandomForestClassifier(n_estimators=300, n_jobs=1,
                                                           class_weight='balanced',
                                                           random_state=RS)),
                             ('HistGB', HistGradientBoostingClassifier(random_state=RS))]:
            store = {k: ([], []) for k in ('none', 'sigmoid', 'isotonic')}
            for tr, te in cvo.split(Xv, y):
                base = clone(proto).fit(Xv[tr], y[tr])
                store['none'][0].append(base.predict_proba(Xv[te])[:, 1]); store['none'][1].append(y[te])
                for meth in ('sigmoid', 'isotonic'):
                    c = CalibratedClassifierCV(clone(proto), method=meth, cv=3).fit(Xv[tr], y[tr])
                    store[meth][0].append(c.predict_proba(Xv[te])[:, 1]); store[meth][1].append(y[te])
            for meth, (ps, ys) in store.items():
                p = np.concatenate(ps); yy = np.concatenate(ys)
                cal.append(dict(dataset=dkey, model=mname, method=meth,
                                brier=float(brier_score_loss(yy, p)),
                                auc=float(roc_auc_score(yy, p))))
                if mname == 'HistGB':
                    fr, mp = calibration_curve(yy, p, n_bins=10, strategy='quantile')
                    curves[f'{dkey}|{meth}'] = dict(frac=fr.tolist(), mean=mp.tolist())
    pd.DataFrame(cal).to_csv('res_calibration.csv', index=False)
    json.dump(curves, open('res_calcurves.json', 'w'))


def _sec_cost():
    global res
    # ------------------------------------------------ D. cost-sensitive threshold (GC)
    # UCI German Credit ships an official cost matrix: classifying a bad risk as good
    # costs 5, classifying a good risk as bad costs 1.
    X, y = C.load_gc(); Xv = X.values                       # y = 1 -> good credit
    cvo = StratifiedKFold(5, shuffle=True, random_state=RS)
    pb, yb = [], []
    for tr, te in cvo.split(Xv, y):
        m = CalibratedClassifierCV(HistGradientBoostingClassifier(random_state=RS),
                                   method='sigmoid', cv=3).fit(Xv[tr], y[tr])
        pb.append(m.predict_proba(Xv[te])[:, 1]); yb.append(y[te])
    pb = np.concatenate(pb); yb = np.concatenate(yb)
    C_BAD_AS_GOOD, C_GOOD_AS_BAD = 5.0, 1.0
    ths = np.linspace(0.02, 0.98, 97)
    costs = []
    for th in ths:
        acc = (pb >= th)                      # accept the applicant
        bad_accepted = int(((yb == 0) & acc).sum())
        good_rejected = int(((yb == 1) & ~acc).sum())
        costs.append(bad_accepted * C_BAD_AS_GOOD + good_rejected * C_GOOD_AS_BAD)
    costs = np.array(costs, float)
    i5 = int(np.argmin(np.abs(ths - 0.5))); istar = int(np.argmin(costs))
    res['cost'] = dict(matrix='UCI German Credit official: bad-as-good=5, good-as-bad=1',
                       thresholds=ths.tolist(), costs=costs.tolist(),
                       cost_at_05=float(costs[i5]), t_star=float(ths[istar]),
                       cost_at_star=float(costs[istar]),
                       reduction_pct=float(100 * (costs[i5] - costs[istar]) / costs[i5]),
                       cost_per_applicant_05=float(costs[i5] / len(yb)),
                       cost_per_applicant_star=float(costs[istar] / len(yb)))


def _sec_importance():
    global res
    # ------------------------------------------------ E. permutation importance
    imp = {}
    for dkey, (_, loader) in C.DATASETS.items():
        X, y = loader()
        a, b, ya, yb_ = train_test_split(X.values, y, test_size=.3, stratify=y, random_state=RS)
        m = HistGradientBoostingClassifier(random_state=RS).fit(a, ya)
        r = permutation_importance(m, b, yb_, n_repeats=15, random_state=RS,
                                   scoring='roc_auc', n_jobs=1)
        s = pd.Series(r.importances_mean, index=X.columns).sort_values(ascending=False)
        sd = pd.Series(r.importances_std, index=X.columns)
        imp[dkey] = [dict(feature=f, mean=float(s[f]), std=float(sd[f])) for f in s.index[:8]]
    res['importance'] = imp


def _sec_learning():
    global res
    # ------------------------------------------------ F. learning curves
    lc = {}
    for dkey in ('DHL-614', 'GC-1000'):
        X, y = C.DATASETS[dkey][1](); Xv = X.values
        fr = [0.2, 0.4, 0.6, 0.8, 1.0]
        out = {}
        for mname, proto in [('LR', M.build_models()['LR']),
                             ('RF', M.build_models()['RF']),
                             ('Stacking', M.build_models()['Stacking'])]:
            means = []
            for f in fr:
                aucs = []
                for rep in range(3):
                    cv = StratifiedKFold(5, shuffle=True, random_state=RS + rep)
                    for tr, te in cv.split(Xv, y):
                        if f < 1.0:
                            tr, _ = train_test_split(tr, train_size=f, stratify=y[tr],
                                                     random_state=RS + rep)
                        mm = clone(proto).fit(Xv[tr], y[tr])
                        aucs.append(roc_auc_score(y[te], mm.predict_proba(Xv[te])[:, 1]))
                means.append(float(np.mean(aucs)))
            out[mname] = means
        lc[dkey] = dict(fractions=fr, curves=out)
    res['learning'] = lc


def _sec_transfer():
    global res
    # ------------------------------------------------ G. transfer / schema mismatch
    Xl, yl = C.load_lar(subsample=6000)
    Xg, yg = C.load_gc()
    num_l = ['Income', 'Credit_Score', 'Loan_Amount', 'DTI_Ratio']
    num_g = Xg.select_dtypes(float).columns.tolist()
    src = M.build_models()['HistGB'] if False else HistGradientBoostingClassifier(random_state=RS)
    src.fit(Xl[num_l].values, yl)
    # naive positional alignment of the first four numeric German columns
    aligned = Xg[num_g[:4]].values
    auc_naive = roc_auc_score(yg, src.predict_proba(aligned)[:, 1])
    rng = np.random.RandomState(RS)
    auc_perm = np.mean([roc_auc_score(yg, src.predict_proba(
        aligned[:, rng.permutation(4)])[:, 1]) for _ in range(20)])
    native = roc_auc_score(*(lambda tr, te: (yg[te], HistGradientBoostingClassifier(
        random_state=RS).fit(Xg.values[tr], yg[tr]).predict_proba(Xg.values[te])[:, 1]))(
        *next(iter(StratifiedKFold(5, shuffle=True, random_state=RS).split(Xg.values, yg)))))
    res['transfer'] = dict(shared_columns=0, source_features=num_l,
                           target_features_used=num_g[:4],
                           auc_naive_alignment=float(auc_naive),
                           auc_random_alignment=float(auc_perm),
                           auc_native_target=float(native))


def _sec_roc_pr():
    global res
    # ------------------------------------------------ H. ROC / PR curves for figure
    roc_pr = {}
    for dkey, (_, loader) in C.DATASETS.items():
        X, y = loader(); Xv = X.values
        cvo = StratifiedKFold(5, shuffle=True, random_state=RS)
        ps, ys = [], []
        for tr, te in cvo.split(Xv, y):
            m = M.build_models()['Stacking']
            m = clone(m).fit(Xv[tr], y[tr])
            ps.append(m.predict_proba(Xv[te])[:, 1]); ys.append(y[te])
        p = np.concatenate(ps); yy = np.concatenate(ys)
        fpr, tpr, _ = roc_curve(yy, p); pr, rc, _ = precision_recall_curve(yy, p)
        st = max(1, len(fpr) // 200)
        roc_pr[dkey] = dict(fpr=fpr[::st].tolist(), tpr=tpr[::st].tolist(),
                            prec=pr[::max(1, len(pr)//200)].tolist(),
                            rec=rc[::max(1, len(rc)//200)].tolist(),
                            auc=float(roc_auc_score(yy, p)), base=float(yy.mean()))
    res['roc_pr'] = roc_pr


_part("stats", _sec_stats)
_part("resampling", _sec_resampling)
_part("calibration", _sec_calibration)
_part("cost", _sec_cost)
_part("importance", _sec_importance)
_part("learning", _sec_learning)
_part("transfer", _sec_transfer)
_part("roc_pr", _sec_roc_pr)

json.dump(res, open('res_analysis.json', 'w'), indent=1)
print('OK')
for d in res['stats']:
    s = res['stats'][d]
    print(d, 'chi2=%.1f df=%d p=%.3g CD=%.2f best=%s' % (s['chi2'], s['df'], s['p'],
                                                         s['cd'], s['best']))
print('resampling', res['resampling']['wins'], 'wins /', res['resampling']['losses'],
      'losses /', res['resampling']['none'], 'no effect')
print('cost', res['cost']['t_star'], res['cost']['reduction_pct'])
print('transfer', res['transfer'])

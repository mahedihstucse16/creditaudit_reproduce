"""Generates every figure in the manuscript from the stored result files."""
import json, os, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import cr_common as C

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 8,
    'axes.labelsize': 8, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.grid': True,
    'grid.alpha': .3, 'grid.linewidth': .5, 'axes.axisbelow': True,
    'figure.dpi': 300, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
})
OUT = 'figs'; os.makedirs(OUT, exist_ok=True)
AN = json.load(open('res_analysis.json'))
AU = json.load(open('res_audit.json'))
PANEL = pd.read_csv('res_panel.csv')
CAL = pd.read_csv('res_calibration.csv')
CON = pd.read_csv('res_resample_contrasts.csv')
DS = ['DHL-614', 'GC-1000', 'LAR-24K']
NICE = {'DHL-614': 'DHL-614', 'GC-1000': 'GC-1000', 'LAR-24K': 'LAR-24K'}
from fig_style import BLUE, RED, GREY, GREEN, check_greyscale
check_greyscale()


# ------------------------------------------------------------------ Fig 1
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 3.4)); ax.axis('off')
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)

    def box(x, y, w, h, t, fc='#eef2f6', ec=BLUE, fs=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06',
                                    fc=fc, ec=ec, lw=.9))
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                     mutation_scale=8, lw=.8, color=GREY))

    box(0.1, 3.9, 2.0, 0.85, 'Three public\ncredit datasets', fc='#e8eef4')
    box(0.1, 2.6, 2.0, 0.85, 'Audit layer\n(Sec. IV)', fc='#f7ece9', ec=RED)
    box(0.1, 1.3, 2.0, 0.85, 'Corrected\nprotocol (Sec. III)', fc='#eaf2ec', ec=GREEN)

    box(2.7, 4.2, 1.9, 0.75, 'Label-rule\nrecovery')
    box(2.7, 3.2, 1.9, 0.75, 'Leakage\nreplication')
    box(2.7, 2.2, 1.9, 0.75, 'Schema-overlap\naudit')
    box(2.7, 1.2, 1.9, 0.75, 'Trivial-rule\nbaselines')

    box(5.2, 4.2, 2.0, 0.75, '13 classifiers\n5x3 repeated CV')
    box(5.2, 3.2, 2.0, 0.75, '7 samplers\nin-fold only')
    box(5.2, 2.2, 2.0, 0.75, 'Calibration\nPlatt / isotonic')
    box(5.2, 1.2, 2.0, 0.75, 'Cost-sensitive\nthresholding')

    box(7.8, 3.0, 2.0, 1.2, 'Friedman + Nemenyi\nWilcoxon + Holm\nNadeau-Bengio t',
        fc='#f2f0e8', ec='#8a7a2c')
    box(7.8, 1.4, 2.0, 1.0, 'Reporting\nchecklist\n(Sec. VIII)', fc='#eef2f6')

    for y in (4.55, 3.55, 2.55, 1.55):
        arr(2.15, y if y > 3 else y, 2.65, y)
    arr(4.65, 4.57, 5.15, 4.57); arr(4.65, 3.57, 5.15, 3.57)
    arr(4.65, 2.57, 5.15, 2.57); arr(4.65, 1.57, 5.15, 1.57)
    for y in (4.57, 3.57, 2.57, 1.57):
        arr(7.25, y, 7.75, 3.9 if y > 3 else 2.2)
    arr(8.8, 2.95, 8.8, 2.45)
    ax.text(1.1, 5.0, 'Inputs', ha='center', fontsize=8, fontweight='bold')
    ax.text(3.65, 5.05, 'Diagnostics', ha='center', fontsize=8, fontweight='bold')
    ax.text(6.2, 5.05, 'Corrected experiments', ha='center', fontsize=8, fontweight='bold')
    ax.text(8.8, 4.35, 'Inference', ha='center', fontsize=8, fontweight='bold')
    fig.savefig(f'{OUT}/fig01_design.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 2
def fig2():
    X, y = C.load_lar(subsample=None)
    X = X.copy(); X['LTI'] = X['Loan_Amount'] / X['Income']
    a, b, ya, yb = train_test_split(X.values, y, test_size=.2, stratify=y,
                                    random_state=42)
    t = DecisionTreeClassifier(max_depth=4, random_state=42).fit(a, ya)
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    plot_tree(t, feature_names=[c.replace('Employment_Status_', 'Emp=')
                                for c in X.columns],
              class_names=['Rejected', 'Approved'], filled=True, rounded=True,
              impurity=False, fontsize=7, ax=ax, proportion=True)
    ax.set_title(f'Depth-4 tree recovering the LAR-24K label rule '
                 f'(hold-out accuracy {t.score(b, yb)*100:.2f}%)', fontsize=8.5)
    fig.savefig(f'{OUT}/fig02_ruletree.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 3
def fig3():
    lk = AU['leakage']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    x = np.arange(3); w = .36
    corr = [lk[d]['correct_acc'] * 100 for d in DS]
    leak = [lk[d]['leaky_acc'] * 100 for d in DS]
    sd = [lk[d]['inflation_sd'] for d in DS]
    ax = axes[0]
    ax.bar(x - w/2, corr, w, label='Leak-free (resample in-fold)', color=BLUE)
    ax.bar(x + w/2, leak, w, label='Resample before split', color=RED,
           hatch='///', edgecolor='white', linewidth=0)
    for i, d in enumerate(DS):
        ax.annotate(f"+{lk[d]['inflation_pp']:.1f} \u00B1 {sd[i]:.1f} pp",
                    (x[i], max(corr[i], leak[i]) + 1.4), ha='center', fontsize=7, color=RED)
    ax.set_xticks(x); ax.set_xticklabels([NICE[d] for d in DS])
    ax.set_ylabel('Accuracy (%)'); ax.set_ylim(60, 108); ax.legend(loc='lower right')
    ax.set_title('(a) Mean accuracy over %d splits' % lk[DS[0]]['n_splits'])
    ax = axes[1]
    infl = [lk[d]['inflation_pp'] for d in DS]
    lo = [lk[d]['inflation_pp'] - lk[d]['inflation_min'] for d in DS]
    hi = [lk[d]['inflation_max'] - lk[d]['inflation_pp'] for d in DS]
    ax.bar(x, infl, .5, yerr=[lo, hi], color=GREY, capsize=4,
           error_kw=dict(lw=1, ecolor='k'))
    ax.axhline(0, color='k', lw=.8)
    for i, d in enumerate(DS):
        ax.annotate(f"{100*lk[d]['dup_frac']:.0f}% dup.", (x[i], lk[d]['inflation_max'] + 0.9),
                    ha='center', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([NICE[d] for d in DS])
    ax.set_ylabel('Accuracy inflation (pp)'); ax.set_ylim(-2, 26)
    ax.set_title('(b) Inflation: mean, min and max')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig03_leakage.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 4
def fig4():
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.4))
    for ax, d in zip(axes, DS):
        s = AN['stats'][d]
        mr = pd.Series(s['mean_ranks']).sort_values()
        cd, k = s['cd'], s['k']
        ax.set_xlim(0.5, k + .5); ax.set_ylim(-1.15, 1.0); ax.axis('off')
        ax.plot([1, k], [0, 0], color='k', lw=1)
        for v in range(1, k + 1):
            ax.plot([v, v], [0, .09], color='k', lw=.8)
            ax.text(v, .16, str(v), ha='center', fontsize=7)
        for i, (name, r) in enumerate(mr.items()):
            side = -1 if i < k / 2 else 1
            yy = -.28 - (i if i < k / 2 else k - 1 - i) * .115
            xe = 1.0 if side < 0 else k
            ax.plot([r, r], [0, yy], color=GREY, lw=.7)
            ax.plot([r, xe], [yy, yy], color=GREY, lw=.7)
            ax.text(xe + (-.12 if side < 0 else .12), yy,
                    f'{name} ({r:.1f})', ha='right' if side < 0 else 'left',
                    va='center', fontsize=7)
        # cliques
        names = list(mr.index); vals = mr.values
        lvl = 0
        for i in range(len(vals)):
            j = np.max(np.where(vals <= vals[i] + cd)[0])
            if j > i and (i == 0 or np.max(np.where(vals <= vals[i-1] + cd)[0]) < j):
                ax.plot([vals[i] - .04, vals[j] + .04], [.30 + lvl * .10] * 2,
                        color=BLUE, lw=2.2, solid_capstyle='butt')
                lvl += 1
        ax.plot([1, 1 + cd], [.86, .86], color='k', lw=1.1)
        ax.plot([1, 1], [.83, .89], color='k', lw=1.1)
        ax.plot([1 + cd, 1 + cd], [.83, .89], color='k', lw=1.1)
        ax.text(1 + cd / 2, .93, f'CD = {cd:.2f}', ha='center', fontsize=7)
        ax.text(k, .93, f"$\\chi^2$({s['df']}) = {s['chi2']:.1f}, p < 0.001",
                ha='right', fontsize=7)
        ax.text(.5, .93, NICE[d], fontsize=8, fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig04_cd.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 5
def fig5():
    rs = AN['resampling']
    samp = list(rs['by_sampler'])
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9),
                             gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axes[0]
    y = np.arange(len(samp))
    for i, s in enumerate(samp):
        lo, hi = rs['ci_by_sampler'][s]; m = rs['by_sampler'][s]['mean_delta']
        sig = hi < 0
        ax.plot([lo * 100, hi * 100], [i, i], color=RED if sig else GREY,
                lw=1.8 if sig else 1.2, ls='-' if sig else (0, (3, 2)))
        ax.plot(m * 100, i, 's' if sig else 'o', ms=5,
                mfc=RED if sig else 'white', mec=RED if sig else GREY, mew=1.1)
    ax.axvline(0, color='k', lw=.8, ls='--')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=RED, ls='-', marker='s', mfc=RED, lw=1.8, label='CI entirely below 0'),
                       Line2D([], [], color=GREY, ls=(0, (3, 2)), marker='o', mfc='white', lw=1.2, label='CI includes 0')],
              loc='lower left', fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(samp); ax.invert_yaxis()
    ax.set_xlabel('$\\Delta$ ROC-AUC vs class-weighted baseline (pp)')
    ax.set_title('(a) Pooled effect, bootstrap 95% CI')
    ax = axes[1]
    w = .26
    x = np.arange(len(samp))
    for j, d in enumerate(DS):
        v = [CON[(CON.sampler == s) & (CON.dataset == d)].delta.mean() * 100 for s in samp]
        ax.bar(x + (j - 1) * w, v, w, label=NICE[d], color=[BLUE, GREEN, '#c98a2b'][j],
               hatch=['', '///', '...'][j], edgecolor='white', linewidth=0)
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks(x); ax.set_xticklabels(samp, rotation=35, ha='right')
    ax.set_ylabel('$\\Delta$ ROC-AUC (pp)'); ax.legend()
    ax.set_title('(b) By dataset')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig05_resampling.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 6
def fig6():
    cur = json.load(open('res_calcurves.json'))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, d in zip(axes, DS):
        ax.plot([0, 1], [0, 1], ls=':', color='k', lw=.8)
        for meth, col, lab, mk, ls in [('none', RED, 'Uncalibrated', 'o', '-'),
                                       ('sigmoid', BLUE, 'Platt', 's', '--'),
                                       ('isotonic', GREEN, 'Isotonic', '^', ':')]:
            k = f'{d}|{meth}'
            if k in cur:
                ax.plot(cur[k]['mean'], cur[k]['frac'], marker=mk, ls=ls, color=col,
                        ms=3.4, lw=1.2, label=lab)
        b0 = CAL[(CAL.dataset == d) & (CAL.model == 'HistGB') &
                 (CAL.method == 'none')].brier.iloc[0]
        b1 = CAL[(CAL.dataset == d) & (CAL.model == 'HistGB') &
                 (CAL.method == 'sigmoid')].brier.iloc[0]
        ax.set_title(f'{NICE[d]}\nBrier {b0:.4f}$\\rightarrow${b1:.4f}', fontsize=7.5)
        ax.set_xlabel('Mean predicted probability')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel('Observed frequency'); axes[0].legend(loc='upper left')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig06_calibration.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 7
def fig7():
    c = AN['cost']
    th = np.array(c['thresholds']); co = np.array(c['costs'])
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    fx = json.load(open('res_fixes.json'))['nested_threshold']
    ax.axvspan(fx['t_star_min'], fx['t_star_max'], facecolor='none', edgecolor=GREY,
               hatch='////', lw=0, label='range of nested $t^*$')
    ax.plot(th, co, color=BLUE, lw=1.4, label='expected cost')
    ax.axvline(0.5, color=GREY, ls='--', lw=1.0)
    ax.axvline(c['t_star'], color=RED, ls='-.', lw=1.0)
    ax.plot([0.5], [c['cost_at_05']], 'o', mfc='white', mec='k', mew=1.1, ms=6, label='default $t$ = 0.50')
    ax.plot([c['t_star']], [c['cost_at_star']], 'D', color=RED, ms=5.5, label='pooled optimum')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=7, frameon=False)  # below the axes, clear of the curve and labels
    ax.annotate(f"default $t$=0.50\ncost {c['cost_at_05']:.0f}", (0.5, c['cost_at_05']),
                textcoords='offset points', xytext=(-8, -26), ha='right', fontsize=7,
                bbox=dict(fc='white', ec='none', pad=0.5))
    # the reduction drawn is that of the pooled optimum against the default, computed from
    # the two costs plotted; the nested estimate (reduction_pct) is reported in the table
    red = 100 * (1 - c['cost_at_star'] / c['cost_at_05'])
    ax.annotate(f"$t^*$={c['t_star']:.2f}\ncost {c['cost_at_star']:.0f}"
                f" ($-${red:.1f}%)",
                (c['t_star'], c['cost_at_star']), textcoords='offset points',
                xytext=(0, 70), ha='center', fontsize=7, color=RED,
                bbox=dict(fc='white', ec='none', pad=0.5),
                arrowprops=dict(arrowstyle='-', color=RED, lw=0.6))
    ax.set_xlabel('Acceptance threshold on $P(\\mathrm{good})$')
    ax.set_ylabel('Total misclassification cost')
    ax.set_title('GC-1000, official UCI cost matrix (5:1)', fontsize=8)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig07_cost.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 8
def fig8():
    rp = AN['roc_pr']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for d, col, ls in zip(DS, [BLUE, GREEN, '#c98a2b'], ['-', '--', '-.']):
        axes[0].plot(rp[d]['fpr'], rp[d]['tpr'], color=col, ls=ls, lw=1.3,
                     label=f"{NICE[d]} (AUC {rp[d]['auc']:.3f})")
        axes[1].plot(rp[d]['rec'], rp[d]['prec'], color=col, ls=ls, lw=1.3,
                     label=f"{NICE[d]} (base {rp[d]['base']:.2f})")
    axes[0].plot([0, 1], [0, 1], ls=':', color='k', lw=.8)
    axes[0].set_xlabel('False positive rate'); axes[0].set_ylabel('True positive rate')
    axes[0].set_title('(a) ROC'); axes[0].legend(loc='lower right')
    axes[1].set_xlabel('Recall'); axes[1].set_ylabel('Precision')
    axes[1].set_title('(b) Precision-recall'); axes[1].legend(loc='lower left')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig08_roc_pr.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 9
def fig9():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    for ax, d in zip(axes, DS):
        rows = AN['importance'][d][:6][::-1]
        names = [r['feature'][:22] for r in rows]
        vals = [r['mean'] for r in rows]; errs = [r['std'] for r in rows]
        ax.barh(np.arange(len(rows)), vals, xerr=errs, color=BLUE,
                error_kw=dict(lw=.7, ecolor=GREY))
        ax.set_yticks(np.arange(len(rows))); ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel('$\\Delta$ ROC-AUC when permuted')
        ax.set_title(NICE[d], fontsize=8)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig09_importance.png'); plt.close(fig)


# ------------------------------------------------------------------ Fig 10
def fig10():
    lc = AN['learning']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, d in zip(axes, ['DHL-614', 'GC-1000']):
        fr = np.array(lc[d]['fractions']) * 100
        for (m, v), col, mk, ls in zip(lc[d]['curves'].items(), [GREY, BLUE, RED], ['o', 's', '^'], ['-', '--', '-.']):
            ax.plot(fr, v, marker=mk, ls=ls, color=col, ms=4, lw=1.2, label=m)
        ax.set_xlabel('Training data used (%)'); ax.set_title(NICE[d], fontsize=8)
    axes[0].set_ylabel('ROC-AUC'); axes[0].legend(loc='lower right')
    fig.tight_layout(); fig.savefig(f'{OUT}/fig10_learning.png'); plt.close(fig)


# fig1 is produced by fig1_new.py, which supersedes the stale version in this file.
# Which figures to draw is selectable, because not every figure is needed to evidence
# the results: set CREDAUDIT_FIGS to a comma-separated list, or "all".
import os as _os
_ALL = {'fig2': fig2, 'fig3': fig3, 'fig4': fig4, 'fig5': fig5, 'fig6': fig6,
        'fig7': fig7, 'fig8': fig8, 'fig9': fig9, 'fig10': fig10}
_sel = _os.environ.get('CREDAUDIT_FIGS', 'all')
_want = list(_ALL) if _sel == 'all' else [x.strip() for x in _sel.split(',') if x.strip()]
for _n in _want:
    if _n in _ALL:
        _ALL[_n](); print('ok', _n, flush=True)
print(sorted(os.listdir(OUT)))

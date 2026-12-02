"""Supplementary figures: the case-study figure functions of make_figs.py, drawn
from the same result files, written as vector PDFs into figures/supp/."""
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.figure as mfig
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.chdir(ROOT); sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, 'figures', 'supp'); os.makedirs(OUT, exist_ok=True)
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
_orig = mfig.Figure.savefig
def _save(self, fname, *a, **k):
    base = os.path.splitext(os.path.basename(str(fname)))[0]
    _orig(self, os.path.join(OUT, base + '.pdf'), *a, **k)
mfig.Figure.savefig = _save
os.environ['CREDAUDIT_FIGS'] = 'fig4,fig5,fig6,fig7,fig8,fig9,fig10'
import make_figs  # noqa: E402,F401  (draws on import)

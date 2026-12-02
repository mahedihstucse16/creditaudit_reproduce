"""Redraw Supplementary Figure S4 (expected cost against threshold on GC-1000) alone.

make_figs.py loads every case-study input at import; this script runs only its fig7
function, with the same style, from res_analysis.json and res_fixes.json.
Usage: python3 fig_s4_cost.py <manuscript_inputs dir> <output pdf>
"""
import json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'experiments'))
from fig_style import BLUE, RED, GREY  # noqa: E402

src = open(os.path.join(os.path.dirname(HERE), 'experiments', 'make_figs.py')).read()
rc = re.search(r'plt\.rcParams\.update\(\{.*?\}\)', src, re.S).group(0)
body = re.search(r'(def fig7\(\):.*?)(?=\n# -{10,})', src, re.S).group(1)
inputs, out = sys.argv[1], sys.argv[2]
os.chdir(inputs)
g = dict(np=np, plt=plt, json=json, BLUE=BLUE, RED=RED, GREY=GREY,
         AN=json.load(open('res_analysis.json')), OUT=os.path.dirname(os.path.abspath(out)))
exec(rc, g)
exec(body, g)
import matplotlib.figure as mfig
matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
_orig = mfig.Figure.savefig
def _save(self, fname, *a, **k):                      # fig7 saves a PNG; write the PDF asked for
    _orig(self, out, *a, **k)
    _orig(self, os.path.splitext(out)[0] + '_preview.png', dpi=220)
mfig.Figure.savefig = _save
g['fig7']()
print('wrote', out)

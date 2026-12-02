"""Graphical abstract: 13 cm wide, landscape, readable at that size, PDF and TIFF.
Numbers come from out/tokens.json, the same values the manuscript prints."""
import json, os, sys, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from fig_style import BLUE, RED, GREEN, GREY, GOLD  # noqa: E402

V = json.load(open(os.path.join(HERE, 'out', 'tokens.json')))['values']
plain = lambda s: re.sub(r'\\[a-z]+\{([^}]*)\}', r'\1', s).replace('\\%', '%').replace('--', '\u2013').replace('~', ' ')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'pdf.fonttype': 42})
W, H = 13 / 2.54, 5.6 / 2.54                          # inches
fig, ax = plt.subplots(figsize=(W, H)); ax.axis('off'); ax.set_xlim(-0.15, 13.15); ax.set_ylim(0, 5.6)


def box(x, y, w, h, title, lines, ec, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.06', fc='white', ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.28, title, ha='center', va='top', fontsize=6.4, fontweight='bold', color=ec)
    ax.text(x + 0.15, y + h - 0.75, '\n'.join(lines), ha='left', va='top', fontsize=fs, linespacing=1.35)


def arrow(x1, x2, y=2.75):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle='-|>', mutation_scale=11, lw=1.3, color=GREY))


k_, n_ = plain(V['G1_LEAK_K']), plain(V['G1_LEAK_N'])
fa_ = V['G1_FA_PHRASE'].replace('one false alarm', '1 false alarm')
box(0.05, 0.35, 2.95, 4.9, 'What is audited', ['Dataset', 'Train/test split', 'Fitted pipeline', 'Script or notebook',
                                                'Results table', 'Study design'], BLUE, fs=5.6)
box(3.35, 0.35, 3.0, 4.9, 'Nine checks', ['D1  label is a rule', 'D2  copied rows', 'D2b interpolated',
                                           'D3  pipeline order', 'D3s same, in code', 'D4  trivial baseline',
                                           'D5  kappa identity', 'D6  attainable p', 'D7  schema overlap'], BLUE, fs=5.5)
box(6.7, 0.35, 2.95, 4.9, 'Evaluation', [f'{k_} of {n_} leaks', 'flagged;', f'{fa_}', f'in {n_} clean runs', '',
                                          f'{V["D3S_FILES"]}-file labelled', 'code corpus', '', 'Blind spots', 'measured'], GREEN, fs=5.6)
box(10.0, 0.35, 2.95, 4.9, 'Case study', ['Synthetic labels:', 'a 4-term rule,', 'recovered', '',
                                                  'Oversampling', 'before the split:', f'+{V["INFL_DHL"]} and +{V["INFL_GC"]} pp', 'accuracy;',
                                                  f'{V["DUP_MIN"]}\u2013{V["DUP_MAX"]}% of test', 'rows copied'], RED, fs=5.6)
for a, b in ((3.02, 3.33), (6.37, 6.68), (9.67, 9.98)):
    arrow(a, b)
os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
pdf = os.path.join(HERE, 'figures', 'Graphical_abstract.pdf')
fig.savefig(pdf, bbox_inches='tight', pad_inches=0.05)
tif = os.path.join(HERE, 'figures', 'Graphical_abstract.tiff')
fig.savefig(tif, dpi=400, bbox_inches='tight', pad_inches=0.05)
png = os.path.join(HERE, 'figures', 'Graphical_abstract_preview.png')
fig.savefig(png, dpi=300, bbox_inches='tight', pad_inches=0.05)
from PIL import Image
w, h = Image.open(tif).size
assert w >= 1328 and w > h, (w, h)
print(f'graphical abstract: {w} x {h} px at 400 dpi, PDF + TIFF')

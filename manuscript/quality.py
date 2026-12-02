"""Step 6: pre-submission quality checks on the built manuscript.

1. consistency   the headline numbers appear identically in abstract, highlights,
                 body and conclusion (they are tokens, so this checks the template)
2. fields        author-supplied fields still open
3. overclaiming  phrases that pre-screening editors flag, for a human decision
4. reuse         word 8-gram overlap with the rejected IEEE version; passages
                 sharing a run of 12+ words are listed for rewriting
5. typed numbers digits in the template outside tokens, equations and citations,
                 which would bypass the result files
Writes out/quality_report.md.
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
tex = open(os.path.join(OUT, 'manuscript.tex')).read()
tmpl = open(os.path.join(HERE, 'manuscript.tex.in')).read()
V = json.load(open(os.path.join(OUT, 'tokens.json')))['values']
hl = open(os.path.join(OUT, 'highlights.txt')).read()
report = ['# Quality report', '']


def plain(s):
    s = re.sub(r'%.*', '', s)
    s = re.sub(r'\\(cite[tp]?|ref|label|url|includegraphics)(\[[^\]]*\])?\{[^}]*\}', ' ', s)
    s = re.sub(r'\$[^$]*\$', ' ', s)
    s = re.sub(r'\\[a-zA-Z]+\*?', ' ', s)
    s = re.sub(r'[{}~\\]', ' ', s)
    return re.sub(r'\s+', ' ', s)


def section(name):
    m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S) if name == 'abstract' else \
        re.search(r'\\section\{Conclusion\}(.*?)\\section\*', tex, re.S)
    return m.group(1) if m else ''


# 1 consistency
report += ['## 1. Headline numbers', '']
heads = ['G1_LEAK_K', 'G1_LEAK_N', 'INFL_DHL', 'INFL_GC', 'DUP_MIN', 'DUP_MAX', 'D3S_FILES', 'N_DATASETS']
abs_, concl = section('abstract'), section('conclusion')
for k in heads:
    v = V[k]
    places = [n for n, t in (('abstract', abs_), ('highlights', hl), ('conclusion', concl), ('body', tex)) if v in t]
    report.append(f'- `{k}` = {v}: appears in {", ".join(places) or "nowhere"}')
report.append('')

# 2 fields
fields = re.findall(r'\[\[([^\]]+)\]\]', tex)
report += ['## 2. Author-supplied fields still open', ''] + [f'- {f}' for f in fields] + ['']

# 3 overclaiming
PH = [r'\bthe field is wrong\b', r'\bprove[sd]?\b', r'\bguarantee', r'\bunprecedented\b', r'\bstate[- ]of[- ]the[- ]art\b',
      r'\bclearly\b', r'\bobviously\b', r'\bfirst\b', r'\bnovel\b', r'\bperfect', r'\balways\b', r'\bnever\b', r'\bevery\b']
body = plain(tex.split('\\begin{thebibliography}')[0])
report += ['## 3. Phrases to review', '']
for p in PH:
    hits = [m.start() for m in re.finditer(p, body, re.I)]
    for h in hits:
        report.append(f'- `{p.strip(chr(92) + "b")}`: ...{body[max(0, h - 70):h + 70].strip()}...')
report.append('')

# 4 reuse against the rejected IEEE version
ieee_path = '/home/claude/tex/manuscript.tex'
if os.path.exists(ieee_path):
    old = plain(open(ieee_path).read().split('\\begin{thebibliography}')[0]).lower().split()
    new = body.lower().split()
    grams = lambda ws, n: {' '.join(ws[i:i + n]) for i in range(len(ws) - n + 1)}
    g_old = grams(old, 8)
    new8 = [' '.join(new[i:i + 8]) for i in range(len(new) - 7)]
    shared = sum(1 for g in new8 if g in g_old)
    report += ['## 4. Overlap with the rejected IEEE Access version', '',
               f'{shared} of {len(new8)} word 8-grams in the new text ({100 * shared / max(1, len(new8)):.1f}%) also occur in the IEEE version.', '']
    runs, i = [], 0
    while i < len(new8):
        if new8[i] in g_old:
            j = i
            while j + 1 < len(new8) and new8[j + 1] in g_old:
                j += 1
            if j - i + 8 >= 12:
                runs.append(' '.join(new[i:j + 8]))
            i = j + 1
        else:
            i += 1
    report.append(f'Passages sharing a run of 12 or more words: {len(runs)}')
    report += [f'- ({len(r.split())} words) {r[:220]}' for r in sorted(runs, key=len, reverse=True)[:40]]
    report.append('')

# 5 numbers typed into the template
t = re.sub(r'@@[A-Z0-9_]+@@', '', tmpl)
t = re.sub(r'%.*', '', t)
t = re.sub(r'\$[^$]*\$|\\begin\{equation\}.*?\\end\{equation\}', ' ', t, flags=re.S)
t = re.sub(r'\\(cite[tp]?|ref|label|includegraphics|section|subsection)(\[[^\]]*\])?\{[^}]*\}', ' ', t)
typed = sorted(set(re.findall(r'(?<![A-Za-z\-])\d+(?:[.,]\d+)?\s*(?:\\%|%|percentage points|points)', t)))
report += ['## 5. Numbers typed into the template (should be tokens or design constants)', ''] + [f'- {x}' for x in typed] + ['']

open(os.path.join(OUT, 'quality_report.md'), 'w').write('\n'.join(report))
print('\n'.join(report[:60]))
print(f'... full report in {OUT}/quality_report.md')
